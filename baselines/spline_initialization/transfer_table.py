"""Transfer table: which starting point is best AFTER fine-tuning on an unseen dataset? (roadmap Phase 1)

Uses the root, split, class split, specialists and support streams of an unseen_study.py run (--study).
For every val dataset j (the 6 datasets the root never saw) and every start i:

  starts      the source specialists that moved from the root (<study>/specialists/<train dataset>.pt), the root,
              and the continued root (--continued: learned_init.py --conditioning continued, its model.pt)
  i+ft        start i fine-tuned on N support episodes from j's train classes (plain Adam; the same learning rate
              and passes for every start), then scored on evaluation episodes from j's test classes
  i alone     start i without fine-tuning (draw 0 only: it does not depend on the support episodes)

Every start gets the same N support episodes and is scored on the same --eval-episodes episodes (paired).
The support episodes are drawn --draws times: draw 0 = unseen_study.py's support(key, N); draw r > 0 = the first
N episodes of task2vec_study.py's repeat r (the same images its Fisher saw). The evaluation episodes are the same
in every draw, so a difference between draws comes from the support episodes alone.

    G_ij^(r) = acc(i+ft, draw r) - acc(reference+ft, draw r)          (pp; reference = --reference)

Selection (every start eligible; the reference has G = 0):
  best fixed  the start with the highest mean G over the datasets (one start for all)
  H           hindsight gain: mean_j max_i G_ij - max_i mean_j G_ij, chosen and scored on the same episodes
              (an upper bound on what any per-dataset choice can recover here)
  A halves    choose the per-dataset winners and the best fixed start on one half of the evaluation episodes,
              score them on the other half (both directions, each draw, then the mean over draws)
  A draws     choose on draw r, score on draw r' != r (all evaluation episodes; every ordered pair of draws)
  A strict    choose on draw r and half a, score on draw r' and half b (fresh support AND evaluation episodes)
If even H is small, the specialist bank offers little reason to build a router. A draws and A strict say how much
of it survives a fresh draw of the support episodes, which a choice made once per dataset has to survive.

Fine-tuning settings default to the root's choice in <study>/selected_start_ft.json ("root+ft N=<N>"; another file
with --ft-from, e.g. the continued root's selected_start_ft_<tag>.json), or --ft-lr / --ft-passes. Those settings
were chosen on the val datasets' "tune" episodes, so the evaluation here uses its own stream ("transfer eval").

--targets train runs the same table on the 16 training datasets (roadmap Phase 3, to form group anchors): support
episodes from each target's val classes, evaluation on its test classes. Neither the root nor any specialist trained on
those classes (val classes only chose the root's and the specialists' checkpoints). A specialist on its own dataset (the diagonal)
is shown in table.csv and table_draws.csv but left out of every choice, mean and win. The continued root is left out
the same way: learned_init.py trained it on the training datasets' test classes, the classes scored here. The reference
is then the root (default; --reference continued is refused). Support draws use their own stream ("transfer support"). Results go to <study>/transfer_table_train[_<tag>]/.

--only-specialists SPT,TEX_ALOT keeps only those source specialists; --extra-starts adds other checkpoints as starts,
e.g. SPT_ce=ce_models/SPT.pt,all_ce=ce_models/all.pt (paths relative to --study, or absolute; ce_train.py's format).
Use a --tag for such runs, so earlier results stay.

--bank a,b,c restricts the choice to those starts (e.g. the anchors of one anchor_bank.py run) and reports, against
every start in --controls (default: continued; add the single-anchor controls), separately:
  oracle       per-dataset best bank start, chosen and scored on the same episodes, minus the control
  fixed        the best single bank start for all datasets (in-sample), minus the control
  cross-fitted per-dataset choice made on one support draw and half of the evaluation episodes, scored on another
               draw and the other half, minus the control on the same episodes
  selection    cross-fitted choice minus the bank's own best fixed start (chosen on the same split)
Results in bank_<names>.json; a report-only rerun can add or change --bank and --controls.

The run is resumable (one file per dataset and draw). Once every file exists, a rerun only rebuilds the report,
so --reference can be changed without new training.

Outputs in <study>/transfer_table[_<tag>]/:
  episodes/<dataset>_draw<r>.csv   accuracy of every arm on every evaluation episode
  table.csv           G (pp): starts (rows) x val datasets (columns), mean over draws, plus the mean and the wins
  table_draws.csv     per start, dataset and draw (and "mean" over draws): G with a 95% CI (paired bootstrap over
                      episodes) and the gain over root+ft
  table_alone.csv     starts without fine-tuning: gain over the reference without fine-tuning (pp)
  winners.csv         per dataset: reference+ft accuracy, the winner of every draw and of the mean, best fixed gain
  selection.json      best fixed start, H, A halves, A draws, A strict, winner agreement between draws
"""
import argparse
import json
import os
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episodes import Album, stream
from learner import new_encoder
from run import paired_difference, save_json
from specialist_study import log, protonet_score, protonet_step


def load_start(path, root, device):
    """A full state dict for the root's keys (learned_init.py's ContinuedRoot stores w.<i> in the root's key order)."""
    saved = torch.load(path, map_location=device, weights_only=True)
    state = saved.get("model", saved)
    if all(k.startswith("w.") for k in state):
        order = list(root)
        if len(state) != len(order):
            raise ValueError(f"{path}: {len(state)} tensors, the root has {len(order)}")
        state = {order[int(k[2:])]: v for k, v in state.items()}
    if set(state) != set(root) or any(state[k].shape != root[k].shape for k in root):
        raise ValueError(f"{path} does not match the root's weights")
    return {k: v.detach().clone() for k, v in state.items()}


def moved(state, root):
    return any(float((state[k].float() - root[k].float()).abs().max()) > 0 for k in root if root[k].is_floating_point())


def choose(G):
    """G: datasets x starts mean gains (NaN = not eligible) -> (per-dataset winners, best fixed start)."""
    return np.nanargmax(G, 1), int(np.nanargmax(np.nanmean(G, 0)))


def advantage(G_choose, G_score):
    """Per-dataset choice minus the best fixed start, both chosen on G_choose and scored on G_score (pp)."""
    per, fixed = choose(G_choose)
    rows = np.arange(len(per))
    return float(np.nanmean(G_score[rows, per] - G_score[:, fixed]))


def hindsight(G):
    return float(np.nanmax(G, 1).mean() - np.nanmax(np.nanmean(G, 0)))


def bank_analysis(out, acc, names, keys, bank, controls):
    """Choice restricted to the bank's starts, against each control; acc: draws x datasets x starts x episodes."""
    missing = [b for b in bank + controls if b not in names]
    if missing:
        raise ValueError(f"--bank/--controls not among the starts: {missing}; starts: {names}")
    draws, datasets, _, episodes = acc.shape
    bank_acc = acc[:, :, [names.index(b) for b in bank], :]                  # draws x datasets x bank x episodes
    control_acc = {c: acc[:, :, names.index(c), :] for c in controls}         # draws x datasets x episodes
    half = episodes // 2
    parts = (slice(0, half), slice(half, 2 * half))
    rows = np.arange(datasets)
    in_sample = bank_acc.mean(axis=(0, 3))                                    # datasets x bank
    per, fixed = in_sample.argmax(1), int(in_sample.mean(0).argmax())
    splits = [(r, t) for r in range(draws) for t in range(draws) if r != t] or [(0, 0)]
    crossfit = {c: [] for c in controls}
    selection = []
    for r, t in splits:
        for a, b in ((0, 1), (1, 0)):
            chosen_on = bank_acc[r][..., parts[a]].mean(-1)
            scored_on = bank_acc[t][..., parts[b]].mean(-1)
            pick, pick_fixed = chosen_on.argmax(1), int(chosen_on.mean(0).argmax())
            picked = scored_on[rows, pick]
            selection.append(float((picked - scored_on[:, pick_fixed]).mean()))
            for c in controls:
                crossfit[c].append(float((picked - control_acc[c][t][..., parts[b]].mean(-1)).mean()))
    result = {"bank": bank, "controls": controls, "datasets": keys,
              "split_for_crossfit": "other draw + other half" if draws > 1 else "other half (one draw)",
              "bank_mean_acc": dict(zip(bank, in_sample.mean(0).round(3).tolist())),
              "best_fixed_bank_start": bank[fixed],
              "in_sample_pick_per_dataset": {k: bank[p] for k, p in zip(keys, per)},
              "selection_crossfit_minus_bank_fixed_pp": float(np.mean(selection)),
              "selection_oracle_minus_bank_fixed_pp": float(in_sample.max(1).mean() - in_sample[:, fixed].mean())}
    for c in controls:
        c_mean = control_acc[c].mean(axis=(0, 2))
        result[f"vs {c}"] = {"oracle_pp": float((in_sample.max(1) - c_mean).mean()),
                             "fixed_pp": float((in_sample[:, fixed] - c_mean).mean()),
                             "crossfit_pp": float(np.mean(crossfit[c])),
                             "control_mean_acc": float(c_mean.mean())}
    save_json(out / f"bank_{'_'.join(bank)}.json", result)
    print(f"\nBank {bank} (choice only among these), mean accuracy: "
          + ", ".join(f"{b} {v:.2f}%" for b, v in result["bank_mean_acc"].items()))
    print(f"Selection inside the bank over its best fixed start ({result['best_fixed_bank_start']}): "
          f"oracle {result['selection_oracle_minus_bank_fixed_pp']:+.2f} pp, "
          f"cross-fitted {result['selection_crossfit_minus_bank_fixed_pp']:+.2f} pp")
    for c in controls:
        v = result[f"vs {c}"]
        print(f"  vs {c} ({v['control_mean_acc']:.2f}%): oracle {v['oracle_pp']:+.2f} pp, "
              f"fixed {v['fixed_pp']:+.2f} pp, cross-fitted {v['crossfit_pp']:+.2f} pp")
    return result


def report(out, val_keys, names, draws, reference, seed, mask_own=False, bank=None, controls=None):
    """Builds every table from the episode files (CPU only). mask_own: a start named like the target is not eligible."""
    if reference not in names:
        raise ValueError(f"--reference {reference!r} is not a start; starts: {names}")
    data = {(k, r): pd.read_csv(out / "episodes" / f"{k}_draw{r}.csv") for k in val_keys for r in range(draws)}
    E = len(data[(val_keys[0], 0)])
    acc = np.stack([np.stack([np.stack([data[(k, r)][f"{s}+ft"].values for s in names]) for k in val_keys])
                    for r in range(draws)])                                   # draws x datasets x starts x episodes
    gain_full = acc - acc[:, :, [names.index(reference)]]                    # G per episode
    gain = gain_full.copy()
    if mask_own:  # training-dataset targets: own specialist and the continued root (trained on these classes) left out
        for j, key in enumerate(val_keys):
            if key in names:
                gain[:, j, names.index(key)] = np.nan
        if "continued" in names:
            gain[:, :, names.index("continued")] = np.nan
    gain_root = acc - acc[:, :, [names.index("root")]]
    half = E // 2
    first, second = slice(0, half), slice(half, 2 * half)
    mean = lambda g, part=slice(None): g[..., part].mean(-1)

    # ---------------- tables ----------------
    G_bar = mean(gain).mean(0)                                                # datasets x starts, mean over draws
    per_bar, fixed_bar = choose(G_bar)
    table = pd.DataFrame(mean(gain_full).mean(0).T, index=names, columns=val_keys)
    table["mean"] = np.nanmean(G_bar, 0)
    table["wins"] = [int((per_bar == i).sum()) for i in range(len(names))]
    table.index.name = "start"
    table.round(3).to_csv(out / "table.csv")

    rows = []
    for j, key in enumerate(val_keys):
        for i, s in enumerate(names):
            for r in list(range(draws)) + ["mean"]:
                g = gain_full[:, j, i].mean(0) if r == "mean" else gain_full[r, j, i]
                g_root = gain_root[:, j, i].mean(0) if r == "mean" else gain_root[r, j, i]
                ci = paired_difference(g, np.zeros_like(g), stream(seed, "bootstrap transfer", key, s, str(r)))["ci95_pp"]
                rows.append({"start": s, "dataset": key, "draw": r, "gain_pp": float(g.mean()),
                             "ci_low": ci[0], "ci_high": ci[1], "gain_vs_root_ft_pp": float(g_root.mean())})
    pd.DataFrame(rows).round(3).to_csv(out / "table_draws.csv", index=False)

    alone = pd.DataFrame({key: [float((data[(key, 0)][f"{s} alone"] - data[(key, 0)][f"{reference} alone"]).mean())
                                for s in names] for key in val_keys}, index=names)
    alone["mean"] = alone.mean(1)
    alone.index.name = "start"
    alone.round(3).to_csv(out / "table_alone.csv")

    # ---------------- selection ----------------
    G_draw = mean(gain)                                                       # draws x datasets x starts
    winners = []
    for j, key in enumerate(val_keys):
        row = {"dataset": key, "reference_ft_pct": float(acc[:, j, names.index(reference)].mean()),
               "winner_mean": names[per_bar[j]], "winner_gain_pp": float(G_bar[j, per_bar[j]]),
               "best_fixed_gain_pp": float(G_bar[j, fixed_bar])}
        row.update({f"winner_draw{r}": names[int(np.nanargmax(G_draw[r, j]))] for r in range(draws)})
        winners.append(row)
    pd.DataFrame(winners).round(3).to_csv(out / "winners.csv", index=False)

    pairs = list(permutations(range(draws), 2))
    a_halves = float(np.mean([(advantage(mean(gain[r], first), mean(gain[r], second))
                               + advantage(mean(gain[r], second), mean(gain[r], first))) / 2 for r in range(draws)]))
    a_draws = float(np.mean([advantage(G_draw[r], G_draw[t]) for r, t in pairs])) if pairs else None
    a_strict = float(np.mean([(advantage(mean(gain[r], first), mean(gain[t], second))
                               + advantage(mean(gain[r], second), mean(gain[t], first))) / 2
                              for r, t in pairs])) if pairs else None
    same = [float(np.mean([np.nanargmax(G_draw[r, j]) == np.nanargmax(G_draw[t, j]) for r, t in pairs]))
            for j in range(len(val_keys))] if pairs else []
    selection = {
        "reference": reference, "starts": names, "datasets": val_keys, "draws": draws, "eval_episodes": E,
        "best_fixed_start": names[fixed_bar], "best_fixed_mean_gain_pp": float(np.nanmean(G_bar[:, fixed_bar])),
        "own_dataset_and_continued_left_out": mask_own,
        "hindsight_gain_pp": hindsight(G_bar),
        "hindsight_gain_pp_per_draw": [hindsight(G_draw[r]) for r in range(draws)],
        "advantage_halves_pp": a_halves, "advantage_draws_pp": a_draws, "advantage_strict_pp": a_strict,
        "distinct_winners": int(len(set(per_bar.tolist()))),
        "winner_agreement_between_draws": dict(zip(val_keys, same)),
        "winner_agreement_chance": 1 / len(names)}
    save_json(out / "selection.json", selection)

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(f"\nG = gain over {reference}+ft (pp), mean over {draws} draws of the support episodes, "
              f"{E} paired evaluation episodes per dataset" + (" (own dataset and continued root shown, not in mean/wins)" if mask_own else "") + ":")
        print(table.round(2).to_string())
        print("\nWinner per dataset (per draw and for the mean over draws):")
        print(pd.DataFrame(winners).round(2).to_string(index=False))
    print(f"\nBest fixed start: {selection['best_fixed_start']} ({selection['best_fixed_mean_gain_pp']:+.2f} pp over "
          f"{reference}+ft); distinct per-dataset winners: {selection['distinct_winners']} of {len(val_keys)} datasets")
    print(f"Hindsight gain H (same episodes, upper bound): {selection['hindsight_gain_pp']:+.2f} pp "
          f"(per draw: {', '.join(f'{h:+.2f}' for h in selection['hindsight_gain_pp_per_draw'])})")
    print(f"Choose on one half of the evaluation episodes, score on the other: {a_halves:+.2f} pp")
    if pairs:
        print(f"Choose on one support draw, score on another: {a_draws:+.2f} pp")
        print(f"Choose on one draw and half, score on another draw and the other half (strict): {a_strict:+.2f} pp")
        print("Winner agreement between draws (chance {:.2f}): ".format(selection["winner_agreement_chance"])
              + ", ".join(f"{k} {v:.2f}" for k, v in zip(val_keys, same)))
    print("Reading: if H is small, the specialist bank offers little reason for a router. If H is clear but the strict "
          "advantage is near 0, the winners do not survive a fresh draw. A clear strict advantage is the gain a "
          "selector (e.g. Task2Vec) could aim for.")
    if bank:
        bank_analysis(out, acc, names, val_keys, bank, controls or ["continued"])
    log("Saved to", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--continued", required=True, type=Path,
                        help="The continued root: learned_init_continued_r8*/model.pt of this study")
    parser.add_argument("--n", type=int, default=5, help="Support episodes N per fine-tuning")
    parser.add_argument("--draws", type=int, default=3, help="Independent draws of the N support episodes")
    parser.add_argument("--eval-episodes", type=int, default=200, help="Paired evaluation episodes per val dataset")
    parser.add_argument("--ft-from", default="selected_start_ft.json",
                        help="File in --study with the fine-tuning settings (key 'root+ft N=<N>')")
    parser.add_argument("--ft-lr", type=float, default=None, help="Overrides the learning rate of --ft-from")
    parser.add_argument("--ft-passes", type=int, default=None, help="Overrides the passes of --ft-from")
    parser.add_argument("--reference", default=None,
                        help="Start whose +ft is G = 0 (continued, root or a dataset); default continued (val targets), "
                             "root (train targets)")
    parser.add_argument("--only-specialists", default=None,
                        help="Comma-separated source specialists to keep, or none (default: every one that moved)")
    parser.add_argument("--extra-starts", default=None,
                        help="name=path,... extra starts (paths relative to --study or absolute)")
    parser.add_argument("--bank", default=None, help="Comma-separated starts the choice is restricted to")
    parser.add_argument("--controls", default="continued", help="Comma-separated starts the bank is compared with")
    parser.add_argument("--targets", choices=["val", "train"], default="val",
                        help="val: the 6 unseen val datasets (Phase 1); train: the 16 training datasets (Phase 3)")
    parser.add_argument("--tag", default="", help="Folder suffix, e.g. for another N or other fine-tuning settings")
    args = parser.parse_args()

    study = args.study
    bank = [b.strip() for b in args.bank.split(",")] if args.bank else None
    controls = [c.strip() for c in args.controls.split(",")]
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    seed, train_keys = settings["seed"], split["train"]
    val_keys = split[args.targets]  # the target datasets
    on_train = args.targets == "train"
    out = study / ("transfer_table" + ("_train" if on_train else "") + (f"_{args.tag}" if args.tag else ""))
    if args.reference is None:
        args.reference = "root" if on_train else "continued"
    if on_train and args.reference == "continued":
        raise ValueError("The continued root trained on the training datasets' test classes: use another --reference")
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    files = [out / "episodes" / f"{k}_draw{r}.csv" for k in val_keys for r in range(args.draws)]

    if (out / "settings.json").is_file() and all(f.is_file() for f in files):
        saved = json.loads((out / "settings.json").read_text())
        if (saved["n"], saved["draws"], saved["eval_episodes"]) != (args.n, args.draws, args.eval_episodes):
            raise ValueError(f"{out} holds a run with other settings: {saved}")
        log("All episode files exist: report only")
        report(out, val_keys, saved["starts"], args.draws, args.reference, seed, on_train, bank, controls)
        return

    if args.ft_lr is None or args.ft_passes is None:
        chosen = json.loads((study / args.ft_from).read_text())
        key = f"root+ft N={args.n}"
        if key not in chosen:
            raise ValueError(f"No '{key}' in {study / args.ft_from}; give --ft-lr and --ft-passes")
        lr = args.ft_lr if args.ft_lr is not None else float(chosen[key]["lr"])
        passes = args.ft_passes if args.ft_passes is not None else int(chosen[key]["passes"])
    else:
        lr, passes = args.ft_lr, args.ft_passes

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
    starts, step0 = {}, []
    keep = (None if args.only_specialists is None else [] if args.only_specialists.strip().lower() in ("", "none")
            else [k.strip() for k in args.only_specialists.split(",")])
    if keep is not None and not set(keep) <= set(train_keys):
        raise ValueError(f"--only-specialists must be training datasets: {sorted(set(keep) - set(train_keys))}")
    for k in sorted(train_keys if keep is None else keep):
        state = load_start(study / "specialists" / f"{k}.pt", root, device)
        if moved(state, root):
            starts[k] = state
        else:
            step0.append(k)
            del state
    if {"root", "continued"} & set(starts):
        raise ValueError("A dataset is named 'root' or 'continued'")
    starts["root"] = root
    starts["continued"] = load_start(args.continued, root, device)
    extra = {}
    for item in (args.extra_starts.split(",") if args.extra_starts else []):
        label, _, file = item.partition("=")
        label, file = label.strip(), Path(file.strip())
        if not file.is_absolute():
            file = study / file
        if not label or label in starts:
            raise ValueError(f"--extra-starts: empty or repeated name {label!r}")
        starts[label] = load_start(file, root, device)
        extra[label] = str(file)
        log(f"Extra start {label}: {file}" + ("" if moved(starts[label], root) else " (identical to the root)"))
    names = list(starts)
    if args.reference not in names:
        raise ValueError(f"--reference {args.reference!r} is not a start; starts: {names}")
    log(f"Starts: {len(names) - 2 - len(extra)} source specialists that moved, root, continued root, "
        f"{len(extra)} extra {list(extra)}; "
        f"left out (step 0): {step0}")
    log(f"Fine-tuning: N = {args.n} support episodes, Adam lr {lr}, {passes} passes; {args.draws} draws; "
        f"{args.eval_episodes} evaluation episodes per {args.targets} dataset {val_keys}")
    save_json(out / "settings.json", {"n": args.n, "draws": args.draws, "eval_episodes": args.eval_episodes,
                                      "lr": lr, "passes": passes, "continued": str(args.continued),
                                      "starts": names, "step0": step0, "seed": seed, "shot": settings["shot"],
                                      "query": settings["query"],
                                      **({"targets": "train", "support_classes": "val"} if on_train else {}),
                                      **({"extra_starts": extra} if extra else {})}, match=True)

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in val_keys}},
                  {"source": [], "validation": val_keys, "test": []})
    for k in val_keys:
        album.classes[k] = classes[k]

    net = new_encoder(device)
    cfg_one = {**cfg, "episodes_per_update": 1}

    def support(key, r):
        if on_train:  # the training datasets' val classes, which no model trained on
            return [album.episode(key, "val", stream(seed, "transfer support", key, r), device) for _ in range(args.n)]
        # draw 0 = unseen_study.py's support(key, N); draw r > 0 = task2vec_study.py's repeat r
        rng = stream(seed, "support", key) if r == 0 else stream(seed, "task2vec repeat", key, r)
        return [album.episode(key, "train", rng, device) for _ in range(args.n)]

    def finetune(start, episodes):
        net.load_state_dict(start)
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(passes):
            for episode in episodes:
                protonet_step(net, optimizer, [episode], cfg_one)
        net.eval()
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def evaluate(arms, key):  # the same episodes in every draw
        rng = stream(seed, "transfer eval", key)
        acc = {a: np.empty(args.eval_episodes) for a in arms}
        for e in range(args.eval_episodes):
            s, q, _ = album.episode(key, "test", rng, device)
            for a, params in arms.items():
                acc[a][e] = protonet_score(net, params, s, q, cfg)[1]
        return acc

    for key in val_keys:
        for r in range(args.draws):
            path = out / "episodes" / f"{key}_draw{r}.csv"
            if path.is_file():
                continue
            episodes = support(key, r)
            arms = {f"{s}+ft": finetune(state, episodes) for s, state in starts.items()}
            if r == 0:
                arms.update({f"{s} alone": state for s, state in starts.items()})
            acc = evaluate(arms, key)
            tmp = path.with_suffix(".tmp.csv")
            pd.DataFrame({"episode": np.arange(args.eval_episodes), **acc}).round(4).to_csv(tmp, index=False)
            os.replace(tmp, path)
            ref = acc[f"{args.reference}+ft"].mean() if f"{args.reference}+ft" in acc else float("nan")
            best = max((s for s in names), key=lambda s: acc[f"{s}+ft"].mean())
            log(f"{key} draw {r}: {args.reference}+ft {ref:.2f}%, best {best}+ft "
                f"{acc[f'{best}+ft'].mean() - ref:+.2f} pp")
            del arms, episodes

    report(out, val_keys, names, args.draws, args.reference, seed, on_train, bank, controls)


if __name__ == "__main__":
    main()
