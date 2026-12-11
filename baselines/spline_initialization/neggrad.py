"""Experiment 1c: unlearn a target's harmful sources from the all-source model by gradient ascent with retain descent.

Starts from the all-source FO-Proto-MAML model of subset_training.py --mix uniform (as unlearning.py) and, per
target, repeat r, fold k and list S, takes FO-Proto-MAML updates on

    L(theta) = L_R(theta) - a * L_S(theta)        (descent on R, ascent on S; "NegGrad+")

where L_S is the mean query loss of --episodes episodes from S's datasets (equal turns in shuffled cycles) and
L_R the same from R = target + all sources not in S. S is the fold's harmful list H_k (all sources minus those of
minus_harmful_f<k>; neggrad_harmful) or random list R_k (all sources minus those of minus_random_f<k>;
neggrad_random, the control). One run per a in --alphas saves the weights after every s in --steps; a fresh Adam
(--lr, default the config's outer_lr) and the same gradient clipping (norm 10) as training.

Control retain_harmful: the same updates with a = 0 on R = target + all sources not in H_k (descent only), so a
gain of neggrad_harmful over it is the ascent's, not extra training's. (--no-retain skips it.)

(s, a) is chosen by mean accuracy on --val-episodes variable episodes of the target's val classes
("neggrad val"); retain_harmful chooses s the same way. Score: fold 1 on test half T2, fold 2 on T1, the same
--test-episodes and stream ("crossfit score", target, half) as unlearning.py, so all, minus_harmful and
minus_random reproduce crossfit_scores.csv.

Outputs in <study>/neggrad/ (resumable per target and repeat; runtimes may run different --targets at once; the
report covers every finished run in the folder):
  runs/<target>__r<rep>.json, parts/<target>__r<rep>__candidates.csv, episodes/<target>__<arm>__f<k>__r<rep>.csv
  report.csv, summary.csv, candidates.csv
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episodes import Album, stream
from learner import new_encoder
from pair_transfer import protomaml, score_episodes
from run import paired_difference, save_json
from specialist_study import log

HALF = {1: "T2", 2: "T1"}


def floats(text):
    return [float(x) for x in text.split(",") if x.strip()]


def ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--targets", default="DOG,PLT_VIL")
    parser.add_argument("--folds", default="1,2")
    parser.add_argument("--reps", default="0,1")
    parser.add_argument("--plan", type=Path, default=None,
                        help="Plan with all, minus_harmful_f<k>, minus_random_f<k> (default: subset_training_uniform/plan.json)")
    parser.add_argument("--halves", type=Path, default=None, help="Default: <study>/crossfit_halves.json")
    parser.add_argument("--alphas", default="0.25,0.5,1", help="Ascent weights a (all > 0)")
    parser.add_argument("--steps", default="50,100,200", help="Update counts s, saved from one run per a")
    parser.add_argument("--episodes", type=int, default=None,
                        help="Episodes per update for each of R and S (default: the config's episodes_per_update)")
    parser.add_argument("--lr", type=float, default=None, help="Adam lr (default: the config's outer_lr)")
    parser.add_argument("--no-retain", action="store_true", help="Skip the descent-only control retain_harmful")
    parser.add_argument("--val-episodes", type=int, default=100)
    parser.add_argument("--test-episodes", type=int, default=200)
    args = parser.parse_args()

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    seed = settings["seed"]
    role = {k: r for r in ("train", "val", "test") for k in split[r]}
    cfg = json.loads(args.config.read_text())
    for k in ("shot", "query"):
        if cfg[k] != settings[k]:
            raise ValueError(f"--config has {k} {cfg[k]}, the study used {settings[k]}")
    for k in ("eval_way", "eval_shot"):
        if list(cfg[k]) != list(settings[k]):
            raise ValueError(f"--config has {k} {cfg[k]}, the study used {settings[k]}")
    per = args.episodes or cfg["episodes_per_update"]
    lr = args.lr if args.lr is not None else cfg["outer_lr"]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    folds, reps, steps, alphas = ints(args.folds), ints(args.reps), sorted(ints(args.steps)), floats(args.alphas)
    if not steps or min(steps) < 1 or not alphas or min(alphas) <= 0:
        raise ValueError("--steps must be positive integers and --alphas positive numbers")
    if set(folds) - set(HALF):
        raise ValueError("--folds must be 1 and/or 2")

    trained = study / "subset_training_uniform"
    plan = json.loads((args.plan or trained / "plan.json").read_text())
    halves = json.loads((args.halves or study / "crossfit_halves.json").read_text())
    lists = {}
    for t in targets:
        if t not in role or t not in plan or t not in halves:
            raise ValueError(f"{t}: needs a role, a plan entry and halves")
        everything = set(plan[t]["all"])
        for k in folds:
            for which, name in (("harmful", f"minus_harmful_f{k}"), ("random", f"minus_random_f{k}")):
                kept = set(plan[t][name])
                if kept - everything or not everything - kept:
                    raise ValueError(f"{t}/{name}: must keep a strict subset of all")
                lists[(t, k, which)] = sorted(everything - kept)
            for rep in reps:
                for arm in ("all", f"minus_harmful_f{k}", f"minus_random_f{k}"):
                    if not (trained / "models" / f"{t}__{arm}__r{rep}.pt").is_file():
                        raise FileNotFoundError(trained / "models" / f"{t}__{arm}__r{rep}.pt")
    keys = sorted({k for t in targets for k in [t, *plan[t]["all"]]})

    out = study / "neggrad"
    for sub in ("runs", "parts", "episodes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    save_json(out / "settings.json", {"method": "gradient ascent on S + descent on R (NegGrad+)",
                                      "start": "subset_training_uniform all", "lr": lr, "episodes_each": per,
                                      "inner_steps": cfg["inner_steps"], "inner_lr": cfg["inner_lr"],
                                      "alphas": alphas, "steps": steps, "retain_control": not args.no_retain,
                                      "val_episodes": args.val_episodes, "test_episodes": args.test_episodes,
                                      "seed": seed}, match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = dict(classes[k])
    for t in targets:
        for h in ("T1", "T2"):
            if set(halves[t][h]) - set(classes[t]["test"]):
                raise ValueError(f"{t}/{h} has classes outside the target's test classes")
            album.classes[t][h] = list(halves[t][h])
    default_ways = album.way_range
    net = new_encoder(device)

    def load(path):
        return {k: v.to(device) for k, v in torch.load(path, map_location=device, weights_only=True)["model"].items()}

    def val_accuracy(state, t):
        net.load_state_dict(state)
        net.eval()
        album.way_range = default_ways
        rows = score_episodes(net, album, cfg, t, "val", stream(seed, "neggrad val", t), args.val_episodes, device)
        return float(np.mean([r[0] for r in rows]))

    def score_half(state, t, half):
        net.load_state_dict(state)
        net.eval()
        album.way_range = (default_ways[0], int(halves[t]["max_way"]))
        try:
            return score_episodes(net, album, cfg, t, half, stream(seed, "crossfit score", t, half),
                                  args.test_episodes, device)
        finally:
            album.way_range = default_ways

    def episodes(datasets, step, tag):
        for e in range(per):  # equal turns in shuffled cycles
            pos = (step - 1) * per + e
            cycle, index = divmod(pos, len(datasets))
            key = str(stream(seed, "neggrad order", *tag, cycle).permutation(datasets)[index])
            yield album.episode(key, "train", stream(seed, "neggrad episode", *tag, key, cycle), device)

    def run(theta, retain, forget, alpha, tag):
        """Updates on L_R - alpha * L_S from theta; the weights after every s in steps."""
        net.load_state_dict(theta)
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        params = dict(net.named_parameters())
        saved = {}
        for step in range(1, steps[-1] + 1):
            optimizer.zero_grad(set_to_none=True)
            for support, query, _ in episodes(retain, step, [*tag, "retain"]):
                loss, _ = protomaml(net, params, support, query, cfg, training=True)
                (loss / per).backward()
            if alpha > 0:
                for support, query, _ in episodes(forget, step, [*tag, "forget"]):
                    loss, _ = protomaml(net, params, support, query, cfg, training=True)
                    (-alpha * loss / per).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10, error_if_nonfinite=True)
            optimizer.step()
            if step in steps:
                saved[step] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        return saved

    log(f"NegGrad+: {len(targets)} targets, folds {folds}, repeats {reps}; lr {lr}, a in {alphas}, s in {steps}, "
        f"{per} episodes each from R and S per update")
    for t in targets:
        for rep in reps:
            run_path = out / "runs" / f"{t}__r{rep}.json"
            if run_path.is_file():
                continue
            theta = load(trained / "models" / f"{t}__all__r{rep}.pt")
            base_val = val_accuracy(theta, t)
            record = {"target": t, "rep": rep, "all_val_pct": base_val, "folds": {}}
            cand_rows = []
            everything = sorted(plan[t]["all"])
            for k in folds:
                record["folds"][k] = {}
                chosen = {}
                for which in ("harmful", "random", "retain"):
                    if which == "retain" and args.no_retain:
                        continue
                    forget = lists[(t, k, "harmful" if which == "retain" else which)]
                    retain = sorted([t, *[d for d in everything if d not in forget]])
                    best = None
                    for a in ([0.0] if which == "retain" else alphas):
                        saved = run(theta, retain, forget, a, [t, f"r{rep}", f"f{k}", which, f"a{a}"])
                        for s in steps:
                            acc = val_accuracy(saved[s], t)
                            cand_rows.append({"target": t, "rep": rep, "fold": k, "list": which, "alpha": a, "s": s,
                                              "val_pct": acc, "all_val_pct": base_val})
                            if best is None or acc > best[0] + 1e-9:
                                best = (acc, a, s)
                                chosen[which] = saved[s]
                        del saved
                    record["folds"][k][which] = {"forget": forget, "alpha": best[1], "s": best[2], "val_pct": best[0]}
                    log(f"{t} r{rep} f{k} {which} ({len(forget)} {'kept out' if which == 'retain' else 'ascended'}): "
                        f"a {best[1]}, s {best[2]}, val {best[0]:.2f}% (all {base_val:.2f}%)")
                arms = {"all": theta,
                        "minus_harmful": load(trained / "models" / f"{t}__minus_harmful_f{k}__r{rep}.pt"),
                        "minus_random": load(trained / "models" / f"{t}__minus_random_f{k}__r{rep}.pt"),
                        "neggrad_harmful": chosen["harmful"], "neggrad_random": chosen["random"]}
                if "retain" in chosen:
                    arms["retain_harmful"] = chosen["retain"]
                for arm, state in arms.items():
                    rows = score_half(state, t, HALF[k])
                    write_csv(pd.DataFrame(rows, columns=["accuracy", "way", "shot"]).round(4),
                              out / "episodes" / f"{t}__{arm}__f{k}__r{rep}.csv")
                    log(f"{t} r{rep} f{k} {arm} on {HALF[k]}: {np.mean([r[0] for r in rows]):.2f}%")
                del arms, chosen
            write_csv(pd.DataFrame(cand_rows).round(4), out / "parts" / f"{t}__r{rep}__candidates.csv")
            save_json(run_path, record)
            del theta

    # ---------------- report over every finished run in the folder (any runtime's targets) ----------------
    parts = sorted((out / "parts").glob("*__candidates.csv"))
    if parts:
        write_csv(pd.concat([pd.read_csv(p) for p in parts], ignore_index=True), out / "candidates.csv")
    report = []
    for run_path in sorted((out / "runs").glob("*.json")):
        record = json.loads(run_path.read_text())
        t, rep = record["target"], int(record["rep"])
        for fold_key, choice in sorted(record["folds"].items()):
            k = int(fold_key)
            arms = ["all", "minus_harmful", "minus_random", "neggrad_harmful", "neggrad_random"]
            if "retain" in choice:
                arms.append("retain_harmful")
            files = {arm: out / "episodes" / f"{t}__{arm}__f{k}__r{rep}.csv" for arm in arms}
            if not all(p.is_file() for p in files.values()):
                continue
            acc = {arm: pd.read_csv(p)["accuracy"].values for arm, p in files.items()}
            row = {"target": t, "fold": k, "scored_on": HALF[k], "rep": rep,
                   "a_harmful": choice["harmful"]["alpha"], "s_harmful": choice["harmful"]["s"],
                   "a_random": choice["random"]["alpha"], "s_random": choice["random"]["s"],
                   **{arm: round(float(a.mean()), 2) for arm, a in acc.items()}}
            pairs = [("neggrad_harmful", "all"), ("neggrad_random", "all"), ("neggrad_harmful", "neggrad_random"),
                     ("minus_harmful", "all"), ("neggrad_harmful", "minus_harmful")]
            if "retain_harmful" in acc:
                pairs += [("neggrad_harmful", "retain_harmful"), ("retain_harmful", "all")]
            for a, b in pairs:
                d = paired_difference(acc[a], acc[b], stream(seed, "bootstrap neggrad", t, k, rep, a, b))
                row[f"{a}-{b}"] = round(d["mean_pp"], 2)
                row[f"{a}-{b} ci"] = f"[{d['ci95_pp'][0]:.1f}, {d['ci95_pp'][1]:.1f}]"
            report.append(row)
    if not report:
        return
    table = pd.DataFrame(report)
    write_csv(table, out / "report.csv")
    summary = []
    for t, g in table.groupby("target"):
        nh, mh = g["neggrad_harmful-all"].mean(), g["minus_harmful-all"].mean()
        row = {"target": t, "runs": len(g), "neggrad_harmful-all": nh,
               "positive": int((g["neggrad_harmful-all"] > 0).sum()), "neggrad_random-all": g["neggrad_random-all"].mean(),
               "neggrad_harmful-neggrad_random": g["neggrad_harmful-neggrad_random"].mean(), "minus_harmful-all": mh,
               "recovery": nh / mh if mh > 0 else float("nan")}
        if "neggrad_harmful-retain_harmful" in g:
            row["neggrad_harmful-retain_harmful"] = g["neggrad_harmful-retain_harmful"].mean()
            row["retain_harmful-all"] = g["retain_harmful-all"].mean()
        summary.append(row)
    summary = pd.DataFrame(summary)
    write_csv(summary.round(3), out / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print("\n" + table.to_string(index=False))
        print("\n" + summary.round(2).to_string(index=False))
    works = bool((summary["neggrad_harmful-all"] > 0).all() and (summary["neggrad_harmful-neggrad_random"] > 0).all())
    if "neggrad_harmful-retain_harmful" in summary:
        works = works and bool((summary["neggrad_harmful-retain_harmful"] > 0).all())
    replaces = works and bool((summary["recovery"] >= 0.5).all())
    log(f"Rule over {', '.join(summary['target'])}: works {works}; "
        f"recovers at least half of minus_harmful's gain on every target {replaces}")
    log("Saved to", out)


if __name__ == "__main__":
    main()
