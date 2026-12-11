"""Experiment 1: unlearn a target's harmful sources from the all-source model by task-vector negation.

Compares a cheap edit of the existing all-source FO-Proto-MAML model with the from-scratch specialists of the
cross-fitted check (subset_training.py --mix uniform, plan sets minus_harmful_f<k> and minus_random_f<k>).
For each target, repeat r and fold k:

    theta_S(s)     = theta_all fine-tuned for s FO-Proto-MAML updates on episodes from S only
    tau_S(s)       = theta_S(s) - theta_all
    theta_unl(s,l) = theta_all - l * tau_S(s)

S is the fold's harmful list H_k = all sources minus those of minus_harmful_f<k> (unlearn_harmful), or its
random list R_k = all sources minus those of minus_random_f<k> (unlearn_random, the control). theta_all is
<study>/subset_training_uniform/models/<target>__all__r<rep>.pt. The fine-tune starts a fresh Adam (--ft-lr,
default the config's outer_lr) and takes S's datasets in equal turns in shuffled cycles; one run saves every s in
--steps. (s, l) is chosen over --steps x --lams (l > 0, so the edit is never skipped) by mean accuracy on
--val-episodes variable episodes of the target's val classes (stream "unlearn val", not the checkpoint episodes).

Score: fold 1 on test half T2, fold 2 on T1 (crossfit_halves.json: per target T1, T2, max_way), the same
--test-episodes and stream ("crossfit score", target, half) as the cross-fit scoring cell, ways 5..max_way.
Arms on the same episodes: all, minus_harmful, minus_random (from scratch, existing), unlearn_harmful,
unlearn_random. So all and minus_* reproduce crossfit_scores.csv, and every difference is paired.

Diagnostics (--no-diag to skip), at the chosen s, per list S:
  line.csv    along theta_all - a * tau_S for a in --alphas: query loss and accuracy on --diag-episodes training
              episodes of S's datasets and of the kept sources (all sources minus S), and target val accuracy
  cosine.csv  cos(tau_S, -g_i) for every source i, g_i the mean FO-Proto-MAML gradient at theta_all over
              --grad-episodes training episodes of i; a direction specific to S is high for i in S only

Outputs in <study>/unlearning/ (resumable per target and repeat). Every target and repeat writes its own files, so
runtimes may run different --targets at the same time; each run's report covers every finished run in the folder,
so the runtime that finishes last writes the complete report:
  runs/<target>__r<rep>.json      chosen (s, l) per fold and list, lists, val accuracies
  parts/<target>__r<rep>__<name>.csv   that run's candidates, line and cosine rows (merged into the files below)
  candidates.csv                  val accuracy of every (s, l), per target, repeat, fold and list
  episodes/<target>__<arm>__f<k>__r<rep>.csv   accuracy, way, shot of every score episode
  report.csv                      per target, fold, repeat: test of each arm; paired differences with 95% CIs
  summary.csv                     per target: mean differences over folds and repeats, recovery of minus_harmful's gain
  line.csv, cosine.csv            diagnostics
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
from pair_transfer import protomaml, protomaml_step, score_episodes
from run import paired_difference, save_json
from specialist_study import log

HALF = {1: "T2", 2: "T1"}  # fold k's list was measured on val + the other half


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
    parser.add_argument("--steps", default="50,200", help="Fine-tune lengths s, saved from one run")
    parser.add_argument("--lams", default="0.25,0.5,1", help="Negation scales l (all > 0)")
    parser.add_argument("--ft-lr", type=float, default=None, help="Fine-tune Adam lr (default: the config's outer_lr)")
    parser.add_argument("--val-episodes", type=int, default=100)
    parser.add_argument("--test-episodes", type=int, default=200)
    parser.add_argument("--no-diag", action="store_true")
    parser.add_argument("--alphas", default="0,0.25,0.5,1,1.5,2")
    parser.add_argument("--diag-episodes", type=int, default=40)
    parser.add_argument("--grad-episodes", type=int, default=8)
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
    epu = cfg["episodes_per_update"]
    ft_lr = args.ft_lr if args.ft_lr is not None else cfg["outer_lr"]
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    folds, reps, steps, lams = ints(args.folds), ints(args.reps), sorted(ints(args.steps)), floats(args.lams)
    alphas = floats(args.alphas)
    if not steps or min(steps) < 1 or not lams or min(lams) <= 0:
        raise ValueError("--steps must be positive integers and --lams positive numbers")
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
                if kept - everything:
                    raise ValueError(f"{t}/{name} has sources outside all")
                lists[(t, k, which)] = sorted(everything - kept)
                if not lists[(t, k, which)]:
                    raise ValueError(f"{t}/{name} removes nothing")
            for rep in reps:
                for arm in ("all", f"minus_harmful_f{k}", f"minus_random_f{k}"):
                    if not (trained / "models" / f"{t}__{arm}__r{rep}.pt").is_file():
                        raise FileNotFoundError(trained / "models" / f"{t}__{arm}__r{rep}.pt")
    keys = sorted({k for t in targets for k in [t, *plan[t]["all"]]})

    out = study / "unlearning"
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "episodes").mkdir(exist_ok=True)
    save_json(out / "settings.json", {"method": "task-vector negation", "start": "subset_training_uniform all",
                                      "ft_lr": ft_lr, "episodes_per_update": epu, "inner_steps": cfg["inner_steps"],
                                      "inner_lr": cfg["inner_lr"], "steps": steps, "lams": lams,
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
    names = [n for n, _ in net.named_parameters()]
    if set(names) != set(net.state_dict()):
        raise ValueError("The encoder has buffers; the weight arithmetic expects parameters only")

    def load(path):
        return {k: v.to(device) for k, v in torch.load(path, map_location=device, weights_only=True)["model"].items()}

    def edit(theta, tau, lam):
        return {k: theta[k] - lam * tau[k] for k in names}

    def val_accuracy(state, t, episodes, tag="unlearn val"):
        net.load_state_dict(state)
        net.eval()
        album.way_range = default_ways
        rows = score_episodes(net, album, cfg, t, "val", stream(seed, tag, t), episodes, device)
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

    def finetune(theta, sources, tag):
        """theta fine-tuned on sources' episodes in equal turns; the weights after every s in steps."""
        net.load_state_dict(theta)
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=ft_lr)
        saved = {}
        for step in range(1, steps[-1] + 1):
            batch = []
            for e in range(epu):
                pos = (step - 1) * epu + e
                cycle, index = divmod(pos, len(sources))
                key = str(stream(seed, "unlearn order", *tag, cycle).permutation(sources)[index])
                batch.append(album.episode(key, "train", stream(seed, "unlearn episode", *tag, key, cycle), device))
            protomaml_step(net, optimizer, batch, cfg)
            if step in steps:
                saved[step] = {k: v.detach().clone() for k, v in net.state_dict().items()}
        return saved

    def train_loss(state, datasets, tag):
        """Mean query loss and accuracy on --diag-episodes training episodes, datasets in turn."""
        net.load_state_dict(state)
        net.eval()
        params = {k: v.detach() for k, v in net.named_parameters()}
        rng = stream(seed, "unlearn line", *tag)
        losses, accs = [], []
        for i in range(args.diag_episodes):
            support, query, _ = album.episode(datasets[i % len(datasets)], "train", rng, device)
            loss, acc = protomaml(net, params, support, query, cfg)
            losses.append(loss.item())
            accs.append(acc)
        return float(np.mean(losses)), float(np.mean(accs))

    def mean_gradient(state, key, tag):
        net.load_state_dict(state)
        net.train()
        net.zero_grad(set_to_none=True)
        params = dict(net.named_parameters())
        rng = stream(seed, "unlearn gradient", *tag, key)
        for _ in range(args.grad_episodes):
            support, query, _ = album.episode(key, "train", rng, device)
            loss, _ = protomaml(net, params, support, query, cfg, training=True)
            (loss / args.grad_episodes).backward()
        grad = torch.cat([params[k].grad.reshape(-1) for k in names])
        net.zero_grad(set_to_none=True)
        return grad

    log(f"Unlearning by task-vector negation: {len(targets)} targets, folds {folds}, repeats {reps}; "
        f"fine-tune lr {ft_lr}, s in {steps}, l in {lams}")
    for t in targets:
        for rep in reps:
            run_path = out / "runs" / f"{t}__r{rep}.json"
            if run_path.is_file():
                continue
            theta = load(trained / "models" / f"{t}__all__r{rep}.pt")
            base_val = val_accuracy(theta, t, args.val_episodes)
            record = {"target": t, "rep": rep, "all_val_pct": base_val, "folds": {}}
            cand_rows, line_rows, cos_rows = [], [], []
            taus = {}
            for k in folds:
                record["folds"][k] = {}
                for which in ("harmful", "random"):
                    sources = lists[(t, k, which)]
                    saved = finetune(theta, sources, [t, f"r{rep}", f"f{k}", which])
                    best = None
                    for s in steps:
                        tau = {n: saved[s][n] - theta[n] for n in names}
                        for lam in lams:
                            acc = val_accuracy(edit(theta, tau, lam), t, args.val_episodes)
                            cand_rows.append({"target": t, "rep": rep, "fold": k, "list": which, "s": s, "lam": lam,
                                              "val_pct": acc, "all_val_pct": base_val})
                            if best is None or acc > best[0] + 1e-9:
                                best = (acc, s, lam)
                        if best[1] == s:
                            taus[(k, which)] = tau
                    record["folds"][k][which] = {"sources": sources, "s": best[1], "lam": best[2], "val_pct": best[0]}
                    log(f"{t} r{rep} f{k} {which} ({len(sources)} sources): s {best[1]}, l {best[2]}, "
                        f"val {best[0]:.2f}% (all {base_val:.2f}%)")
                    del saved

                half = HALF[k]
                arms = {"all": theta,
                        "minus_harmful": load(trained / "models" / f"{t}__minus_harmful_f{k}__r{rep}.pt"),
                        "minus_random": load(trained / "models" / f"{t}__minus_random_f{k}__r{rep}.pt")}
                for which in ("harmful", "random"):
                    choice = record["folds"][k][which]
                    arms[f"unlearn_{which}"] = edit(theta, taus[(k, which)], choice["lam"])
                for arm, state in arms.items():
                    rows = score_half(state, t, half)
                    path = out / "episodes" / f"{t}__{arm}__f{k}__r{rep}.csv"
                    temp = path.with_suffix(".tmp.csv")
                    pd.DataFrame(rows, columns=["accuracy", "way", "shot"]).round(4).to_csv(temp, index=False)
                    os.replace(temp, path)
                    log(f"{t} r{rep} f{k} {arm} on {half}: {np.mean([r[0] for r in rows]):.2f}%")
                del arms

            if not args.no_diag:
                everything = sorted(plan[t]["all"])
                for (k, which), tau in taus.items():
                    sources = lists[(t, k, which)]
                    kept = sorted(set(everything) - set(sources))
                    for a in alphas:
                        state = edit(theta, tau, a)
                        s_loss, s_acc = train_loss(state, sources, [t, f"r{rep}", f"f{k}", which, "S"])
                        k_loss, k_acc = train_loss(state, kept, [t, f"r{rep}", f"f{k}", which, "kept"])
                        line_rows.append({"target": t, "rep": rep, "fold": k, "list": which, "alpha": a,
                                          "removed_loss": s_loss, "removed_acc": s_acc,
                                          "kept_loss": k_loss, "kept_acc": k_acc,
                                          "target_val_pct": val_accuracy(state, t, 50, "unlearn line val")})
                flat = {key: torch.cat([tau[n].reshape(-1) for n in names]) for key, tau in taus.items()}
                for source in everything:
                    g = mean_gradient(theta, source, [t, f"r{rep}"])
                    for (k, which), v in flat.items():
                        cos = torch.nn.functional.cosine_similarity(v, -g, dim=0).item()
                        cos_rows.append({"target": t, "rep": rep, "fold": k, "list": which, "source": source,
                                         "in_list": source in lists[(t, k, which)], "cos_tau_neg_grad": cos})
                    del g
                del flat
                log(f"{t} r{rep}: diagnostics done")

            for name, rows in (("candidates", cand_rows), ("line", line_rows), ("cosine", cos_rows)):
                if rows:  # one file per target and repeat, so runtimes on other targets never collide
                    write_csv(pd.DataFrame(rows).round(4), out / "parts" / f"{t}__r{rep}__{name}.csv")
            save_json(run_path, record)
            del taus, theta

    # ---------------- report over every finished run in the folder (any runtime's targets) ----------------
    for name in ("candidates", "line", "cosine"):
        parts = sorted((out / "parts").glob(f"*__{name}.csv"))
        if parts:
            write_csv(pd.concat([pd.read_csv(p) for p in parts], ignore_index=True), out / f"{name}.csv")
    report = []
    for run_path in sorted((out / "runs").glob("*.json")):
        record = json.loads(run_path.read_text())
        t, rep = record["target"], int(record["rep"])
        for fold_key, choice in sorted(record["folds"].items()):
            k = int(fold_key)
            files = {arm: out / "episodes" / f"{t}__{arm}__f{k}__r{rep}.csv"
                     for arm in ("all", "minus_harmful", "minus_random", "unlearn_harmful", "unlearn_random")}
            if not all(p.is_file() for p in files.values()):
                continue
            acc = {arm: pd.read_csv(p)["accuracy"].values for arm, p in files.items()}
            row = {"target": t, "fold": k, "scored_on": HALF[k], "rep": rep,
                   "s_harmful": choice["harmful"]["s"], "lam_harmful": choice["harmful"]["lam"],
                   "s_random": choice["random"]["s"], "lam_random": choice["random"]["lam"],
                   **{arm: round(float(a.mean()), 2) for arm, a in acc.items()}}
            for a, b in (("unlearn_harmful", "all"), ("unlearn_random", "all"),
                         ("unlearn_harmful", "unlearn_random"), ("minus_harmful", "all"),
                         ("unlearn_harmful", "minus_harmful")):
                d = paired_difference(acc[a], acc[b], stream(seed, "bootstrap unlearning", t, k, rep, a, b))
                row[f"{a}-{b}"] = round(d["mean_pp"], 2)
                row[f"{a}-{b} ci"] = f"[{d['ci95_pp'][0]:.1f}, {d['ci95_pp'][1]:.1f}]"
            report.append(row)
    if not report:
        return
    table = pd.DataFrame(report)
    write_csv(table, out / "report.csv")
    summary = []
    for t, g in table.groupby("target"):
        uh, ur = g["unlearn_harmful-all"].mean(), g["unlearn_random-all"].mean()
        mh, hr = g["minus_harmful-all"].mean(), g["unlearn_harmful-unlearn_random"].mean()
        summary.append({"target": t, "runs": len(g), "unlearn_harmful-all": uh,
                        "positive": int((g["unlearn_harmful-all"] > 0).sum()), "unlearn_random-all": ur,
                        "unlearn_harmful-unlearn_random": hr, "minus_harmful-all": mh,
                        "recovery": uh / mh if mh > 0 else float("nan")})
    summary = pd.DataFrame(summary)
    write_csv(summary.round(3), out / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print("\n" + table.to_string(index=False))
        print("\n" + summary.round(2).to_string(index=False))
    works = bool((summary["unlearn_harmful-all"] > 0).all() and (summary["unlearn_harmful-unlearn_random"] > 0).all())
    replaces = works and bool((summary["recovery"] >= 0.5).all())
    log(f"Rule over {', '.join(summary['target'])}: works {works}; "
        f"recovers at least half of minus_harmful's gain on every target {replaces}")
    log("Saved to", out)


if __name__ == "__main__":
    main()
