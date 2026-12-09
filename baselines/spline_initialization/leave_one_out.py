"""Leave-one-out transfer: FO-Proto-MAML from scratch on all datasets of a pool, and on the pool without one dataset.

Uses the study folder of root_study.py (--study: settings.json, split.json, class_split.json, init.pt) and its
config (--config, e.g. balanced_10shot.json).

    T_{i->j} = acc_j(theta_all) - acc_j(theta_{all \\ i})

T > 0: dataset i helps target j (removing it lowers j's accuracy); T < 0: i hurts j (removing it helps).

Runs (--runs, default all of them, in this order):
  all          the whole pool (--pool, default the 22 train and val datasets)
  all_rep<r>   the whole pool again with other training episode streams (r = 1 .. --reps - 1): run-to-run noise
  minus_<i>    the pool without dataset i, for every i in the pool

Training (as root_study.py, with FO-Proto-MAML): from the study's init.pt, 5-way episodes with the config's shot,
datasets in seeded cycles. Every run uses the same cycle order with its left-out dataset dropped, and dataset d's
episode in cycle c comes from its own stream (d, c), so a dataset's training episodes are identical across runs
(common random numbers: T is not blurred by different episode draws). all_rep<r> changes the order and episodes.
Checkpoint: every --validate-every updates, mean accuracy over the pool's targets on --val-episodes variable
episodes of each target's val classes (the same episodes at every check and in every run); step 0 is a candidate;
stop after --patience checks without improvement (specialist_study.train_model). One shared checkpoint per run;
the per-target val curves are saved too.
Score: every pool target on --test-episodes variable episodes of its test classes, the same episodes as
pair_transfer.py (stream "pair test"), so leave-one-out, alone and pair runs are paired episode by episode.

Outputs in <study>/leave_one_out/ (resumable per run):
  models/<run>.pt, curves/<run>.json, episodes/<run>.csv (target, accuracy, way, shot)
  report_long.csv    per removed dataset i and target j: T with a 95% paired-bootstrap interval
  T.csv              removed dataset (rows) x target (columns)
  noise.csv          per target: all_rep<r> - all, the run-to-run difference T has to exceed
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import specialist_study
from episodes import Album, stream
from learner import new_encoder
from pair_transfer import protomaml_step, score_episodes
from run import paired_difference, save_json
from specialist_study import log, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--pool", default="train,val", help="train / val / test / all or names")
    parser.add_argument("--runs", default="", help="Comma-separated run names (default: all, all_rep*, minus_*)")
    parser.add_argument("--reps", type=int, default=2, help="Runs on the whole pool (1 + noise repeats)")
    parser.add_argument("--updates", type=int, default=8000, help="Maximum updates per run")
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--val-episodes", type=int, default=20, help="Variable episodes per target per check")
    parser.add_argument("--test-episodes", type=int, default=200, help="Variable episodes per target")
    parser.add_argument("--lr", type=float, default=None, help="Outer Adam learning rate (default: the config's outer_lr)")
    args = parser.parse_args()
    # specialist_study.train_model reads index 0 for a non-root model
    args.updates, args.every, args.patience = ((args.updates,) * 2, (args.validate_every,) * 2, (args.patience,) * 2)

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
    lr = args.lr if args.lr is not None else cfg["outer_lr"]

    pool = []
    for item in (t.strip() for t in args.pool.split(",") if t.strip()):
        pool += sorted(k for k in role if item == "all" or role[k] == item) if item in ("train", "val", "test", "all") else [item]
    pool = sorted(dict.fromkeys(pool))
    if set(pool) - set(role) or len(pool) < 3:
        raise ValueError(f"Bad --pool: {args.pool}")
    every_run = ["all"] + [f"all_rep{r}" for r in range(1, args.reps)] + [f"minus_{i}" for i in pool]
    runs = [r.strip() for r in args.runs.split(",") if r.strip()] or every_run
    if set(runs) - set(every_run):
        raise ValueError(f"Unknown runs {sorted(set(runs) - set(every_run))}; known: {every_run}")

    out = study / "leave_one_out"
    for sub in ("models", "curves", "episodes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    save_json(out / "settings.json", {"learner": "fo-proto-maml", "pool": pool, "inner_steps": cfg["inner_steps"],
                                      "inner_lr": cfg["inner_lr"], "outer_lr": lr,
                                      "episodes_per_update": cfg["episodes_per_update"], "updates": args.updates[0],
                                      "validate_every": args.every[0], "patience": args.patience[0],
                                      "val_episodes": args.val_episodes, "test_episodes": args.test_episodes,
                                      "seed": seed, "start": "study init.pt", "checkpoint": "shared, mean val"},
              match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in pool}}, {"source": [], "validation": pool, "test": []})
    for k in pool:
        album.classes[k] = classes[k]
    init = torch.load(study / "init.pt", map_location=device, weights_only=True)["model"]
    net = new_encoder(device)
    specialist_study.STEP = protomaml_step  # train_model's update rule
    log(f"Leave-one-out on {len(pool)} datasets: {len(runs)} runs; FO-Proto-MAML lr {lr}, "
        f"{cfg['inner_steps']} inner steps at {cfg['inner_lr']}, up to {args.updates[0]} updates, "
        f"checks every {args.every[0]} on {args.val_episodes} val episodes per target")

    for name in runs:
        path = out / "episodes" / f"{name}.csv"
        if path.is_file():
            continue
        left_out = name[len("minus_"):] if name.startswith("minus_") else None
        train_keys = [k for k in pool if k != left_out]
        tag = [name] if name.startswith("all_rep") else []  # repeats change the streams; minus_* share all's

        def sampler(step):
            for e in range(cfg["episodes_per_update"]):
                pos = (step - 1) * cfg["episodes_per_update"] + e
                cycle, index = divmod(pos, len(train_keys))
                order = [str(k) for k in stream(seed, "loo order", *tag, cycle).permutation(pool) if k != left_out]
                key = order[index]
                yield album.episode(key, "train", stream(seed, "loo train", *tag, key, cycle), device)

        curves = []

        def validate(model):
            model.eval()
            per_target = {j: float(np.mean([r[0] for r in score_episodes(
                model, album, cfg, j, "val", stream(seed, "loo val", j), args.val_episodes, device)])) for j in pool}
            model.train()
            curves.append(per_target)
            return float(np.mean(list(per_target.values())))

        saved = train_model(name, net, init, lr, cfg, args, device, out / "models" / f"{name}.pt", sampler, validate)
        if curves:  # empty when the finished model was loaded
            save_json(out / "curves" / f"{name}.json", {"steps": [h["step"] for h in saved["history"]][-len(curves):],
                                                       "val_pct": curves})
        net.load_state_dict(saved["model"])
        net.eval()
        rows = []
        for j in pool:
            for acc, way, shot in score_episodes(net, album, cfg, j, "test", stream(seed, "pair test", j),
                                                 args.test_episodes, device):
                rows.append((j, acc, way, shot))
        temp = path.with_suffix(".tmp.csv")
        pd.DataFrame(rows, columns=["target", "accuracy", "way", "shot"]).round(4).to_csv(temp, index=False)
        os.replace(temp, path)
        table = pd.DataFrame(rows, columns=["target", "accuracy", "way", "shot"])
        log(f"{name}: best step {saved['step']}, val {saved['val_pct']:.2f}%, "
            f"test mean over targets {table.groupby('target')['accuracy'].mean().mean():.2f}%")

    # ---------------- report over every finished run ----------------
    if not (out / "episodes" / "all.csv").is_file():
        log("No 'all' run yet: no report")
        return
    acc = {p.stem: pd.read_csv(p) for p in sorted((out / "episodes").glob("*.csv")) if not p.name.endswith(".tmp.csv")}
    base = acc["all"]

    def target_acc(table, j):
        return table.loc[table["target"] == j, "accuracy"].values

    long, noise = [], []
    for name, table in acc.items():
        if name == "all":
            continue
        for j in pool:
            d = paired_difference(target_acc(base, j), target_acc(table, j), stream(seed, "bootstrap loo", name, j))
            row = {"run": name, "target": j, "target_role": role[j], "acc_all": target_acc(base, j).mean(),
                   "acc_run": target_acc(table, j).mean(), "diff_pp": d["mean_pp"],
                   "ci_low": d["ci95_pp"][0], "ci_high": d["ci95_pp"][1]}
            if name.startswith("minus_"):
                i = name[len("minus_"):]
                long.append({"removed": i, "removed_role": role[i], "own": i == j, **row,
                             "T_pp": d["mean_pp"],
                             "sign": int(d["ci95_pp"][0] > 0) - int(d["ci95_pp"][1] < 0)})
            else:  # all - all_rep: run-to-run noise
                noise.append(row)
    if long:
        long = pd.DataFrame(long)
        long.round(4).to_csv(out / "report_long.csv", index=False)
        long.pivot(index="removed", columns="target", values="T_pp").round(3).to_csv(out / "T.csv")
        off = long[~long["own"]]
        log(f"T over {len(off)} pairs (i != j): mean {off['T_pp'].mean():+.2f} pp, "
            f"{(off['sign'] > 0).sum()} helpful and {(off['sign'] < 0).sum()} harmful by the 95% interval; "
            f"own data (i = j): mean {long[long['own']]['T_pp'].mean():+.2f} pp")
    if noise:
        noise = pd.DataFrame(noise)
        noise.round(4).to_csv(out / "noise.csv", index=False)
        log(f"Run-to-run noise (all - all_rep): mean |diff| {noise['diff_pp'].abs().mean():.2f} pp over targets, "
            f"max {noise['diff_pp'].abs().max():.2f} pp")
    log("Saved to", out)


if __name__ == "__main__":
    main()
