"""Each specialist on its own dataset: own specialist vs the root and the continued root (analysis only, no training).

Uses an unseen_study.py run (--study): root.pt, the specialists in <study>/specialists/<dataset>.pt (16 source, 6 val
and 8 test reference specialists, each trained from the root on its dataset's train classes, checkpoint chosen on its
val classes) and the continued root (--continued: learned_init.py --conditioning continued, its model.pt).
Every model is used as it is (no fine-tuning) as a ProtoNet encoder: 5-way episodes with the study's shot and query.

For every dataset and class pool, the three models are scored on the same --episodes episodes (paired):
  test   the dataset's test classes, with the study's own test episodes (stream "test", as in unseen_study.py and
         learned_init.py)
  val    the dataset's val classes, with a fresh stream ("own eval val"), not the episodes that chose the checkpoints
Reported per dataset and pool: accuracy of root, continued and own; own - root, own - continued and continued - root
with 95% CIs (paired bootstrap over episodes); and the specialist's stored numbers: best step and its own-val gain
over step 0 on the episodes that chose it (optimistic: the best of its checks).

What each model has seen of a dataset (read the pools with this in mind):
  train datasets (16)  root: trained on the train classes, checkpoint chosen on the val classes; continued: trained
                       further on the TEST classes (learned_init.py); own: train classes, checkpoint on the val classes.
                       Test pool favors continued (it trained there); val pool is the cleaner comparison.
  val datasets (6)     root: nothing; continued: early stopping on the test classes; own: train classes, val checkpoint.
  test datasets (8)    root and continued: nothing; own: train classes, val checkpoint. Test pool is clean.
A specialist whose best step is 0 is the root itself (own - root = 0 by construction).

Outputs in <study>/own_specialists[_<tag>]/ (resumable per dataset and pool; a rerun only rebuilds the report):
  episodes/<dataset>_<pool>.csv   accuracy (%) of root, continued and own on every episode
  per_dataset.csv                 one row per dataset and pool
  summary.csv                     per role and pool: mean gains and wins / losses (95% CI above / below 0)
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
from run import paired_difference, save_json
from specialist_study import log, protonet_score
from transfer_table import load_start

NOTES = {("train", "test"): "continued trained on these classes",
         ("train", "val"): "root and own chose checkpoints here",
         ("val", "test"): "continued early-stopped here",
         ("val", "val"): "own chose its checkpoint here",
         ("test", "test"): "clean",
         ("test", "val"): "own chose its checkpoint here"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--continued", required=True, type=Path,
                        help="The continued root: learned_init_continued_r8*/model.pt of this study")
    parser.add_argument("--episodes", type=int, default=200, help="Paired episodes per dataset and pool")
    parser.add_argument("--pools", default="test,val", help="Class pools to score on: test, val or both")
    parser.add_argument("--tag", default="", help="Folder suffix")
    args = parser.parse_args()
    pools = [p.strip() for p in args.pools.split(",")]
    if not pools or set(pools) - {"test", "val"}:
        raise ValueError("--pools takes test, val or test,val")

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    seed = settings["seed"]
    role = {k: r for r in ("train", "val", "test") for k in split[r]}
    keys = sorted(k for k in role if (study / "specialists" / f"{k}.pt").is_file())
    missing = sorted(set(role) - set(keys))
    out = study / ("own_specialists" + (f"_{args.tag}" if args.tag else ""))
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    save_json(out / "settings.json", {"continued": str(args.continued), "episodes": args.episodes, "seed": seed,
                                      "shot": settings["shot"], "query": settings["query"]}, match=True)

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = new_encoder(device)
    net.eval()
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
    continued = load_start(args.continued, root, device)
    log(f"{len(keys)} specialists ({', '.join(f'{sum(role[k] == r for k in keys)} {r}' for r in ('train', 'val', 'test'))})"
        f"; no specialist: {missing}; pools {pools}, {args.episodes} paired episodes each")

    rows = []
    for i, key in enumerate(keys):
        path_own = study / "specialists" / f"{key}.pt"
        saved = torch.load(path_own, map_location="cpu", weights_only=True)
        info = {"best_step": int(saved["step"]),
                "stored_val_gain_pp": float(saved["val_pct"] - saved["history"][0]["val_pct"])}
        del saved
        own = None
        for pool in pools:
            path = out / "episodes" / f"{key}_{pool}.csv"
            if not path.is_file():
                if own is None:
                    own = load_start(path_own, root, device)
                arms = {"root": root, "continued": continued, "own": own}
                rng = stream(seed, "test", key) if pool == "test" else stream(seed, "own eval val", key)
                acc = {a: np.empty(args.episodes) for a in arms}
                for e in range(args.episodes):
                    s, q, _ = album.episode(key, pool, rng, device)
                    for a, params in arms.items():
                        acc[a][e] = protonet_score(net, params, s, q, cfg)[1]
                temp = path.with_suffix(".tmp.csv")
                pd.DataFrame({"episode": np.arange(args.episodes), **acc}).round(4).to_csv(temp, index=False)
                os.replace(temp, path)
            df = pd.read_csv(path)
            row = {"dataset": key, "role": role[key], "pool": pool, **info, "episodes": len(df),
                   "root_pct": df["root"].mean(), "continued_pct": df["continued"].mean(), "own_pct": df["own"].mean()}
            for a, b in (("own", "root"), ("own", "continued"), ("continued", "root")):
                d = paired_difference(df[a].values, df[b].values, stream(seed, "bootstrap own", key, pool, a, b))
                row[f"{a}_minus_{b}_pp"] = d["mean_pp"]
                row[f"{a}_minus_{b}_ci"] = f"[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}]"
                row[f"{a}_minus_{b}_sign"] = int(d["ci95_pp"][0] > 0) - int(d["ci95_pp"][1] < 0)
            row["note"] = NOTES[(role[key], pool)]
            rows.append(row)
        log(f"{key} ({role[key]}, {i + 1}/{len(keys)}): " + "; ".join(
            f"{r['pool']}: own {r['own_pct']:.1f}%, own-root {r['own_minus_root_pp']:+.2f}, "
            f"own-continued {r['own_minus_continued_pp']:+.2f}" for r in rows if r["dataset"] == key))
        del own

    table = pd.DataFrame(rows)
    table.round(3).to_csv(out / "per_dataset.csv", index=False)
    summary = []
    for (pool, r), sub in table.groupby(["pool", "role"], sort=False):
        item = {"pool": pool, "role": r, "datasets": len(sub)}
        for a, b in (("own", "root"), ("own", "continued"), ("continued", "root")):
            item[f"{a}-{b} mean_pp"] = sub[f"{a}_minus_{b}_pp"].mean()
            item[f"{a}-{b} win/loss"] = f"{(sub[f'{a}_minus_{b}_sign'] > 0).sum()}/{(sub[f'{a}_minus_{b}_sign'] < 0).sum()}"
        summary.append(item)
    summary = pd.DataFrame(summary)
    summary.round(3).to_csv(out / "summary.csv", index=False)

    show = ["dataset", "role", "best_step", "stored_val_gain_pp", "root_pct", "continued_pct", "own_pct",
            "own_minus_root_pp", "own_minus_root_ci", "own_minus_continued_pp", "own_minus_continued_ci",
            "continued_minus_root_pp", "note"]
    order = {"train": 0, "val": 1, "test": 2}
    with pd.option_context("display.width", 300, "display.max_columns", None, "display.max_rows", None):
        for pool in pools:
            sub = table[table.pool == pool].sort_values(["role", "own_minus_continued_pp"],
                                                        key=lambda c: c.map(order) if c.name == "role" else -c)
            print(f"\nPool {pool}: own specialist vs root and continued root, {args.episodes} paired episodes per dataset "
                  f"(pp; CI = 95% paired bootstrap)")
            print(sub[show].round(2).to_string(index=False))
        print("\nSummary (win/loss = datasets whose 95% CI is above / below 0)")
        print(summary.round(2).to_string(index=False))
    print("\nReading: the test pool is clean only for the 8 test datasets; for the 16 training datasets the continued "
          "root trained on their test classes, so compare those on the val pool.")
    log("Saved to", out)


if __name__ == "__main__":
    main()
