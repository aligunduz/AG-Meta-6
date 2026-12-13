"""Train a target on its own data plus a chosen set of source datasets (fixed target share, or equal turns).

Tests whether the choice of training sources matters for a target j, with the amount of target training held
fixed. For each target and each named source set in --plan (a JSON file):

    {"PLT_VIL": {"alone": [], "all": ["ACT_40", ...], "minus_harmful": [...], "minus_random": [...]}, ...}

FO-Proto-MAML from the study's init.pt (as pair_transfer.py). --mix uniform: the target and the set's datasets take
equal turns in shuffled cycles, as in the root and pool runs (outputs in subset_training_uniform/). --mix share (default): per update, round(--target-share * episodes per update)
episodes come from the target's train classes (at least one) and the rest from the set's datasets in seeded cycles;
an empty set trains on the target alone. Target episodes come from the same streams for every set of a repeat
(common random numbers), so sets differ only in their source episodes. --reps repeats use other streams.
Checkpoint: every --validate-every updates on --val-episodes variable episodes of the target's val classes, the
same episodes as pair_transfer.py ("pair val"); step 0 is a candidate; patience --patience; at most --updates.
Score: --test-episodes variable episodes of the target's test classes, the same as pair_transfer.py ("pair test"),
so every set, repeat and earlier alone, pair and pool run of the target is paired episode by episode.
--learner protonet trains ProtoNet instead (specialist_study.protonet_step: nearest-prototype loss, same Adam,
clipping and budget) and checkpoints and scores it with prototypes only (no inner steps), on the same episodes;
its outputs go to a folder of their own (subset_training[_uniform]_protonet/). --tag adds a suffix to the output
folder, for runs whose settings differ from an existing folder's (e.g. --tag t50: subset_training_t50/).

Outputs in <study>/subset_training/ (resumable per run <target>__<set>__r<rep>):
  models/, episodes/<run>.csv (accuracy, way, shot)
  report.csv     per target, set and repeat: best step, val, test; difference to --reference with a 95% paired
                 bootstrap interval over test episodes (training noise is in the spread over repeats, not in it)
  summary.csv    per target and set: mean test over repeats and mean difference to --reference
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
from specialist_study import log, protonet_step, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--plan", required=True, type=Path, help="JSON: {target: {set name: [source datasets]}}")
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument("--rep-list", default="", help="Run only these repeats, e.g. 1 (default: 0 .. --reps - 1); "
                                                       "lets a second process run another repeat beside the first")
    parser.add_argument("--reference", default="all", help="Set every other set is compared with")
    parser.add_argument("--mix", choices=("share", "uniform"), default="share",
                        help="share: --target-share of each update from the target, the rest from the set; uniform: the "
                             "target and its set's datasets take equal turns in shuffled cycles, as the root and pool runs")
    parser.add_argument("--target-share", type=float, default=0.5, help="With --mix share: share of each update from the target")
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--val-episodes", type=int, default=50)
    parser.add_argument("--test-episodes", type=int, default=200)
    parser.add_argument("--lr", type=float, default=None, help="Outer Adam learning rate (default: the config's outer_lr)")
    parser.add_argument("--learner", choices=("protomaml", "protonet"), default="protomaml",
                        help="protomaml: FO-Proto-MAML (default); protonet: ProtoNet, scored with prototypes only")
    parser.add_argument("--tag", default="", help="Suffix of the output folder (runs with other settings, e.g. t50)")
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
    epu = cfg["episodes_per_update"]
    n_target = min(epu, max(1, round(args.target_share * epu)))

    plan = json.loads(args.plan.read_text())
    for target, sets in plan.items():
        if target not in role:
            raise ValueError(f"Unknown target {target}")
        for name, sources in sets.items():
            if set(sources) - set(role) or target in sources or len(set(sources)) != len(sources):
                raise ValueError(f"{target}/{name}: sources must be distinct known datasets other than the target")
            if sources and n_target == epu and args.mix == "share":
                raise ValueError(f"{target}/{name}: --target-share leaves no source episodes")
        if args.reference not in sets:
            raise ValueError(f"{target}: the plan has no set named {args.reference!r} (--reference)")
    keys = sorted({k for t, sets in plan.items() for k in [t, *[s for v in sets.values() for s in v]]})

    protonet = args.learner == "protonet"
    # how checkpoints and scores adapt to an episode: FO-Proto-MAML's inner loop, or prototypes only for ProtoNet
    ecfg = {**cfg, "inner_steps": 0} if protonet else cfg
    out = study / (("subset_training" if args.mix == "share" else "subset_training_uniform")
                   + ("_protonet" if protonet else "") + (f"_{args.tag}" if args.tag else ""))
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "episodes").mkdir(exist_ok=True)
    learner_settings = ({"learner": "protonet", "eval": "prototypes only"} if protonet else
                        {"learner": "fo-proto-maml", "inner_steps": cfg["inner_steps"], "inner_lr": cfg["inner_lr"]})
    save_json(out / "settings.json", {**learner_settings, "outer_lr": lr, "episodes_per_update": epu,
                                      "updates": args.updates[0],
                                      **({"target_episodes_per_update": n_target} if args.mix == "share"
                                         else {"mix": "uniform"}),
                                      "validate_every": args.every[0], "patience": args.patience[0],
                                      "val_episodes": args.val_episodes, "test_episodes": args.test_episodes,
                                      "seed": seed, "start": "study init.pt"}, match=True)
    plan_path = out / "plan.json"
    if plan_path.is_file():  # a run's set must not change under it
        old = json.loads(plan_path.read_text())
        for t, sets in plan.items():
            for name, sources in sets.items():
                if name in old.get(t, {}) and sorted(old[t][name]) != sorted(sources):
                    raise ValueError(f"{t}/{name} differs from the saved plan in {plan_path}; use a new set name")
        merged = {t: {**old.get(t, {}), **plan.get(t, {})} for t in set(old) | set(plan)}
    else:
        merged = plan
    save_json(plan_path, merged)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]
    init = torch.load(study / "init.pt", map_location=device, weights_only=True)["model"]
    net = new_encoder(device)
    specialist_study.STEP = protonet_step if protonet else protomaml_step  # train_model's update rule
    reps = [int(r) for r in args.rep_list.split(",") if r.strip()] or list(range(args.reps))
    n_runs = sum(len(s) for s in plan.values()) * len(reps)
    mix_text = (f"{n_target} of {epu} episodes per update from the target" if args.mix == "share"
                else "target and sources in equal turns")
    log(f"Subset training: {len(plan)} targets, {n_runs} runs; {mix_text}; "
        f"{'ProtoNet' if protonet else 'FO-Proto-MAML'} lr {lr}, "
        f"checks every {args.every[0]}, up to {args.updates[0]} updates")

    for target, sets in plan.items():
        for rep in reps:
            tag = [f"rep{rep}"] if rep else []
            for set_name, sources in sets.items():
                name = f"{target}__{set_name}__r{rep}"
                path = out / "episodes" / f"{name}.csv"
                if path.is_file():
                    continue
                sources = sorted(sources)

                def uniform_sampler(step):  # as the root and pool runs: datasets in shuffled cycles, equal turns
                    datasets = sorted([target, *sources])
                    for e in range(epu):
                        pos = (step - 1) * epu + e
                        cycle, index = divmod(pos, len(datasets))
                        key = str(stream(seed, "subset order", *tag, target, set_name, cycle).permutation(datasets)[index])
                        yield album.episode(key, "train", stream(seed, "subset source", *tag, key, cycle), device)

                def share_sampler(step):
                    for e in range(n_target if sources else epu):
                        t_pos = (step - 1) * (n_target if sources else epu) + e
                        yield album.episode(target, "train", stream(seed, "subset target", *tag, target, t_pos), device)
                    if sources:
                        for e in range(epu - n_target):
                            s_pos = (step - 1) * (epu - n_target) + e
                            cycle, index = divmod(s_pos, len(sources))
                            key = str(stream(seed, "subset order", *tag, target, set_name, cycle).permutation(sources)[index])
                            yield album.episode(key, "train", stream(seed, "subset source", *tag, key, cycle), device)

                def validate(model):
                    model.eval()
                    rows = score_episodes(model, album, ecfg, target, "val", stream(seed, "pair val", target),
                                          args.val_episodes, device)
                    model.train()
                    return float(np.mean([r[0] for r in rows]))

                sampler = uniform_sampler if args.mix == "uniform" else share_sampler
                saved = train_model(name, net, init, lr, cfg, args, device, out / "models" / f"{name}.pt", sampler,
                                    validate)
                net.load_state_dict(saved["model"])
                net.eval()
                rows = score_episodes(net, album, ecfg, target, "test", stream(seed, "pair test", target),
                                      args.test_episodes, device)
                temp = path.with_suffix(".tmp.csv")
                pd.DataFrame(rows, columns=["accuracy", "way", "shot"]).round(4).to_csv(temp, index=False)
                os.replace(temp, path)
                log(f"{name} ({len(sources)} sources): best step {saved['step']}, val {saved['val_pct']:.2f}%, "
                    f"test {np.mean([r[0] for r in rows]):.2f}%")

    # ---------------- report over every finished run ----------------
    report = []
    for csv in sorted((out / "episodes").glob("*.csv")):
        if csv.name.endswith(".tmp.csv"):
            continue
        target, set_name, rep = csv.stem.split("__")
        # other runtimes write into the same folder on Drive: a run whose files have not fully synced here yet
        # (e.g. its CSV is visible but its model is not) is left out of this report instead of stopping it
        try:
            acc = pd.read_csv(csv)["accuracy"].values
            saved = torch.load(out / "models" / f"{csv.stem}.pt", map_location="cpu", weights_only=True)
        except Exception as error:
            log(f"Report: skipping {csv.stem} ({type(error).__name__}: {error})")
            continue
        row = {"target": target, "set": set_name, "rep": int(rep[1:]),
               "n_sources": len(merged.get(target, {}).get(set_name, [])), "best_step": int(saved["step"]),
               "val_pct": float(saved["val_pct"]), "test_pct": float(acc.mean())}
        ref = out / "episodes" / f"{target}__{args.reference}__{rep}.csv"
        if set_name != args.reference and ref.is_file():
            try:
                ref_acc = pd.read_csv(ref)["accuracy"].values
            except Exception as error:
                log(f"Report: no reference difference for {csv.stem} ({type(error).__name__}: {error})")
                ref_acc = None
            if ref_acc is not None and len(ref_acc) == len(acc):
                d = paired_difference(acc, ref_acc, stream(seed, "bootstrap subset", csv.stem))
                row.update({"diff_pp": d["mean_pp"], "ci_low": d["ci95_pp"][0], "ci_high": d["ci95_pp"][1]})
        report.append(row)
    if not report:
        return
    table = pd.DataFrame(report)
    table.round(3).to_csv(out / "report.csv", index=False)
    agg = {"test_pct": "mean", "rep": "count"}
    if "diff_pp" in table:
        agg.update({"diff_pp": ["mean", "min", "max"]})
    summary = table.groupby(["target", "set"]).agg(agg)
    summary.columns = ["_".join(c) if c[1] else c[0] for c in summary.columns]
    summary = summary.rename(columns={"rep_count": "reps"}).reset_index()
    summary.round(3).to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", None):
        print("\n" + summary.round(2).to_string(index=False))
    log("Saved to", out)


if __name__ == "__main__":
    main()
