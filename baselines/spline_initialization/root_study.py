"""New study, step 1: the root trained on 5-way fixed-shot episodes and selected on variable-way, variable-shot episodes.

Protocol (config, e.g. balanced_10shot.json):
  training      5-way episodes with the config's shot (10) and query (15), from the train classes of the training
                datasets, sampled exactly as in unseen_study.py (dataset order and episode streams)
  val / test    variable episodes: way drawn from eval_way (capped by the classes in the pool), one shot per episode
                drawn from eval_shot, the same query count (episodes.py, Album.episode(variable=True))

The dataset split and class split are built as in unseen_study.py (make_split / fixed_split, split_classes) from the
same seeds. A class is eligible only if it has max(5, shot, eval_shot high) + query images, so a class with fewer
images than the new protocol needs drops out and the splits can differ from an older study; --compare-study names
an older study folder and logs every difference in split.json and class_split.json.

Root: from a seeded fresh init (init.pt), ProtoNet with Adam at the config's outer_lr, up to --root-updates
updates; every --root-validate-every updates it is scored on --val-episodes variable episodes per training dataset
from their val classes (stream "val variable", the same episodes at every check); step 0 is a candidate and
training stops after --root-patience checks without improvement (specialist_study.train_model).

Outputs in <output>/unseen_study/protonet_seed<seed>_split<split_seed>[_<train_set>]_<shot>shot_var/, in the same
format as unseen_study.py, so the later scripts can read the folder: settings.json, split.json, class_split.json,
init.pt, root.pt (model, step, val_pct, history), root_curve.json. Resumable.
--split-from reuses an older study's split.json (same dataset roles) instead of drawing one; an init.pt already in
the output folder (e.g. copied from that study) is used as it is.
Validation accuracy on variable-way episodes is not on the scale of the earlier 5-way studies: compare roots only
within this protocol.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from episodes import Album, stream
from learner import new_encoder
from run import save_json, save_state
from specialist_study import log, protonet_score, split_classes, train_model
from unseen_study import TRAIN_SETS, fixed_split, make_split


@torch.no_grad()
def variable_accuracy(net, params, album, cfg, key, partition, rng_name, seed, episodes, device):
    """Mean accuracy (%) over variable-way, variable-shot episodes of one dataset's class pool."""
    rng = stream(seed, rng_name, key)
    scores = []
    for _ in range(episodes):
        support, query, _ = album.episode(key, partition, rng, device, variable=True)
        scores.append(protonet_score(net, params, support, query, cfg)[1])
    return float(np.mean(scores))


def compare(old_dir, split, classes):
    """Log how this study's split and class split differ from an older study's."""
    old_split = json.loads((old_dir / "split.json").read_text())
    old_classes = json.loads((old_dir / "class_split.json").read_text())
    same = True
    for role in ("train", "val", "test"):
        if sorted(old_split[role]) != sorted(split[role]):
            same = False
            log(f"Split differs ({role}): old {sorted(old_split[role])}, new {sorted(split[role])}")
    for key in sorted(set(old_classes) | set(classes)):
        for part in ("train", "val", "test"):
            a, b = set(old_classes.get(key, {}).get(part, [])), set(classes.get(key, {}).get(part, []))
            if a != b:
                same = False
                log(f"Class split differs: {key}/{part}: {len(a - b)} classes only in the old study, "
                    f"{len(b - a)} only in the new one")
    log("Split and class split identical to " + str(old_dir) if same else "Differences listed above")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="e.g. balanced_10shot.json (shot, eval_way, eval_shot)")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--neutral-embeddings", type=Path, default=None,
                        help="npz with 'means' (30 x 512) and 'datasets' from the neutral ProtoNet "
                             "(required unless --split-from)")
    parser.add_argument("--split-from", type=Path, default=None,
                        help="An older study folder: reuse its split.json (the same train / val / test datasets) "
                             "instead of drawing the split; e.g. a rerun on rebuilt data with other class counts")
    parser.add_argument("--seed", type=int, default=93, help="Init, class split and episodes")
    parser.add_argument("--split-seed", type=int, default=93, help="Dataset-level split")
    parser.add_argument("--train-set", default="random",
                        help="random (seeded split with rules), balanced, most_classes, or a comma-separated list")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--root-updates", type=int, default=15000)
    parser.add_argument("--root-validate-every", type=int, default=500)
    parser.add_argument("--root-patience", type=int, default=6)
    parser.add_argument("--val-episodes", type=int, default=20, help="Variable episodes per training dataset per check")
    parser.add_argument("--support-episodes", default="5,10,50", help="Values of N recorded for the later scripts")
    parser.add_argument("--compare-study", type=Path, default=None,
                        help="An older study folder: log differences in split.json and class_split.json")
    args = parser.parse_args()
    # specialist_study.train_model reads index 1 for the root
    args.updates = (args.root_updates, args.root_updates)
    args.every = (args.root_validate_every, args.root_validate_every)
    args.patience = (args.root_patience, args.root_patience)

    cfg = json.loads(args.config.read_text())
    missing = [k for k in ("shot", "query", "eval_way", "eval_shot", "outer_lr", "episodes_per_update") if k not in cfg]
    if missing:
        raise ValueError(f"--config lacks {missing}")
    keys = sorted(k for group in cfg["domains"].values() for k in group)
    if args.train_set == "random":
        set_name, fixed_train = "", None
    elif args.train_set in TRAIN_SETS:
        set_name, fixed_train = args.train_set, TRAIN_SETS[args.train_set]
    elif "," in args.train_set:
        set_name, fixed_train = "custom", [k.strip() for k in args.train_set.split(",")]
    else:
        raise ValueError(f"Unknown --train-set {args.train_set!r}")
    out = args.output / "unseen_study" / (f"protonet_seed{args.seed}_split{args.split_seed}"
                                          + (f"_{set_name}" if set_name else "") + f"_{cfg['shot']}shot_var")
    out.mkdir(parents=True, exist_ok=True)
    settings = {"seed": args.seed, "split_seed": args.split_seed, "shot": cfg["shot"], "way": 5,
                "query": cfg["query"], "eval_way": list(cfg["eval_way"]), "eval_shot": list(cfg["eval_shot"]),
                "protocol": "train 5-way fixed shot; val/test variable way and shot",
                "test_fraction": args.test_fraction, "val_fraction": args.val_fraction,
                "root_updates": args.root_updates, "root_validate_every": args.root_validate_every,
                "root_patience": args.root_patience, "val_episodes": args.val_episodes,
                "support_episodes": args.support_episodes, "outer_lr": cfg["outer_lr"],
                "episodes_per_update": cfg["episodes_per_update"]}
    if fixed_train is not None:
        settings["train_set"] = sorted(fixed_train)
    if args.split_from is not None:
        settings["split_from"] = str(args.split_from)
    elif args.neutral_embeddings is None:
        raise ValueError("Give --neutral-embeddings, or --split-from to reuse an older study's split")
    save_json(out / "settings.json", settings, match=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    log(f"Eligible classes need {album.max_shot} + {album.query} images; "
        f"val/test episodes: {album.way_range[0]}-{album.way_range[1]} ways, {album.shot_range[0]}-{album.shot_range[1]} shots")
    classes = split_classes(album, keys, args.seed, args.test_fraction, args.val_fraction)
    save_json(out / "class_split.json", classes, match=True)

    if args.split_from is not None:  # the same dataset roles as the older study
        split = json.loads((args.split_from / "split.json").read_text())
        roles = [k for role in ("train", "val", "test") for k in split[role]]
        if sorted(roles) != keys:
            raise ValueError(f"{args.split_from}/split.json does not cover exactly the config's datasets once")
    else:
        neutral = np.load(args.neutral_embeddings, allow_pickle=False)
        order = {str(k): i for i, k in enumerate(neutral["datasets"])}
        if set(order) != set(keys):
            raise ValueError("The neutral embeddings must cover exactly the config's datasets")
        means = neutral["means"][[order[k] for k in keys]]
        if fixed_train is None:
            split = make_split(keys, means, {k: len(classes[k]["train"]) for k in keys}, args.split_seed)
        else:
            split = fixed_split(keys, means, fixed_train, set_name, args.split_seed)
    save_json(out / "split.json", split, match=True)
    train_keys = split["train"]
    log(f"Split (seed {args.split_seed}): train {len(train_keys)}, val {split['val']}, test {split['test']}")
    if args.compare_study is not None:
        compare(args.compare_study, split, classes)

    torch.manual_seed(args.seed)
    net = new_encoder(device)
    if (out / "init.pt").is_file():
        init = torch.load(out / "init.pt", map_location=device, weights_only=True)["model"]
    else:
        init = {k: v.detach().clone() for k, v in net.state_dict().items()}
        save_state(out / "init.pt", {"model": init})

    def root_sampler(step):  # as unseen_study.py: datasets in seeded cycles, one stream per episode position
        for j in range(cfg["episodes_per_update"]):
            pos = (step - 1) * cfg["episodes_per_update"] + j
            cycle, index = divmod(pos, len(train_keys))
            key = str(stream(args.seed, "root order", cycle).permutation(train_keys)[index])
            yield album.episode(key, "train", stream(args.seed, "root train", pos), device)

    def root_validate(model):
        model.eval()
        params = dict(model.named_parameters())
        score = float(np.mean([variable_accuracy(model, params, album, cfg, k, "val", "val variable", args.seed,
                                                 args.val_episodes, device) for k in train_keys]))
        model.train()
        return score

    saved = train_model("root", net, init, cfg["outer_lr"], cfg, args, device, out / "root.pt", root_sampler,
                        root_validate)
    curve = [{"step": h["step"], "val_pct": h["val_pct"]} for h in saved["history"]]
    save_json(out / "root_curve.json", {"best_step": saved["step"], "best_val_pct": saved["val_pct"],
                                        "history": curve})
    log(f"Root: best step {saved['step']}, variable-episode val accuracy {saved['val_pct']:.2f}% "
        f"(mean over {len(train_keys)} training datasets' val classes)")
    log("Saved to", out)


if __name__ == "__main__":
    main()
