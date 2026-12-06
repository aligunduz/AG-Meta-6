"""Unseen-dataset study: better starting weights for a dataset the root has never seen.

Every dataset is its own domain. A seeded dataset-level split (--split-seed) puts each of the 30
Meta-Album datasets in exactly one role, checked against fixed rules on the neutral ProtoNet
embeddings (centered cosine distance to the nearest training dataset):

  train   16 datasets: the root and the source specialists are trained on them
  val      6 datasets: unseen; used only to choose the settings of the methods below
  test     8 datasets: unseen; 4 near a training dataset, 4 far from all of them

Within every dataset, classes are split as in specialist_study.py (train / val / test classes).
For an unseen dataset, its train classes give the few labelled support episodes (N of them) and
its test classes give the evaluation episodes, so evaluation is on classes no model has seen.

Methods compared on the same paired test episodes:
  root        the root trained on the 16 training datasets
  finetune    plain Adam fine-tuning of the root on the same N support episodes
  gradient    one step of size d along the root's Adam-normalized descent direction on the N episodes
  mix         one step of size d along  alpha * gradient + (1 - alpha) * shared,
              shared = mean weight change (specialist - root) of the source specialists
  own         the dataset's own specialist (all its train classes); reference only, never used

Second phase (starting points for fine-tuning): the same plain fine-tuning, but started from
  root        the root itself (root + finetune)
  gradient    root + d * gradient direction
  mix         root + d * (start_alpha * gradient + (1 - start_alpha) * shared)
  specgrad    root + d * unit(sum of the top --spec-top good source specialists' directions, weighted by their
              cosine with the new dataset's Adam-scaled descent direction); "good" = own-val gain over the root
              >= --spec-min-gain. The gradient only chooses among directions that worked for other datasets.
  specrandom  control: the same number of good specialists, chosen at random, equal weights
  bankgrad    the same idea with the point bank's mini-specialists (point_bank.py, folder point_bank_<--bank-tag> of
              this study), which were trained on classes the root never saw: only those whose gain on their own kept
              classes is >= --bank-min-gain. The new dataset's Adam-scaled descent direction is compared with each
              one's sketched change (the bank's own sketch); the top --bank-top are retrained from their saved class
              lists (same episodes and settings as the bank) and combined with their cosines as weights.
  bankrandom  control: as many good bank mini-specialists as bankgrad used, chosen at random, equal weights
  specopt     root + sum_j w_j * (specialist_j - root) over the good source specialists (raw changes: w_j = 1 alone is
              specialist j; signed w, no step d). w is fitted with Adam (only w trained) on the N support episodes' own
              ProtoNet loss + reg * |w|^2, F passes, starting at w = 0 (the root). Chosen on the val datasets, per N:
                1. fitting settings (--opt-lrs, --opt-passes F, --opt-regs), each followed by the root's selected
                   fine-tuning (same learning rate and passes);
                2. the usual fine-tuning grid (learning rate, passes P) from the fitted start;
                3. the root's learning rate for F and for F + P passes (pass-matched controls).
              Test arms: specopt alone, specopt+ft, specopt+ft with the root's settings, root+ft(F), root+ft(F+P).
              Fitted coefficients and the distance from the root go to spec_choices_start_ft*.json.
Start step d, learning rate and passes are chosen per N and per start on the val datasets, then
applied unchanged to the test datasets. This asks whether the built point is a better start than the root.
--start-root <model.pt> (with --phases starts, a --starts-tag and kinds root,gradient) runs this phase from other
weights, e.g. the continued root of learned_init.py: root, root+ft and the gains then refer to those weights, so
"gradient+ft minus root+ft" asks whether a dataset-specific step adds anything on top of extra source training.
--starts-tag <name> runs this phase with another grid (e.g. larger steps d, gentler fine-tuning) into files
named *_start_ft_<name>.*, leaving the earlier results (and selected_start_ft.json, which learned_init.py
reads for root+ft) untouched.

Third phase (embedding formula): the new dataset's starting point is computed from its embedding alone,
  theta_new = root + d * unit( sum_j w_j(e_new) * (specialist_j - root) ),
  e = mean root embedding of support sets (training datasets: their train classes; a new dataset: its
  N support episodes), centered on the training datasets' mean; j runs over the training specialists
  that learned something (own-val gain over step 0 >= --formula-min-val-gain);
  w_j(e) = softmax(cos(e, e_j) / tau), or the 3 nearest with equal weight (knn3), or uniform.
tau and d are chosen per N on the val datasets (one step), then d, learning rate and passes for
formula + fine-tuning with that tau. Test: formula alone and formula + fine-tuning vs root + fine-tuning.

Diagnostic phase (project; uses information unavailable at deployment, chooses nothing for the methods above):
does the span of the source specialists' changes contain the update a new dataset needs, when that update is known?
Each val dataset (--project-datasets test or val,test: the test datasets instead or as well) gets its own reference specialist from the root
(train classes, checkpoint on val classes). Its change own = specialist - root is projected (L2, all weight tensors)
onto three spans:
  good    the good source specialists' raw changes (own-val gain >= --spec-min-gain; the specopt set)
  all     every source specialist's change
  random  control: one random direction per good specialist, same norm in every weight tensor
Arms, all scored on the same episodes of the dataset's test classes:
  root, own, <span> proj (root + projection), <span> proj scaled (root + c * projection, c from --project-scales
  chosen on the val classes), good oracle (coefficients on the good span fitted with Adam for the ProtoNet loss on the
  dataset's train classes, learning rate and passes chosen on the val classes).
Report: gains over the root, recovery = arm gain / own gain (summarized where the own val gain >= --project-min-gain,
pooled as summed gains), and the share of own's squared norm each span captures. Per-dataset files go to project/.

Settings (alpha, d, fine-tuning learning rate and passes) are chosen per N on the val datasets
by mean gain over the root, then applied unchanged to the test datasets.

Fixed training sets (--train-set; default random = the seeded split above). The 16 training datasets are
fixed, chosen on the neutral embeddings and the train-class counts to be large and far from each other:
  balanced      601 train classes, all 10 domains, mean distance to the closest other training dataset 0.58
  most_classes  657 train classes (the 16 largest datasets), 8 domains, 0.38
  or a comma-separated list of datasets.
The other datasets are split into val and test by --split-seed, stratified by type (near / middle / far
from the training datasets), so test gets its share (8 of the rest) of each type. The size rules above
do not apply. Results go to .../protonet_seed<seed>_split<split_seed>_<train_set>_<shot>shot/.

The run is resumable. Results go to <output>/unseen_study/protonet_seed<seed>_split<split_seed>_<shot>shot/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call
from torch.nn import functional as F

from episodes import Album, stream
from learner import embedding, new_encoder
from point_bank import Sketch
from run import paired_difference, save_json, save_state
from specialist_study import (accuracy_on, log, protonet_logits, protonet_score, protonet_step, split_classes,
                              train_model)


def make_split(keys, means, train_classes, seed, n_test=8, n_val=6, near=0.34, far=0.45, large=40, small=15,
               max_tries=200000):
    """Seeded dataset-level split, redrawn until it meets the rules (centered cosine distances)."""
    E = means - means.mean(0)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    D = 1 - E @ E.T
    idx = {k: i for i, k in enumerate(keys)}
    rng = np.random.default_rng(seed)
    for attempt in range(1, max_tries + 1):
        perm = [str(k) for k in rng.permutation(keys)]
        test, val, train = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]
        dist = {k: min(D[idx[k], idx[t]] for t in train) for k in test + val}
        rules = (sum(dist[k] < near for k in test) == n_test // 2
                 and sum(dist[k] >= far for k in test) == n_test // 2
                 and sum(train_classes[k] >= large for k in test) >= 2
                 and sum(train_classes[k] <= small for k in test) >= 2
                 and sum(dist[k] < near for k in val) >= 2
                 and sum(dist[k] >= far for k in val) >= 2
                 and sum(train_classes[k] >= large for k in val) >= 1
                 and sum(train_classes[k] >= large for k in train) >= 3)
        if rules:
            nearest = {k: min(train, key=lambda t: D[idx[k], idx[t]]) for k in test + val}
            return {"seed": seed, "attempts": attempt, "rules": {"near": near, "far": far, "large": large,
                                                                   "small": small},
                    "train": sorted(train), "val": sorted(val), "test": sorted(test),
                    "distance_to_train": {k: round(float(dist[k]), 4) for k in sorted(test + val)},
                    "nearest_train": {k: nearest[k] for k in sorted(test + val)},
                    "type": {k: "near" if dist[k] < near else "far" if dist[k] >= far else "middle"
                             for k in sorted(test + val)}}
    raise RuntimeError("No split meets the rules; relax them")


TRAIN_SETS = {
    "balanced": ["APL", "BCT", "BRD", "CRS", "DOG", "FLW", "INS", "INS_2", "MD_6", "MED_LF", "PLK", "PLT_NET",
                 "PLT_VIL", "RESISC", "SPT", "TEX_ALOT"],
    "most_classes": ["AWA", "BRD", "CRS", "DOG", "FLW", "INS", "INS_2", "MD_5_BIS", "MD_6", "MD_MIX", "PLK",
                     "RSICB", "SPT", "TEX", "TEX_ALOT", "TEX_DTD"],
}


def fixed_split(keys, means, train, name, seed, n_test=8, near=0.34, far=0.45):
    """Fixed training datasets; the rest is split into val and test by seed, stratified by type."""
    unknown = sorted(set(train) - set(keys))
    if unknown or len(set(train)) != len(train):
        raise ValueError(f"Bad training list (unknown or repeated datasets): {unknown or train}")
    E = means - means.mean(0)
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    D = 1 - E @ E.T
    idx = {k: i for i, k in enumerate(keys)}
    rest = [k for k in keys if k not in train]
    if len(rest) <= n_test:
        raise ValueError("Too few datasets left for val and test")
    dist = {k: min(D[idx[k], idx[t]] for t in train) for k in rest}
    kind = {k: "near" if dist[k] < near else "far" if dist[k] >= far else "middle" for k in rest}
    groups = {t: sorted(k for k in rest if kind[k] == t) for t in ("near", "middle", "far")}
    share = {t: n_test * len(g) / len(rest) for t, g in groups.items()}
    count = {t: int(np.floor(s)) for t, s in share.items()}
    for t in sorted(groups, key=lambda t: share[t] - count[t], reverse=True)[:n_test - sum(count.values())]:
        count[t] += 1  # largest remainder, so the counts add up to n_test
    if count["near"] == 0 or count["far"] == 0:
        raise ValueError(f"Test would have no near or no far dataset: {count}")
    rng = np.random.default_rng(seed)
    test = [str(k) for t in ("near", "middle", "far") for k in rng.permutation(groups[t])[:count[t]]]
    val = [k for k in rest if k not in test]
    nearest = {k: min(train, key=lambda t: D[idx[k], idx[t]]) for k in rest}
    return {"seed": seed, "attempts": 1, "rules": {"near": near, "far": far, "train_set": name,
                                                   "stratified_test_counts": count},
            "train": sorted(train), "val": sorted(val), "test": sorted(test),
            "distance_to_train": {k: round(float(dist[k]), 4) for k in sorted(rest)},
            "nearest_train": {k: nearest[k] for k in sorted(rest)},
            "type": {k: kind[k] for k in sorted(rest)}}


def floats(arg, kind=float):
    return [kind(x) for x in arg.split(",")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--neutral-embeddings", required=True, type=Path,
                        help="npz with 'means' (30 x 512) and 'datasets' from the neutral ProtoNet")
    parser.add_argument("--shot", type=int, choices=[1, 5], default=5)
    parser.add_argument("--seed", type=int, default=93, help="Init, class split and episodes")
    parser.add_argument("--split-seed", type=int, default=93, help="Dataset-level split")
    parser.add_argument("--train-set", default="random",
                        help="random (seeded split with rules), balanced, most_classes, or a comma-separated list")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--root-updates", type=int, default=15000)
    parser.add_argument("--root-validate-every", type=int, default=500)
    parser.add_argument("--root-patience", type=int, default=6)
    parser.add_argument("--val-episodes", type=int, default=20, help="Per training dataset per root check")
    parser.add_argument("--specialist-updates", type=int, default=3000)
    parser.add_argument("--specialist-validate-every", type=int, default=50)
    parser.add_argument("--specialist-patience", type=int, default=8)
    parser.add_argument("--specialist-lr", type=float, default=1e-4)
    parser.add_argument("--specialist-val-episodes", type=int, default=100)
    parser.add_argument("--support-episodes", default="5,10,50", help="Values of N")
    parser.add_argument("--alphas", default="0.4,0.6,0.8", help="Mix weights of the gradient (1.0 = gradient)")
    parser.add_argument("--steps", default="1,2,3,5,8", help="Step sizes d (L2 distance from the root)")
    parser.add_argument("--ft-lrs", default="1e-4,3e-5", help="Fine-tuning learning rates")
    parser.add_argument("--ft-passes", default="1,5", help="Fine-tuning passes over the N episodes")
    parser.add_argument("--tune-episodes", type=int, default=100, help="Per val dataset per setting")
    parser.add_argument("--test-episodes", type=int, default=200, help="Per test dataset")
    parser.add_argument("--phases", default="onestep,starts,formula",
                        help="Which parts run after training: onestep, starts (start + fine-tune), formula, "
                             "project (diagnostic)")
    parser.add_argument("--start-kinds", default="root,gradient,mix", help="Starting points in the starts phase")
    parser.add_argument("--specialists", choices=["all", "test"], default="all",
                        help="test = only the reference specialists of the test datasets (no source specialists)")
    parser.add_argument("--start-steps", default="2,5,8", help="Step sizes of the built starting points")
    parser.add_argument("--start-alpha", type=float, default=0.6, help="Gradient weight of the mix start")
    parser.add_argument("--spec-min-gain", type=float, default=2.0,
                        help="specgrad/specrandom: use only source specialists whose own-val gain over the root is >= this (pp)")
    parser.add_argument("--spec-top", type=int, default=3,
                        help="specgrad: the top-k good specialists by cosine with the new dataset's descent direction")
    parser.add_argument("--bank-tag", default="v2", help="bankgrad/bankrandom: the bank folder point_bank_<tag>")
    parser.add_argument("--bank-min-gain", type=float, default=3.0,
                        help="bankgrad/bankrandom: a bank mini-specialist is good if its gain on its kept classes is >= this")
    parser.add_argument("--bank-top", type=int, default=3,
                        help="bankgrad: number of good bank mini-specialists combined (highest cosines)")
    parser.add_argument("--opt-lrs", default="1e-2,3e-2,1e-1", help="specopt: Adam learning rates of the coefficients")
    parser.add_argument("--opt-passes", default="2,5,10", help="specopt: fitting passes F over the N support episodes")
    parser.add_argument("--opt-regs", default="0,0.1", help="specopt: L2 penalty on the coefficients")
    parser.add_argument("--start-ft-lrs", default="1e-4,3e-5", help="Fine-tuning learning rates (all starts)")
    parser.add_argument("--start-ft-passes", default="5,10", help="Fine-tuning passes (all starts)")
    parser.add_argument("--starts-tag", default="",
                        help="Name for a new starts-phase setting (other grid); its files get _<tag>, earlier ones stay")
    parser.add_argument("--start-root", type=Path, default=None,
                        help="starts phase only: use these weights in place of the root (e.g. the continued root, "
                             "learned_init_continued_r8*/model.pt). Needs --starts-tag; start kinds root and gradient only")
    parser.add_argument("--formula-weights", default="0.02,0.05,0.1,0.3,knn3,uniform",
                        help="Softmax temperatures tau, plus knn3 and uniform")
    parser.add_argument("--formula-steps", default="2,5,8,12", help="Step sizes of the formula start")
    parser.add_argument("--formula-min-val-gain", type=float, default=2.0,
                        help="A training specialist joins the formula if its own-val gain over step 0 is at least this")
    parser.add_argument("--formula-embed-episodes", type=int, default=50, help="Support sets per training dataset")
    parser.add_argument("--project-datasets", choices=["val", "test", "val,test"], default="val",
                        help="project: datasets whose own specialist is projected (test: only as a look; no val "
                             "specialists are trained)")
    parser.add_argument("--project-min-gain", type=float, default=2.0,
                        help="project: recovery is summarized only where the own specialist's val gain is >= this (pp)")
    parser.add_argument("--project-scales", default="0.5,1,1.5,2,3",
                        help="project: step multipliers c of a projection, chosen on the dataset's val classes")
    parser.add_argument("--project-select-episodes", type=int, default=100,
                        help="project: val-class episodes for choosing c and the oracle's fitting settings")
    parser.add_argument("--project-fit-episodes", type=int, default=100,
                        help="project: train-class episodes per pass for the accuracy oracle")
    parser.add_argument("--project-fit-passes", default="1,2,5,10", help="project: oracle passes (candidates)")
    parser.add_argument("--project-fit-lrs", default="1e-2,3e-2", help="project: oracle Adam learning rates")
    args = parser.parse_args()
    args.updates = (args.specialist_updates, args.root_updates)  # index 1 = root (train_model)
    args.every = (args.specialist_validate_every, args.root_validate_every)
    args.patience = (args.specialist_patience, args.root_patience)
    Ns, alphas, steps = floats(args.support_episodes, int), floats(args.alphas), floats(args.steps)
    phases = args.phases.split(",")
    kinds = args.start_kinds.split(",")
    all_kinds = ["root", "gradient", "mix", "specgrad", "specrandom", "bankgrad", "bankrandom", "specopt"]
    if "root" not in kinds or not set(kinds) <= set(all_kinds):
        raise ValueError(f"--start-kinds must include root and use only {', '.join(all_kinds)}")
    if "formula" in phases and "starts" not in phases:
        raise ValueError("The formula phase needs the starts phase (the root's fine-tuning settings)")
    needs_source = "onestep" in phases or "formula" in phases or "project" in phases or (
        "starts" in phases and bool({"mix", "specgrad", "specrandom", "specopt"} & set(kinds)))
    if args.start_root is not None and (not args.starts_tag or not set(kinds) <= {"root", "gradient"}
                                        or phases != ["starts"]):
        raise ValueError("--start-root needs --phases starts, --starts-tag and --start-kinds root or root,gradient")
    if needs_source and args.specialists == "test":
        raise ValueError("These phases need the source specialists; use --specialists all")
    ft_lrs, ft_passes = floats(args.ft_lrs), floats(args.ft_passes, int)

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = args.shot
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
                                          + (f"_{set_name}" if set_name else "") + f"_{args.shot}shot")
    (out / "specialists").mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items()
                if k not in ("config", "data", "output", "neutral_embeddings", "updates", "every", "patience",
                             "start_steps", "start_alpha", "start_ft_lrs", "start_ft_passes", "formula_weights",
                             "formula_steps", "formula_min_val_gain", "formula_embed_episodes", "phases",
                             "start_kinds", "specialists", "train_set", "starts_tag", "spec_min_gain", "spec_top",
                             "bank_tag", "bank_min_gain", "bank_top", "opt_lrs", "opt_passes", "opt_regs", "start_root")
                and not k.startswith("project_")}
    if fixed_train is not None:
        settings["train_set"] = sorted(fixed_train)
    settings.update({k: cfg[k] for k in ("query", "outer_lr", "episodes_per_update")})
    save_json(out / "settings.json", settings, match=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    classes = split_classes(album, keys, args.seed, args.test_fraction, args.val_fraction)
    save_json(out / "class_split.json", classes, match=True)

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
    train_keys, val_keys, test_keys = split["train"], split["val"], split["test"]
    log(f"Split (seed {args.split_seed}): train {len(train_keys)}, val {val_keys}, test {test_keys}")

    torch.manual_seed(args.seed)
    net = new_encoder(device)
    if (out / "init.pt").is_file():
        init = torch.load(out / "init.pt", map_location=device, weights_only=True)["model"]
    else:
        init = {k: v.detach().clone() for k, v in net.state_dict().items()}
        save_state(out / "init.pt", {"model": init})

    # ---------------- root on the training datasets only ----------------
    def root_sampler(step):
        for j in range(cfg["episodes_per_update"]):
            pos = (step - 1) * cfg["episodes_per_update"] + j
            cycle, index = divmod(pos, len(train_keys))
            key = str(stream(args.seed, "root order", cycle).permutation(train_keys)[index])
            yield album.episode(key, "train", stream(args.seed, "root train", pos), device)

    def root_validate(model):
        model.eval()
        params = dict(model.named_parameters())
        score = float(np.mean([accuracy_on(model, params, album, cfg, k, "val", "val", args.seed,
                                           args.val_episodes, device) for k in train_keys]))
        model.train()
        return score

    root = train_model("root", net, init, cfg["outer_lr"], cfg, args, device, out / "root.pt", root_sampler,
                       root_validate)["model"]

    # ---------------- specialists: source (used) and test (reference only) ----------------
    bank, val_gain = {}, {}
    to_train = (train_keys if args.specialists == "all" else []) + test_keys
    if "project" in phases and "val" in args.project_datasets.split(","):
        to_train += val_keys  # reference specialists of the val datasets (project phase only; never used by methods)
    for i, key in enumerate(to_train):
        def sampler(step, key=key):
            for j in range(cfg["episodes_per_update"]):
                pos = (step - 1) * cfg["episodes_per_update"] + j
                yield album.episode(key, "train", stream(args.seed, "specialist train", key, pos), device)

        def validate(model, key=key):
            model.eval()
            score = accuracy_on(model, dict(model.named_parameters()), album, cfg, key, "val", "val",
                                args.seed, args.specialist_val_episodes, device)
            model.train()
            return score

        role = "source" if key in train_keys else "test reference" if key in test_keys else "val reference"
        log(f"Specialist {i + 1}/{len(to_train)}: {key} ({role})")
        saved = train_model(key, net, root, args.specialist_lr, cfg, args, device,
                            out / "specialists" / f"{key}.pt", sampler, validate)
        bank[key] = saved["model"]
        val_gain[key] = float(saved["val_pct"] - saved["history"][0]["val_pct"])

    # ---------------- directions ----------------
    names = [n for n, _ in net.named_parameters()]

    def length(d):
        return torch.sqrt(sum(d[n].double().square().sum() for n in names)).item()

    def unit(d):
        size = length(d)
        return {n: d[n] / size for n in names}

    def step_from_root(u, d):
        return {k: (root[k] + d * u[k]) if k in u else root[k] for k in root}

    shared = None
    if needs_source:
        moved = [k for k in train_keys if length({n: bank[k][n] - root[n] for n in names}) > 0]
        shared = unit({n: sum(bank[k][n] - root[n] for k in moved) / len(moved) for n in names})
        log(f"Shared direction from {len(moved)} source specialists: {moved}")

    cfg_one = {**cfg, "episodes_per_update": 1}
    targets = torch.arange(5, device=device).repeat_interleave(cfg["query"])

    def support(key, n):
        rng = stream(args.seed, "support", key)  # nested: the first n of the N_max episodes
        return [album.episode(key, "train", rng, device) for _ in range(n)]

    def gradient(episodes):
        net.load_state_dict(root)
        net.eval()
        s1 = {n: torch.zeros_like(root[n]) for n in names}
        s2 = {n: torch.zeros_like(root[n]) for n in names}
        params = dict(net.named_parameters())
        for s, q, _ in episodes:
            net.zero_grad(set_to_none=True)
            F.cross_entropy(protonet_logits(net(torch.cat([s, q])), cfg), targets).backward()
            for n in names:
                s1[n] += params[n].grad
                s2[n] += params[n].grad.square()
        m = len(episodes)
        return unit({n: -(s1[n] / m) / ((s2[n] / m).sqrt() + 1e-8) for n in names})

    def finetune(episodes, lr, passes, start=None):
        net.load_state_dict(root if start is None else start)
        net.train()
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        for _ in range(passes):
            for episode in episodes:
                protonet_step(net, optimizer, [episode], cfg_one)
        net.eval()
        return {k: v.detach().clone() for k, v in net.state_dict().items()}

    @torch.no_grad()
    def evaluate(arms, key, rng_name, episodes):
        rng = stream(args.seed, rng_name, key)
        acc = {a: [] for a in arms}
        for _ in range(episodes):
            s, q, _ = album.episode(key, "test", rng, device)
            for a, p in arms.items():
                acc[a].append(protonet_score(net, p, s, q, cfg)[1])
        return {a: np.array(v) for a, v in acc.items()}

    if "onestep" in phases:
        # ---------------- tuning on the val datasets ----------------
        grid_csv = out / "val_grid.csv"
        if grid_csv.is_file():
            grid = pd.read_csv(grid_csv)
            log("Validation grid: loaded")
        else:
            rows = []
            for key in val_keys:
                episodes = support(key, max(Ns))
                arms, meta = {"root": root}, {}
                for n in Ns:
                    g = gradient(episodes[:n])
                    for a in alphas + [1.0]:
                        u = g if a == 1.0 else unit({k: a * g[k] + (1 - a) * shared[k] for k in names})
                        for d in steps:
                            name = f"{'gradient' if a == 1.0 else 'mix'} N={n} a={a} d={d}"
                            arms[name] = step_from_root(u, d)
                            meta[name] = {"method": "gradient" if a == 1.0 else "mix", "N": n, "alpha": a, "step": d}
                    for lr in ft_lrs:
                        for p in ft_passes:
                            name = f"finetune N={n} lr={lr} passes={p}"
                            arms[name] = finetune(episodes[:n], lr, p)
                            meta[name] = {"method": "finetune", "N": n, "lr": lr, "passes": p}
                acc = evaluate(arms, key, "tune", args.tune_episodes)
                for name, m in meta.items():
                    rows.append({"dataset": key, **m, "gain_pp": float((acc[name] - acc["root"]).mean())})
                del arms
                log(f"Validation grid: {key} done")
            grid = pd.DataFrame(rows)
            grid.to_csv(grid_csv, index=False)

        selected = {}
        for n in Ns:
            for method, by in (("mix", ["alpha", "step"]), ("gradient", ["step"]), ("finetune", ["lr", "passes"])):
                part = grid[(grid.method == method) & (grid.N == n)]
                best = part.groupby(by)["gain_pp"].mean().idxmax()
                best = dict(zip(by, best if isinstance(best, tuple) else (best,)))
                selected[f"{method} N={n}"] = {"method": method, "N": n, **{k: float(v) for k, v in best.items()},
                                               "val_gain_pp": float(part.groupby(by)["gain_pp"].mean().max())}
        save_json(out / "selected.json", selected)
        log("Selected on validation:", json.dumps(selected))

        # ---------------- test ----------------
        test_csv = out / "test_episodes.csv"
        if test_csv.is_file():
            test = pd.read_csv(test_csv)
            log("Test: loaded")
        else:
            rows = []
            for key in test_keys:
                episodes = support(key, max(Ns))
                arms = {"root": root, "own": bank[key]}
                for n in Ns:
                    g = gradient(episodes[:n])
                    for name, s in selected.items():
                        if s["N"] != n:
                            continue
                        if s["method"] == "finetune":
                            arms[name] = finetune(episodes[:n], s["lr"], int(s["passes"]))
                        elif s["method"] == "gradient":
                            arms[name] = step_from_root(g, s["step"])
                        else:
                            u = unit({k: s["alpha"] * g[k] + (1 - s["alpha"]) * shared[k] for k in names})
                            arms[name] = step_from_root(u, s["step"])
                acc = evaluate(arms, key, "test", args.test_episodes)
                rows += [{"dataset": key, "episode": e, **{f"{a}_acc": acc[a][e] for a in arms}}
                         for e in range(args.test_episodes)]
                del arms
                log(f"Test: {key} done")
            test = pd.DataFrame(rows)
            test.to_csv(test_csv, index=False)

        # ---------------- report ----------------
        arm_names = [c[:-4] for c in test.columns if c.endswith("_acc") and c != "root_acc"]
        report = []
        for key in test_keys:
            g = test[test.dataset == key]
            row = {"dataset": key, "type": split["type"][key], "distance_to_train": split["distance_to_train"][key],
                   "nearest_train": split["nearest_train"][key], "train_classes": len(classes[key]["train"]),
                   "root_pct": g["root_acc"].mean()}
            for a in arm_names:
                diff = paired_difference(g[f"{a}_acc"].values, g["root_acc"].values, stream(args.seed, "bootstrap", key, a))
                row[f"{a} gain"], row[f"{a} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            report.append(row)
        report = pd.DataFrame(report)
        report.round(3).to_csv(out / "report_test.csv", index=False)
        gains = [f"{a} gain" for a in arm_names]
        summary = {
            "split_seed": args.split_seed, "test": test_keys, "selected": selected,
            "mean_gain_pp": report[gains].mean().round(3).to_dict(),
            "near_mean_gain_pp": report[report["type"] == "near"][gains].mean().round(3).to_dict(),
            "far_mean_gain_pp": report[report["type"] == "far"][gains].mean().round(3).to_dict(),
            "mix_minus_finetune_pp": {f"N={n}": round(float((report[f"mix N={n} gain"] - report[f"finetune N={n} gain"]).mean()), 3)
                                      for n in Ns},
            "mix_beats_finetune_datasets": {f"N={n}": int((report[f"mix N={n} gain"] > report[f"finetune N={n} gain"]).sum())
                                            for n in Ns},
        }
        save_json(out / "summary.json", summary)
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print("\nTest datasets, gain over root (pp):")
            print(report[["dataset", "type", "distance_to_train", "train_classes", "root_pct", *gains]]
                  .sort_values("distance_to_train").round(2).to_string(index=False))
        print("\nSummary:", json.dumps(summary, indent=2))
        log("Saved to", out)

    if "starts" in phases:
        # ---------------- second phase: built points as starting points for fine-tuning ----------------
        if args.start_root is not None:
            # Replace the root for this phase only: every start, root+ft and the gains are then relative to it.
            saved = torch.load(args.start_root, map_location=device, weights_only=True)
            state = saved.get("model", saved)
            if all(k.startswith("w.") for k in state):  # learned_init.py ContinuedRoot: w.<i> in the root's key order
                keys_in_order = list(root)
                if len(state) != len(keys_in_order):
                    raise ValueError(f"{args.start_root}: {len(state)} tensors, the root has {len(keys_in_order)}")
                state = {keys_in_order[int(k[2:])]: v for k, v in state.items()}
            if set(state) != set(root) or any(state[k].shape != root[k].shape for k in root):
                raise ValueError(f"{args.start_root} does not match the root's weights")
            dist = length({n: state[n] - root[n] for n in names})
            root = {k: v.detach().clone() for k, v in state.items()}
            log(f"Starts phase uses {args.start_root} as the root (distance from the original root {dist:.3f})")
        start_steps = floats(args.start_steps)
        start_lrs, start_passes = floats(args.start_ft_lrs), floats(args.start_ft_passes, int)
        opt_lrs, opt_passes, opt_regs = floats(args.opt_lrs), floats(args.opt_passes, int), floats(args.opt_regs)

        spec_kinds = [k for k in kinds if k in ("specgrad", "specrandom", "specopt")]
        if spec_kinds:
            # good source specialists only: those that beat the root on their own val classes
            good = [k for k in train_keys if val_gain[k] >= args.spec_min_gain]
            if not good:
                raise RuntimeError(f"No source specialist has an own-val gain >= {args.spec_min_gain}; "
                                   f"gains: { {k: round(v, 2) for k, v in val_gain.items() if k in train_keys} }")
            spec_dir = {k: unit({n: bank[k][n] - root[n] for n in names}) for k in good}
            log("Good source specialists (own-val gain over the root, pp):", {k: round(val_gain[k], 2) for k in good})
        spec_choices = {}

        if "specopt" in kinds:
            # raw specialist changes (not unit length), stacked per weight tensor: w[j] = 1 alone reconstructs specialist j
            opt_D = {n: torch.stack([bank[k][n] - root[n] for k in good]) for n in names}

        def mixed_state(w):
            return {k: (root[k] + torch.tensordot(w, opt_D[k], dims=1)).detach() if k in opt_D else root[k] for k in root}

        def fit_specialist_weights(episodes, lr, passes, reg):
            """specopt: one signed coefficient per good source specialist, fitted on the support episodes (only w trained).
            passes: an int, or a list of pass counts saved along one Adam run (the same as separate runs: no schedule)."""
            saves = sorted(passes) if isinstance(passes, list) else [passes]
            net.load_state_dict(root)
            net.train()
            w = torch.zeros(len(good), device=device, requires_grad=True)
            optimizer = torch.optim.Adam([w], lr=lr)
            saved = {}
            for done in range(1, saves[-1] + 1):  # one step per episode, as in finetune()
                for s, q, _meta in episodes:
                    mixed = {n: root[n] + torch.tensordot(w, opt_D[n], dims=1) for n in names}
                    logits = protonet_logits(functional_call(net, mixed, (torch.cat([s, q]),)), cfg)
                    loss = F.cross_entropy(logits, targets) + reg * w.square().sum()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                if done in saves:
                    saved[done] = w.detach().clone()
            return saved if isinstance(passes, list) else saved[passes]

        bank_kinds = [k for k in kinds if k in ("bankgrad", "bankrandom")]
        if bank_kinds:
            # good mini-specialists of the point bank (trained on training datasets' classes the root never saw)
            pb_dir = out / ("point_bank" + (f"_{args.bank_tag}" if args.bank_tag else ""))
            pb_set = json.loads((pb_dir / "settings.json").read_text())
            pb_ft = json.loads((pb_dir / "settings_bank.json").read_text())
            shards = sorted(p for p in pb_dir.glob("points_*.npz")
                            if not p.name.endswith(".tmp.npz") and p.with_suffix(".json").is_file())
            if not shards:
                raise FileNotFoundError(f"No finished point-bank shards in {pb_dir}")
            pb_gain, pb_sk, pb_meta = [], [], []
            for p in shards:
                z = np.load(p)
                pb_gain.append(z["gain_pp"])
                pb_sk.append(z["delta_sketch"])
                pb_meta += json.loads(p.with_suffix(".json").read_text())
            pb_gain = np.concatenate(pb_gain)
            pb_total = len(pb_gain)
            keep = np.flatnonzero(pb_gain >= args.bank_min_gain)
            if len(keep) == 0:
                raise RuntimeError(f"No bank mini-specialist has a gain >= {args.bank_min_gain} pp")
            pb_B = np.concatenate(pb_sk)[keep].reshape(len(keep), -1).astype(np.float64)
            pb_B /= np.maximum(np.linalg.norm(pb_B, axis=1, keepdims=True), 1e-12)
            pb_meta, pb_gain = [pb_meta[i] for i in keep], pb_gain[keep]
            pb_sketch = Sketch({n: tuple(root[n].shape) for n in names}, pb_set["sketch_dim"], pb_set["seed"], device)
            log(f"Point bank ({pb_dir.name}): {len(keep)} of {pb_total} mini-specialists with gain "
                f">= {args.bank_min_gain:g} pp")

        def retrain(j):
            """Good bank point j's mini-specialist, retrained as point_bank.py did (same episodes); unit change."""
            m = pb_meta[j]
            cls = [tuple(c.split("/", 1)) for c in m["ft_classes"]]
            rng = stream(pb_set["seed"], "point ft", m["point"])
            net.load_state_dict(root)
            net.train()
            optimizer = torch.optim.Adam(net.parameters(), lr=pb_ft["ft_lr"])
            for _ in range(pb_ft["ft_steps"]):
                picked = rng.choice(len(cls), 5, replace=False)
                draws = [album.images[cls[c][0]][rng.choice(album.indices[cls[c][0]][cls[c][1]],
                                                            args.shot + cfg["query"], replace=False)] for c in picked]
                s, q = (torch.from_numpy(np.concatenate(part)).permute(0, 3, 1, 2).to(device, torch.float32).div_(255)
                        for part in ([d[:args.shot] for d in draws], [d[args.shot:] for d in draws]))
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(protonet_logits(net(torch.cat([s, q])), cfg), targets).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 10)
                optimizer.step()
            net.eval()
            return unit({n: p.detach() - root[n] for n, p in net.named_parameters()})

        def bank_info(j, cos):
            sources = {}
            for c in pb_meta[j]["ft_classes"]:
                sources[c.split("/", 1)[0]] = sources.get(c.split("/", 1)[0], 0) + 1
            return {"point": pb_meta[j]["point"], "cos": round(float(cos[j]), 4), "gain_pp": round(float(pb_gain[j]), 2),
                    "classes_from": sources}

        def dot(a, b):
            return sum((a[n] * b[n]).sum() for n in names).item()

        def starts(episodes, key=None):
            built = {("root", 0.0): root}
            if kinds == ["root"]:
                return built
            g = gradient(episodes)
            m = unit({k: args.start_alpha * g[k] + (1 - args.start_alpha) * shared[k] for k in names}) if "mix" in kinds else None
            combos = {}
            if "specgrad" in kinds:
                # cosine between the new dataset's (Adam-scaled) descent direction and each good specialist's direction
                cos = {k: dot(g, spec_dir[k]) for k in good}
                top = sorted(good, key=lambda k: -cos[k])[:args.spec_top]
                w = {k: max(cos[k], 0.0) for k in top}
                if sum(w.values()) == 0:
                    w = {top[0]: 1.0}
                combos["specgrad"] = unit({n: sum(w[k] * spec_dir[k][n] for k in w) for n in names})
                spec_choices[f"{key} N={len(episodes)}"] = {"cosines": {k: round(cos[k], 4) for k in good},
                                                            "used": {k: round(w[k], 4) for k in w}}
            if "specrandom" in kinds:  # control: the same number of good specialists, chosen at random
                pick = stream(args.seed, "specrandom", key, len(episodes)).choice(
                    len(good), min(args.spec_top, len(good)), replace=False)
                chosen_random = [good[i] for i in sorted(pick.tolist())]
                combos["specrandom"] = unit({n: sum(spec_dir[k][n] for k in chosen_random) for n in names})
                spec_choices.setdefault(f"{key} N={len(episodes)}", {})["random"] = chosen_random
            if bank_kinds:
                gs = pb_sketch(g).reshape(-1).astype(np.float64)
                bcos = pb_B @ (gs / np.linalg.norm(gs))  # cosine with each good bank mini-specialist's change
                record = spec_choices.setdefault(f"{key} N={len(episodes)}", {})
                record["bank_cos_p50_p90_max"] = [round(float(x), 4) for x in np.percentile(bcos, [50, 90, 100])]
                used = []
                if "bankgrad" in kinds:
                    top = np.argsort(-bcos)[:args.bank_top].tolist()
                    w = {j: max(float(bcos[j]), 0.0) for j in top}
                    if sum(w.values()) == 0:
                        w = {top[0]: 1.0}
                    used = list(w)
                    dirs = {j: retrain(j) for j in used}
                    combos["bankgrad"] = unit({n: sum(w[j] * dirs[j][n] for j in used) for n in names})
                    record["bank_used"] = [{**bank_info(j, bcos), "weight": round(w[j], 4)} for j in used]
                    del dirs
                if "bankrandom" in kinds:  # control: as many good bank mini-specialists, chosen at random
                    pick = stream(args.seed, "bankrandom", key, len(episodes)).choice(
                        len(pb_meta), len(used) if used else args.bank_top, replace=False).tolist()
                    dirs = [retrain(j) for j in pick]
                    combos["bankrandom"] = unit({n: sum(d[n] for d in dirs) for n in names})
                    record["bank_random"] = [bank_info(j, bcos) for j in pick]
                    del dirs
                log(f"{key} N={len(episodes)}: bank cosines median {record['bank_cos_p50_p90_max'][0]:+.3f}, "
                    f"max {record['bank_cos_p50_p90_max'][2]:+.3f}")
            for d in start_steps:
                if "gradient" in kinds:
                    built[("gradient", d)] = step_from_root(g, d)
                if "mix" in kinds:
                    built[("mix", d)] = step_from_root(m, d)
                for kind, u in combos.items():
                    built[(kind, d)] = step_from_root(u, d)
            return built

        # Saved results are reused only if this phase's settings are unchanged.
        st = f"_{args.starts_tag}" if args.starts_tag else ""
        save_json(out / f"settings_phase2{st}.json", {"Ns": Ns, "start_steps": start_steps, "start_alpha": args.start_alpha,
                                                 "start_ft_lrs": start_lrs, "start_ft_passes": start_passes,
                                                 "tune_episodes": args.tune_episodes, "test_episodes": args.test_episodes,
                                                 **({"start_kinds": kinds} if kinds != ["root", "gradient", "mix"] else {}),
                                                 **({"spec_min_gain": args.spec_min_gain, "spec_top": args.spec_top}
                                                    if spec_kinds else {}),
                                                 **({"bank_tag": args.bank_tag, "bank_min_gain": args.bank_min_gain,
                                                     "bank_top": args.bank_top} if bank_kinds else {}),
                                                 **({"opt_lrs": opt_lrs, "opt_passes": opt_passes, "opt_regs": opt_regs}
                                                    if "specopt" in kinds else {}),
                                                 **({"start_root": str(args.start_root)} if args.start_root else {})},
                  match=True)
        sgrid_csv = out / f"val_grid_start_ft{st}.csv"
        if sgrid_csv.is_file():
            sgrid = pd.read_csv(sgrid_csv)
            log("Start + fine-tune grid: loaded")
        else:
            rows = []
            for key in val_keys:
                episodes = support(key, max(Ns))
                for n in Ns:
                    arms, meta = {"root": root}, {}
                    for (start, d), state in starts(episodes[:n], key).items():
                        for lr in start_lrs:
                            for p in start_passes:
                                name = f"{start} d={d} + ft lr={lr} passes={p}"
                                arms[name] = finetune(episodes[:n], lr, p, state)
                                meta[name] = {"start": start, "N": n, "step": d, "lr": lr, "passes": p}
                    acc = evaluate(arms, key, "tune", args.tune_episodes)
                    rows += [{"dataset": key, **m, "gain_pp": float((acc[a] - acc["root"]).mean())} for a, m in meta.items()]
                    del arms
                log(f"Start + fine-tune grid: {key} done")
            sgrid = pd.DataFrame(rows)
            sgrid.to_csv(sgrid_csv, index=False)

        chosen = {}
        for n in Ns:
            for start in [k for k in kinds if k != "specopt"]:
                part = sgrid[(sgrid.start == start) & (sgrid.N == n)].groupby(["step", "lr", "passes"])["gain_pp"].mean()
                d, lr, p = part.idxmax()
                chosen[f"{start}+ft N={n}"] = {"start": start, "N": n, "step": float(d), "lr": float(lr),
                                                "passes": int(p), "val_gain_pp": float(part.max())}

        if "specopt" in kinds:
            def val_grid(path, label, make_arms):
                """Runs make_arms(key, n, episodes) -> (arms, meta) on every val dataset and N; gains over the root."""
                if path.is_file():
                    log(f"{label}: loaded")
                    return pd.read_csv(path)
                rows = []
                for key in val_keys:
                    episodes = support(key, max(Ns))
                    for n in Ns:
                        arms, meta = make_arms(key, n, episodes[:n])
                        acc = evaluate({"root": root, **arms}, key, "tune", args.tune_episodes)
                        rows += [{"dataset": key, "N": n, **m, "gain_pp": float((acc[a] - acc["root"]).mean()),
                                  **({"alone_gain_pp": float((acc[f"{a} alone"] - acc["root"]).mean())}
                                     if f"{a} alone" in acc else {})} for a, m in meta.items()]
                        del arms
                    log(f"{label}: {key} done")
                grid = pd.DataFrame(rows)
                grid.to_csv(path, index=False)
                return grid

            # 1. fitting settings, each followed by the root's selected fine-tuning (same learning rate and passes)
            def fit_arms(key, n, episodes):
                base, arms, meta = chosen[f"root+ft N={n}"], {}, {}
                for olr in opt_lrs:
                    for reg in opt_regs:
                        ws = fit_specialist_weights(episodes, olr, opt_passes, reg)  # one run, saved at every F
                        for fp in opt_passes:
                            w = ws[fp]
                            init, name = mixed_state(w), f"lr={olr} F={fp} reg={reg}"
                            arms[f"{name} alone"] = init
                            arms[name] = finetune(episodes, base["lr"], base["passes"], init)
                            meta[name] = {"opt_lr": olr, "fit_passes": fp, "reg": reg, "w": json.dumps(w.tolist())}
                return arms, meta

            fgrid = val_grid(out / f"val_grid_specopt_fit{st}.csv", "specopt fitting grid", fit_arms)
            fit_sel = {}
            for n in Ns:
                part = fgrid[fgrid.N == n].groupby(["opt_lr", "fit_passes", "reg"])
                olr, fp, reg = part["gain_pp"].mean().idxmax()
                fit_sel[n] = {"opt_lr": float(olr), "fit_passes": int(fp), "reg": float(reg),
                              "val_gain_pp_root_ft_settings": float(part["gain_pp"].mean().max()),
                              "val_alone_gain_pp": float(part["alone_gain_pp"].mean()[(olr, fp, reg)])}

            # 2. the usual fine-tuning grid from the fitted start (its coefficients reused from step 1, no new fit)
            def ft_arms(key, n, episodes):
                s = fit_sel[n]
                hit = fgrid[(fgrid.dataset == key) & (fgrid.N == n) & (fgrid.opt_lr == s["opt_lr"])
                            & (fgrid.fit_passes == s["fit_passes"]) & (fgrid.reg == s["reg"])]
                init = mixed_state(torch.tensor(json.loads(hit["w"].iloc[0]), device=device))
                arms, meta = {}, {}
                for lr in start_lrs:
                    for p in start_passes:
                        arms[f"lr={lr} P={p}"] = finetune(episodes, lr, p, init)
                        meta[f"lr={lr} P={p}"] = {"lr": lr, "passes": p}
                return arms, meta

            ogrid = val_grid(out / f"val_grid_specopt_ft{st}.csv", "specopt fine-tuning grid", ft_arms)
            for n in Ns:
                part = ogrid[ogrid.N == n].groupby(["lr", "passes"])["gain_pp"].mean()
                lr, p = part.idxmax()
                fit_sel[n].update({"lr": float(lr), "passes": int(p), "val_gain_pp": float(part.max())})

            # 3. pass-matched root controls: the root fine-tuned for F and for F + P passes, learning rate chosen on val
            budgets = {n: sorted({fit_sel[n]["fit_passes"], fit_sel[n]["fit_passes"] + fit_sel[n]["passes"]}) for n in Ns}

            def root_arms(key, n, episodes):
                arms, meta = {}, {}
                for b in budgets[n]:
                    for lr in start_lrs:
                        arms[f"lr={lr} passes={b}"] = finetune(episodes, lr, b)
                        meta[f"lr={lr} passes={b}"] = {"lr": lr, "passes": b}
                return arms, meta

            rgrid = val_grid(out / f"val_grid_specopt_root{st}.csv", "pass-matched root grid", root_arms)
            for n in Ns:
                for tag, b in (("F", fit_sel[n]["fit_passes"]), ("F+P", fit_sel[n]["fit_passes"] + fit_sel[n]["passes"])):
                    part = rgrid[(rgrid.N == n) & (rgrid.passes == b)].groupby("lr")["gain_pp"].mean()
                    if part.empty:
                        raise RuntimeError(f"{out / f'val_grid_specopt_root{st}.csv'} lacks {b} passes at N={n}; delete it")
                    fit_sel[n].update({f"root_lr_{tag}": float(part.idxmax()), f"root_passes_{tag}": int(b),
                                       f"root_val_gain_pp_{tag}": float(part.max())})
                chosen[f"specopt+ft N={n}"] = {"start": "specopt", "N": n, "step": 0.0, **fit_sel[n]}
        save_json(out / f"selected_start_ft{st}.json", chosen)
        log("Selected on validation (start + fine-tune):", json.dumps(chosen))

        stest_csv = out / f"test_episodes_start_ft{st}.csv"
        if stest_csv.is_file():
            stest = pd.read_csv(stest_csv)
            log("Start + fine-tune test: loaded")
        else:
            rows = []
            for key in test_keys:
                episodes = support(key, max(Ns))
                arms = {"root": root, "own": bank[key]}
                for n in Ns:
                    built = starts(episodes[:n], key)
                    base = chosen[f"root+ft N={n}"]
                    for name, c in chosen.items():
                        if c["N"] != n:
                            continue
                        if c["start"] == "specopt":
                            w = fit_specialist_weights(episodes[:n], c["opt_lr"], c["fit_passes"], c["reg"])
                            init = mixed_state(w)
                            arms[f"specopt N={n}"] = init  # scored before any fine-tuning
                            arms[name] = finetune(episodes[:n], c["lr"], c["passes"], init)
                            arms[f"specopt+ft(root settings) N={n}"] = finetune(episodes[:n], base["lr"], base["passes"], init)
                            arms[f"root+ft(F) N={n}"] = finetune(episodes[:n], c["root_lr_F"], c["root_passes_F"])
                            arms[f"root+ft(F+P) N={n}"] = finetune(episodes[:n], c["root_lr_F+P"], c["root_passes_F+P"])
                            spec_choices.setdefault(f"{key} N={n}", {})["specopt"] = {
                                "w": {k: round(float(x), 4) for k, x in zip(good, w.tolist())},
                                "distance_from_root": round(length({k: init[k] - root[k] for k in names}), 3)}
                            continue
                        arms[name] = finetune(episodes[:n], c["lr"], c["passes"], built[(c["start"], c["step"])])
                        if c["start"] != "root":  # same start, root's fine-tuning settings: isolates the start
                            arms[f"{c['start']}+ft(root settings) N={n}"] = finetune(
                                episodes[:n], base["lr"], base["passes"], built[(c["start"], c["step"])])
                acc = evaluate(arms, key, "test", args.test_episodes)  # same episodes as the first test
                rows += [{"dataset": key, "episode": e, **{f"{a}_acc": acc[a][e] for a in arms}}
                         for e in range(args.test_episodes)]
                del arms
                log(f"Start + fine-tune test: {key} done")
            stest = pd.DataFrame(rows)
            stest.to_csv(stest_csv, index=False)

        if spec_choices:
            save_json(out / f"spec_choices_start_ft{st}.json", spec_choices)
        s_arms = [c[:-4] for c in stest.columns if c.endswith("_acc") and c != "root_acc"]
        sreport = []
        for key in test_keys:
            g = stest[stest.dataset == key]
            row = {"dataset": key, "type": split["type"][key], "distance_to_train": split["distance_to_train"][key],
                   "train_classes": len(classes[key]["train"]), "root_pct": g["root_acc"].mean()}
            for a in s_arms:
                diff = paired_difference(g[f"{a}_acc"].values, g["root_acc"].values, stream(args.seed, "bootstrap", key, a))
                row[f"{a} gain"], row[f"{a} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            for n in Ns:
                for start in [k for k in kinds if k != "root"]:
                    diff = paired_difference(g[f"{start}+ft N={n}_acc"].values, g[f"root+ft N={n}_acc"].values,
                                             stream(args.seed, "bootstrap start", key, start, n))
                    row[f"{start}+ft minus root+ft N={n}"] = diff["mean_pp"]
                    row[f"{start}+ft minus root+ft N={n} ci"] = [round(x, 2) for x in diff["ci95_pp"]]
                if "specopt" in kinds:
                    pairs = {  # identical fine-tuning; pass-matched (2); 7 coefficients vs all weights (2)
                        f"specopt+ft(root settings) minus root+ft N={n}": (f"specopt+ft(root settings) N={n}", f"root+ft N={n}"),
                        f"specopt+ft minus root+ft(F+P) N={n}": (f"specopt+ft N={n}", f"root+ft(F+P) N={n}"),
                        f"specopt minus root+ft(F) N={n}": (f"specopt N={n}", f"root+ft(F) N={n}"),
                        f"specopt minus root+ft N={n}": (f"specopt N={n}", f"root+ft N={n}")}
                    if "specgrad" in kinds:  # whole methods; and the two starts under identical (root's) fine-tuning
                        pairs[f"specopt+ft minus specgrad+ft N={n}"] = (f"specopt+ft N={n}", f"specgrad+ft N={n}")
                        pairs[f"specopt+ft(root settings) minus specgrad+ft(root settings) N={n}"] = (
                            f"specopt+ft(root settings) N={n}", f"specgrad+ft(root settings) N={n}")
                    for col, (a, b) in pairs.items():
                        diff = paired_difference(g[f"{a}_acc"].values, g[f"{b}_acc"].values,
                                                 stream(args.seed, "bootstrap specopt", key, col))
                        row[col], row[f"{col} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            sreport.append(row)
        sreport = pd.DataFrame(sreport)
        sreport.round(3).to_csv(out / f"report_test_start_ft{st}.csv", index=False)
        sgains = [f"{a} gain" for a in s_arms]
        deltas = [f"{s}+ft minus root+ft N={n}" for n in Ns for s in kinds if s != "root"]
        ssummary = {
            "selected": chosen,
            "mean_gain_pp": sreport[sgains].mean().round(3).to_dict(),
            "start_minus_root_start_pp": sreport[deltas].mean().round(3).to_dict(),
            "start_beats_root_start_datasets": {c: int((sreport[c] > 0).sum()) for c in deltas},
            "near_start_minus_root_start_pp": sreport[sreport["type"] == "near"][deltas].mean().round(3).to_dict(),
            "far_start_minus_root_start_pp": sreport[sreport["type"] == "far"][deltas].mean().round(3).to_dict(),
        }
        opt_cols = [c for c in sreport.columns if c.startswith("specopt") and " minus " in c and not c.endswith(" ci")
                    and c not in deltas]
        if opt_cols:
            ssummary["specopt_comparisons_pp"] = sreport[opt_cols].mean().round(3).to_dict()
            ssummary["specopt_comparisons_first_better_datasets"] = {c: int((sreport[c] > 0).sum()) for c in opt_cols}
        save_json(out / f"summary_start_ft{st}.json", ssummary)
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print("\nStart + fine-tune, gain over root (pp):")
            print(sreport[["dataset", "type", "train_classes", *sgains]].sort_values("dataset").round(2).to_string(index=False))
            print("\nBuilt start minus root start (both fine-tuned, pp):")
            print(sreport[["dataset", "type", *deltas]].round(2).to_string(index=False))
            if opt_cols:
                print("\nspecopt comparisons (pp; root+ft(F) and root+ft(F+P) are pass-matched):")
                print(sreport[["dataset", "type", *opt_cols]].round(2).to_string(index=False))
        print("\nSummary (start + fine-tune):", json.dumps(ssummary, indent=2))
        log("Saved to", out)

    if "project" in phases:
        # ---------------- diagnostic: is the own specialist's change inside the source span? ----------------
        # Uses the own specialist, which deployment never has. Classes: train = own specialist and oracle fit,
        # val = own checkpoint, step multiplier c and oracle settings, test = evaluation (identical episodes).
        p_scales = sorted(set(floats(args.project_scales)) | {1.0})
        p_passes, p_lrs = floats(args.project_fit_passes, int), floats(args.project_fit_lrs)
        p_sets = args.project_datasets.split(",")
        p_keys = (val_keys if "val" in p_sets else []) + (test_keys if "test" in p_sets else [])
        good = [k for k in train_keys if val_gain[k] >= args.spec_min_gain]
        if not good:
            raise RuntimeError(f"No source specialist has an own-val gain >= {args.spec_min_gain}")
        moved = [k for k in train_keys if length({n: bank[k][n] - root[n] for n in names}) > 0]
        log("project: good source specialists (own-val gain, pp):", {k: round(val_gain[k], 2) for k in good})
        save_json(out / "settings_project.json", {
            "datasets": p_keys, "good": good, "all": moved, "spec_min_gain": args.spec_min_gain,
            "project_min_gain": args.project_min_gain, "scales": p_scales, "fit_passes": p_passes, "fit_lrs": p_lrs,
            "select_episodes": args.project_select_episodes, "fit_episodes": args.project_fit_episodes,
            "test_episodes": args.test_episodes}, match=True)
        p_dir = out / "project"
        p_dir.mkdir(exist_ok=True)

        def pdot(a, b):
            return sum((a[n].double() * b[n].double()).sum() for n in names).item()

        delta = {k: {n: bank[k][n] - root[n] for n in names} for k in moved}
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed * 1000 + 7)
        random_span = []  # one random direction per good specialist, same norm in every weight tensor
        for k in good:
            r = {}
            for n in names:
                x = torch.randn(root[n].shape, generator=gen, device=device)
                r[n] = x * (delta[k][n].norm() / x.norm())
            random_span.append(r)
        spans = {"good": [delta[k] for k in good], "all": [delta[k] for k in moved], "random": random_span}
        grams = {s: np.array([[pdot(a, b) for b in d] for a in d]) for s, d in spans.items()}
        good_D = {n: torch.stack([delta[k][n] for k in good]) for n in names}

        def combine(coef, dirs, c=1.0):
            return {k: (root[k] + c * sum(float(a) * d[k] for a, d in zip(coef, dirs))) if k in names else root[k]
                    for k in root}

        def select_score(state, key):
            with torch.no_grad():
                return accuracy_on(net, state, album, cfg, key, "val", "project select", args.seed,
                                   args.project_select_episodes, device)

        def fit_oracle(key, lr):
            """Coefficients on the good span fitted for accuracy on the dataset's own train classes (only w trained)."""
            net.load_state_dict(root)
            net.train()
            w = torch.zeros(len(good), device=device, requires_grad=True)
            optimizer = torch.optim.Adam([w], lr=lr)
            saved = {}
            for done in range(1, max(p_passes) + 1):
                rng = stream(args.seed, "project fit", key)  # the same episodes in every pass
                for _ in range(args.project_fit_episodes):
                    s, q, _meta = album.episode(key, "train", rng, device)
                    mixed = {n: root[n] + torch.tensordot(w, good_D[n], dims=1) for n in names}
                    logits = protonet_logits(functional_call(net, mixed, (torch.cat([s, q]),)), cfg)
                    optimizer.zero_grad(set_to_none=True)
                    F.cross_entropy(logits, targets).backward()
                    optimizer.step()
                if done in p_passes:
                    saved[done] = w.detach().clone()
            net.eval()
            return saved

        for key in p_keys:
            csv_path, info_path = p_dir / f"{key}.csv", p_dir / f"{key}.json"
            if csv_path.is_file() and info_path.is_file():
                log(f"project: {key} loaded")
                continue
            own = {n: bank[key][n] - root[n] for n in names}
            own_sq = pdot(own, own)
            info = {"own_val_gain_pp": round(val_gain[key], 3), "own_distance_from_root": round(own_sq ** 0.5, 4),
                    "select_pct": {"root": select_score(root, key), "own": select_score(bank[key], key)}, "spans": {}}
            arms = {"root": root, "own": bank[key]}
            for s, dirs in spans.items():
                b = np.array([pdot(d, own) for d in dirs])
                coef = np.linalg.pinv(grams[s]) @ b  # L2 projection of the own change onto the span
                captured = float(coef @ b) / own_sq if own_sq > 0 else float("nan")
                scores = {c: select_score(combine(coef, dirs, c), key) for c in p_scales}
                best_c = max(scores, key=scores.get)
                arms[f"{s} proj"] = combine(coef, dirs, 1.0)
                arms[f"{s} proj scaled"] = combine(coef, dirs, best_c)
                info["spans"][s] = {"size": len(dirs), "captured_norm_sq": round(captured, 4),
                                    "residual_norm_sq": round(1 - captured, 4),
                                    "cos_to_own": round(max(captured, 0.0) ** 0.5, 4),
                                    "chosen_scale": best_c, "select_pct_by_scale": {str(c): round(v, 3) for c, v in scores.items()},
                                    **({"coefficients": dict(zip(good, np.round(coef, 4).tolist()))} if s == "good" else {})}
            # accuracy oracle on the good span: fitted on train classes, settings chosen on val classes
            best = None
            for lr in p_lrs:
                for fp, w in fit_oracle(key, lr).items():
                    score = select_score(combine(w.tolist(), spans["good"]), key)
                    if best is None or score > best[0]:
                        best = (score, lr, fp, w)
            arms["good oracle"] = combine(best[3].tolist(), spans["good"])
            info["oracle"] = {"lr": best[1], "passes": best[2], "select_pct": round(best[0], 3),
                              "coefficients": dict(zip(good, np.round(best[3].cpu().numpy(), 4).tolist())),
                              "distance_from_root": round(length({n: arms["good oracle"][n] - root[n] for n in names}), 4)}
            acc = evaluate(arms, key, "project", args.test_episodes)
            pd.DataFrame({f"{a}_acc": v for a, v in acc.items()}).rename_axis("episode").to_csv(csv_path)
            save_json(info_path, info)
            del arms
            log(f"project: {key} done (own val gain {val_gain[key]:+.2f} pp, good span captures "
                f"{info['spans']['good']['captured_norm_sq']:.3f} of the own change)")

        # ---------------- report ----------------
        p_arms = ["own", "good proj", "good proj scaled", "good oracle", "all proj", "all proj scaled",
                  "random proj", "random proj scaled"]
        prows = []
        for key in p_keys:
            g = pd.read_csv(p_dir / f"{key}.csv")
            info = json.loads((p_dir / f"{key}.json").read_text())
            row = {"dataset": key, "role": "val" if key in val_keys else "test", "type": split["type"][key],
                   "own_val_gain": info["own_val_gain_pp"], "eligible": info["own_val_gain_pp"] >= args.project_min_gain,
                   "root_pct": g["root_acc"].mean()}
            for a in p_arms:
                diff = paired_difference(g[f"{a}_acc"].values, g["root_acc"].values, stream(args.seed, "bootstrap project", key, a))
                row[f"{a} gain"], row[f"{a} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            for a in p_arms[1:]:
                row[f"{a} recovery"] = row[f"{a} gain"] / row["own gain"] if row["own gain"] > 0 else float("nan")
            for s in spans:
                row[f"{s} captured"] = info["spans"][s]["captured_norm_sq"]
                row[f"{s} scale"] = info["spans"][s]["chosen_scale"]
            prows.append(row)
        preport = pd.DataFrame(prows)
        preport.round(4).to_csv(out / "report_project.csv", index=False)
        elig = preport[preport["eligible"]]
        gain_cols = [f"{a} gain" for a in p_arms]
        psummary = {
            "datasets": p_keys, "good": good,
            "eligible": elig["dataset"].tolist(),
            "mean_gain_pp_all": preport[gain_cols].mean().round(3).to_dict(),
            "mean_gain_pp_eligible": elig[gain_cols].mean().round(3).to_dict(),
            # ratio of summed gains: stabler than the mean of per-dataset ratios
            "recovery_pooled_eligible": {a: round(float(elig[f"{a} gain"].sum() / elig["own gain"].sum()), 3)
                                         if len(elig) and elig["own gain"].sum() > 0 else None for a in p_arms[1:]},
            "recovery_median_eligible": {a: round(float(elig[f"{a} recovery"].median()), 3) if len(elig) else None
                                         for a in p_arms[1:]},
            "captured_norm_sq_mean": {s: round(float(preport[f"{s} captured"].mean()), 4) for s in spans},
        }
        save_json(out / "summary_project.json", psummary)
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print("\nProjection diagnostic, gain over root on test classes (pp):")
            print(preport[["dataset", "role", "type", "own_val_gain", "eligible", "root_pct", *gain_cols]]
                  .round(2).to_string(index=False))
            print("\nRecovery (arm gain / own gain) and share of the own change's squared norm inside each span:")
            print(preport[["dataset", *[f"{a} recovery" for a in p_arms[1:]], *[f"{s} captured" for s in spans]]]
                  .round(3).to_string(index=False))
        print("\nSummary (project):", json.dumps(psummary, indent=2))
        log("Saved to", out)

    if "formula" in phases:
        # ---------------- third phase: starting point from the embedding formula ----------------
        variants = args.formula_weights.split(",")
        if "uniform" not in variants:
            variants.append("uniform")
        emb_variants = [v for v in variants if v != "uniform"]
        f_steps = floats(args.formula_steps)
        pool = [k for k in train_keys if val_gain[k] >= args.formula_min_val_gain]
        if not pool:
            raise RuntimeError(f"No training specialist has an own-val gain >= {args.formula_min_val_gain}; "
                               f"gains: { {k: round(v, 2) for k, v in val_gain.items() if k in train_keys} }")
        log("Formula pool (own-val gain over step 0):", {k: round(val_gain[k], 2) for k in pool})
        save_json(out / "settings_phase3.json", {"Ns": Ns, "variants": variants, "formula_steps": f_steps,
                                                 "formula_min_val_gain": args.formula_min_val_gain,
                                                 "formula_embed_episodes": args.formula_embed_episodes, "pool": pool,
                                                 "start_steps": start_steps, "start_ft_lrs": start_lrs,
                                                 "start_ft_passes": start_passes, "tune_episodes": args.tune_episodes,
                                                 "test_episodes": args.test_episodes}, match=True)
        pool_delta = {k: {n: bank[k][n] - root[n] for n in names} for k in pool}

        emb_net = new_encoder(device)
        emb_net.load_state_dict(root)
        emb_net.eval()

        def embed(episodes):
            return np.mean([embedding(emb_net, s) for s, _, _ in episodes], axis=0)

        def to_unit(v):
            size = np.linalg.norm(v)
            if size == 0:
                raise RuntimeError("Zero-length centered embedding")
            return v / size

        train_emb = {}
        for k in train_keys:
            rng = stream(args.seed, "formula embed", k)
            train_emb[k] = embed([album.episode(k, "train", rng, device) for _ in range(args.formula_embed_episodes)])
        center = np.mean([train_emb[k] for k in train_keys], axis=0)
        pool_unit = np.stack([to_unit(train_emb[k] - center) for k in pool])

        def formula_weights(e, variant):
            sims = pool_unit @ to_unit(e - center)
            if variant == "uniform":
                w = np.full(len(pool), 1 / len(pool))
            elif variant == "knn3":
                top = np.argsort(-sims)[:min(3, len(pool))]
                w = np.zeros(len(pool))
                w[top] = 1 / len(top)
            else:
                z = sims / float(variant)
                w = np.exp(z - z.max())
                w /= w.sum()
            return w, sims

        def formula_direction(e, variant):
            w, _ = formula_weights(e, variant)
            return unit({n: sum(float(w[j]) * pool_delta[k][n] for j, k in enumerate(pool) if w[j] > 0) for n in names})

        # Stage A (one step): weighting rule and step size, every rule including uniform
        fgrid_csv = out / "val_grid_formula.csv"
        if fgrid_csv.is_file():
            fgrid = pd.read_csv(fgrid_csv, dtype={"weights": str})
            log("Formula grid: loaded")
        else:
            rows = []
            for key in val_keys:
                episodes = support(key, max(Ns))
                for n in Ns:
                    e = embed(episodes[:n])
                    arms, meta = {"root": root}, {}
                    for v in variants:
                        u = formula_direction(e, v)
                        for d in f_steps:
                            arms[f"{v} d={d}"] = step_from_root(u, d)
                            meta[f"{v} d={d}"] = {"N": n, "weights": v, "step": d}
                    acc = evaluate(arms, key, "tune", args.tune_episodes)
                    rows += [{"dataset": key, **m, "gain_pp": float((acc[a] - acc["root"]).mean())} for a, m in meta.items()]
                    del arms
                log(f"Formula grid: {key} done")
            fgrid = pd.DataFrame(rows)
            fgrid.to_csv(fgrid_csv, index=False)

        # "formula" = best embedding-based rule; "uniform" = same pool, no embedding; each with its own step
        formula = {}
        for n in Ns:
            part = fgrid[(fgrid.N == n) & fgrid.weights.isin(emb_variants)].groupby(["weights", "step"])["gain_pp"].mean()
            v, d = part.idxmax()
            formula[f"formula N={n}"] = {"N": n, "weights": str(v), "step": float(d), "val_gain_pp": float(part.max())}
            part = fgrid[(fgrid.N == n) & (fgrid.weights == "uniform")].groupby("step")["gain_pp"].mean()
            formula[f"uniform N={n}"] = {"N": n, "weights": "uniform", "step": float(part.idxmax()),
                                         "val_gain_pp": float(part.max())}

        # Stage B (start + fine-tuning): step, learning rate and passes for both kinds
        fftgrid_csv = out / "val_grid_formula_ft.csv"
        if fftgrid_csv.is_file():
            fftgrid = pd.read_csv(fftgrid_csv)
            log("Formula + fine-tune grid: loaded")
        else:
            rows = []
            for key in val_keys:
                episodes = support(key, max(Ns))
                for n in Ns:
                    e = embed(episodes[:n])
                    arms, meta = {"root": root}, {}
                    for kind in ("formula", "uniform"):
                        u = formula_direction(e, formula[f"{kind} N={n}"]["weights"])
                        for d in start_steps:
                            for lr in start_lrs:
                                for p in start_passes:
                                    name = f"{kind} d={d} lr={lr} passes={p}"
                                    arms[name] = finetune(episodes[:n], lr, p, step_from_root(u, d))
                                    meta[name] = {"kind": kind, "N": n, "step": d, "lr": lr, "passes": p}
                    acc = evaluate(arms, key, "tune", args.tune_episodes)
                    rows += [{"dataset": key, **m, "gain_pp": float((acc[a] - acc["root"]).mean())} for a, m in meta.items()]
                    del arms
                log(f"Formula + fine-tune grid: {key} done")
            fftgrid = pd.DataFrame(rows)
            fftgrid.to_csv(fftgrid_csv, index=False)

        for n in Ns:
            for kind in ("formula", "uniform"):
                part = fftgrid[(fftgrid.N == n) & (fftgrid.kind == kind)].groupby(["step", "lr", "passes"])["gain_pp"].mean()
                d, lr, p = part.idxmax()
                formula[f"{kind}+ft N={n}"] = {"N": n, "weights": formula[f"{kind} N={n}"]["weights"], "step": float(d),
                                               "lr": float(lr), "passes": int(p), "val_gain_pp": float(part.max())}
        save_json(out / "selected_formula.json", formula)
        log("Selected on validation (formula):", json.dumps(formula))

        ftest_csv = out / "test_episodes_formula.csv"
        if ftest_csv.is_file():
            ftest = pd.read_csv(ftest_csv)
            log("Formula test: loaded")
        else:
            rows, used = [], {}
            for key in test_keys:
                episodes = support(key, max(Ns))
                arms = {"root": root, "own": bank[key]}
                used[key] = {}
                for n in Ns:
                    e = embed(episodes[:n])
                    base = chosen[f"root+ft N={n}"]
                    arms[f"root+ft N={n}"] = finetune(episodes[:n], base["lr"], base["passes"])
                    for kind in ("formula", "uniform"):
                        one, ft = formula[f"{kind} N={n}"], formula[f"{kind}+ft N={n}"]
                        u = formula_direction(e, one["weights"])
                        arms[f"{kind} N={n}"] = step_from_root(u, one["step"])
                        arms[f"{kind}+ft N={n}"] = finetune(episodes[:n], ft["lr"], ft["passes"], step_from_root(u, ft["step"]))
                        arms[f"{kind}+ft(root settings) N={n}"] = finetune(episodes[:n], base["lr"], base["passes"],
                                                                          step_from_root(u, ft["step"]))
                    w, sims = formula_weights(e, formula[f"formula N={n}"]["weights"])
                    used[key][f"N={n}"] = {pool[j]: {"weight": round(float(w[j]), 4), "similarity": round(float(sims[j]), 3)}
                                           for j in np.argsort(-w) if w[j] > 0}
                acc = evaluate(arms, key, "test", args.test_episodes)  # same episodes as the earlier tests
                rows += [{"dataset": key, "episode": i, **{f"{a}_acc": acc[a][i] for a in arms}}
                         for i in range(args.test_episodes)]
                del arms
                log(f"Formula test: {key} done")
            save_json(out / "formula_weights_test.json", used)
            ftest = pd.DataFrame(rows)
            ftest.to_csv(ftest_csv, index=False)

        f_arms = [c[:-4] for c in ftest.columns if c.endswith("_acc") and c != "root_acc"]
        comparisons = {f"N={n}": [(f"formula N={n}", f"uniform N={n}"),
                                  (f"formula+ft N={n}", f"uniform+ft N={n}"),
                                  (f"formula+ft N={n}", f"root+ft N={n}"),
                                  (f"formula+ft(root settings) N={n}", f"root+ft N={n}"),
                                  (f"uniform+ft N={n}", f"root+ft N={n}")] for n in Ns}
        freport = []
        for key in test_keys:
            g = ftest[ftest.dataset == key]
            row = {"dataset": key, "type": split["type"][key], "distance_to_train": split["distance_to_train"][key],
                   "train_classes": len(classes[key]["train"]), "root_pct": g["root_acc"].mean()}
            for a in f_arms:
                diff = paired_difference(g[f"{a}_acc"].values, g["root_acc"].values, stream(args.seed, "bootstrap", key, a))
                row[f"{a} gain"], row[f"{a} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            for pairs in comparisons.values():
                for a, b in pairs:
                    diff = paired_difference(g[f"{a}_acc"].values, g[f"{b}_acc"].values,
                                             stream(args.seed, "bootstrap pair", key, a, b))
                    row[f"{a} minus {b}"], row[f"{a} minus {b} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            freport.append(row)
        freport = pd.DataFrame(freport)
        freport.round(3).to_csv(out / "report_test_formula.csv", index=False)
        fgains = [f"{a} gain" for a in f_arms]
        fdeltas = [f"{a} minus {b}" for pairs in comparisons.values() for a, b in pairs]
        fsummary = {
            "pool": pool, "selected": formula,
            "mean_gain_pp": freport[fgains].mean().round(3).to_dict(),
            "mean_difference_pp": freport[fdeltas].mean().round(3).to_dict(),
            "first_beats_second_datasets": {c: int((freport[c] > 0).sum()) for c in fdeltas},
            "near_mean_difference_pp": freport[freport["type"] == "near"][fdeltas].mean().round(3).to_dict(),
            "far_mean_difference_pp": freport[freport["type"] == "far"][fdeltas].mean().round(3).to_dict(),
        }
        save_json(out / "summary_formula.json", fsummary)
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print("\nEmbedding formula, gain over root (pp):")
            print(freport[["dataset", "type", "train_classes", *fgains]].round(2).to_string(index=False))
            print("\nPaired differences (pp):")
            print(freport[["dataset", "type", *fdeltas]].round(2).T.to_string(header=False))
        print("\nSummary (formula):", json.dumps(fsummary, indent=2))
        log("Saved to", out)

if __name__ == "__main__":
    main()
