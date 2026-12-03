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

Settings (alpha, d, fine-tuning learning rate and passes) are chosen per N on the val datasets
by mean gain over the root, then applied unchanged to the test datasets.

The run is resumable. Results go to <output>/unseen_study/protonet_seed<seed>_split<split_seed>_<shot>shot/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from episodes import Album, stream
from learner import new_encoder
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
    args = parser.parse_args()
    args.updates = (args.specialist_updates, args.root_updates)  # index 1 = root (train_model)
    args.every = (args.specialist_validate_every, args.root_validate_every)
    args.patience = (args.specialist_patience, args.root_patience)
    Ns, alphas, steps = floats(args.support_episodes, int), floats(args.alphas), floats(args.steps)
    ft_lrs, ft_passes = floats(args.ft_lrs), floats(args.ft_passes, int)

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = args.shot
    keys = sorted(k for group in cfg["domains"].values() for k in group)
    out = args.output / "unseen_study" / f"protonet_seed{args.seed}_split{args.split_seed}_{args.shot}shot"
    (out / "specialists").mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items()
                if k not in ("config", "data", "output", "neutral_embeddings", "updates", "every", "patience")}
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
    split = make_split(keys, means, {k: len(classes[k]["train"]) for k in keys}, args.split_seed)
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
    bank = {}
    for i, key in enumerate(train_keys + test_keys):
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

        role = "source" if key in train_keys else "test reference"
        log(f"Specialist {i + 1}/{len(train_keys) + len(test_keys)}: {key} ({role})")
        bank[key] = train_model(key, net, root, args.specialist_lr, cfg, args, device,
                                out / "specialists" / f"{key}.pt", sampler, validate)["model"]

    # ---------------- directions ----------------
    names = [n for n, _ in net.named_parameters()]

    def length(d):
        return torch.sqrt(sum(d[n].double().square().sum() for n in names)).item()

    def unit(d):
        size = length(d)
        return {n: d[n] / size for n in names}

    def step_from_root(u, d):
        return {k: (root[k] + d * u[k]) if k in u else root[k] for k in root}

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

    def finetune(episodes, lr, passes):
        net.load_state_dict(root)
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


if __name__ == "__main__":
    main()
