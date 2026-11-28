"""Train on two datasets per source domain and validate on its third dataset."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from episodes import Album, stream
from learner import classify, embedding, new_encoder
from run import evaluate_domain, optimize_episodes, save_json, save_state, train_root


PROTOCOL = "balanced_dataset_holdout_v1"
POOLED = "root_all_anchor_data"


def make_split(cfg, fold):
    groups = cfg["domains"]
    order = cfg["fold_order"]
    keys = [k for datasets in groups.values() for k in datasets]
    if (len(order) != 10 or len(set(order)) != 10 or set(order) != set(groups)
            or any(len(v) != 3 for v in groups.values()) or len(set(keys)) != 30):
        raise ValueError("Expected ten domains, each with three distinct datasets.")
    test = [order[(fold + offset) % 10] for offset in range(3)]
    source = [domain for domain in order if domain not in test]
    splits = {}
    for i, domain in enumerate(order):
        datasets = groups[domain]
        if domain in test:
            splits[domain] = {"test": datasets}
        else:
            # Stagger the reserved dataset across domains and rotate it across folds.
            held = (2 + i + fold) % 3
            splits[domain] = {"validation": [datasets[held]],
                              "train": [k for j, k in enumerate(datasets) if j != held]}
    return {"source": source, "test": test}, splits


class DatasetEpisodes:
    def __init__(self, path, cfg, splits, test):
        self.splits = splits
        # Reuse the existing image loader and sampler. Each key is one physical
        # dataset. Its eligible classes stay together in that dataset's split.
        keys = [key for parts in splits.values() for part, group in parts.items()
                if (part == "test") == test for key in group]
        lookup = {k: [k] for k in keys}
        self.album = Album(path, {**cfg, "domains": lookup}, {"source": [], "validation": keys, "test": []})

    def sample(self, key, rng, device):
        return self.album.episode(key, "outer", rng, device)

    def episode(self, domain, partition, rng, device):
        # Interface used by the existing paired evaluator.
        if partition == "diagnostic":
            key = self.splits[domain]["validation"][0]
        else:
            key = str(rng.choice(self.splits[domain]["test"]))
        return self.sample(key, rng, device)


def train_model_family(root, data, cfg, roles, splits, out, seed, device, report):
    domains = roles["source"]
    batch_size = cfg["episodes_per_update"]
    train_keys = [key for domain in domains for key in splits[domain]["train"]]
    for count in (cfg["validate_every"], cfg["root_updates"]):
        if count * batch_size % len(train_keys):
            raise ValueError("Root validation and final checkpoints must end on a complete training-dataset cycle.")

    def root_step(model, optimizer, step):
        episodes = []
        for j in range(batch_size):
            pos = (step - 1) * batch_size + j
            cycle, index = divmod(pos, len(train_keys))
            key = stream(seed, "root dataset order", cycle).permutation(train_keys)[index]
            episodes.append(data.sample(str(key), stream(seed, "root episode", pos), device))
        return optimize_episodes(model, optimizer, episodes, cfg)

    def validate(model):
        domain_scores = []
        params = dict(model.named_parameters())
        for domain in domains:
            key = splits[domain]["validation"][0]
            rng = stream(seed, "checkpoint validation", domain)
            accuracies = []
            for _ in range(cfg["validation_episodes_per_domain"]):
                support, query, _ = data.sample(key, rng, device)
                _, accuracy = classify(model, params, support, query, cfg)
                accuracies.append(accuracy)
            domain_scores.append(float(np.mean(accuracies)))
        report({f"checkpoint_validation/{domain}": score for domain, score in zip(domains, domain_scores)})
        return float(np.mean(domain_scores))

    train_root(root, cfg, roles, data, out, seed, device, report, update_step=root_step, validate=validate)
    root.eval()

    def warm_batch(domain, step):
        keys = splits[domain]["train"]
        for j in range(batch_size):
            pos = step * batch_size + j
            key = keys[pos % len(keys)]
            yield data.sample(key, stream(seed, "warmup episode", domain, pos), device)

    for domain in domains:
        path = out / f"anchor_{domain}.pt"
        if path.exists():
            continue
        model = new_encoder(device)
        model.load_state_dict(root.state_dict())
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["outer_lr"])
        for step in range(cfg["anchor_updates"]):
            loss = optimize_episodes(model, optimizer, warm_batch(domain, step), cfg)
            if step == 0 or (step + 1) % 10 == 0:
                report({"anchor/domain": domain, "anchor/update": step + 1, "anchor/query_loss": loss})
        vectors = []
        for i in range(cfg["knot_episodes"]):
            key = splits[domain]["train"][i % 2]
            support, _, _ = data.sample(key, stream(seed, "knot", domain, i), device)
            vectors.append(embedding(root, support))
        save_state(path, {"model": model.state_dict(), "knot": torch.from_numpy(np.mean(vectors, axis=0))})

    path = out / f"{POOLED}.pt"
    if path.exists():
        return
    model = new_encoder(device)
    model.load_state_dict(root.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["outer_lr"])
    completed = 0
    for step in range(cfg["anchor_updates"]):
        for domain in stream(seed, "pooled order", step).permutation(domains).tolist():
            loss = optimize_episodes(model, optimizer, warm_batch(domain, step), cfg)
            completed += 1
            if completed == 1 or completed % 10 == 0:
                report({"pooled/update": completed, "pooled/query_loss": loss})
    save_state(path, {"model": model.state_dict(), "extra_episodes": completed * batch_size})


def evaluate(root, data, cfg, roles, out, seed, device, test, report):
    phase = "test" if test else "dataset_validation"
    evaluated = roles["test"] if test else roles["source"]
    bank, knots = {}, {}
    for d in roles["source"]:
        saved = torch.load(out / f"anchor_{d}.pt", map_location="cpu", weights_only=True)
        bank[d] = {k: v.to(device) for k, v in saved["model"].items()}
        knots[d] = saved["knot"].numpy()
    pooled = torch.load(out / f"{POOLED}.pt", map_location=device, weights_only=True)["model"]
    arms = ["root", POOLED, "uniform", "nearest"]
    if not test:
        arms.append("own")
    for dim in cfg["spline_dimensions"]:
        arms.extend([f"spline_d{dim}", f"affine_d{dim}"])
    fields = ["role", "domain", "episode", "dataset", "classes", "support", "query",
              "retained_domains", "nearest_domain", "weights"]
    fields.extend(f"{arm}_{m}" for arm in arms for m in ("acc", "loss"))
    dest = out / f"{phase}_episodes.csv"
    tmp = dest.with_suffix(".csv.tmp")
    results = {}
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for d in evaluated:
            results[d] = evaluate_domain(root, data, cfg, phase, d, bank, knots, pooled, writer, seed,
                                         device, report, matched_name=POOLED)
            report({f"{phase}/{d}/{arm}": score for arm, score in results[d]["accuracy_pct"].items()})
    os.replace(tmp, dest)
    macro = {arm: float(np.mean([v["accuracy_pct"][arm] for v in results.values()])) for arm in arms}
    save_json(out / f"{phase}_summary.json", {"domains": results, "macro_accuracy_pct": macro})
    report({f"{phase}/macro/{arm}": score for arm, score in macro.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("balanced.json"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fold", type=int, choices=range(10), default=0)
    parser.add_argument("--shot", type=int, choices=[1, 5], default=5)
    parser.add_argument("--seed", type=int, default=93)
    parser.add_argument("--stage", choices=["train", "test"], default="train")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    cfg["shot"] = args.shot
    counts = ("root_updates", "validate_every", "episodes_per_update", "validation_episodes_per_domain",
              "anchor_updates", "evaluation_episodes", "knot_episodes", "query")
    if any(type(cfg[k]) is not int or cfg[k] <= 0 for k in counts):
        raise ValueError("All update and episode counts must be positive integers")
    if cfg["anchor_updates"] * cfg["episodes_per_update"] % 2 or cfg["knot_episodes"] % 2:
        raise ValueError("Warm-up and knot episodes must divide equally between two training datasets.")
    if not cfg["spline_dimensions"] or any(d not in range(1, 6) for d in cfg["spline_dimensions"]):
        raise ValueError("Expected spline dimensions from 1 through 5")
    roles, splits = make_split(cfg, args.fold)
    test = args.stage == "test"
    name = f"fold{args.fold}_{args.shot}shot_seed{args.seed}"
    out = args.output / PROTOCOL / name
    if test and not (out / "dataset_validation_summary.json").exists():
        raise FileNotFoundError(f"Complete the training and validation stage first: {out}")
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "protocol.json", {"protocol": PROTOCOL, "config": cfg, "roles": roles,
              "datasets_by_domain": splits, "fold": args.fold, "seed": args.seed}, match=True)
    print(json.dumps(splits, indent=2), flush=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = DatasetEpisodes(args.data, cfg, splits, test)
    save_json(out / f"{args.stage}_classes.json", data.album.classes, match=True)
    root = new_encoder(device)
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="ag-meta-6-spline-initialization", name=f"{PROTOCOL}_{name}_{args.stage}",
                         config={"protocol": PROTOCOL, "seed": args.seed, "fold": args.fold, "split": splits, **cfg})

    def report(metrics):
        print(metrics, flush=True)
        if run is not None:
            run.log(metrics)

    try:
        if test:
            root.load_state_dict(torch.load(out / "root.pt", map_location=device, weights_only=True)["model"])
        else:
            train_model_family(root, data, cfg, roles, splits, out, args.seed, device, report)
            step = json.loads((out / "root_curve.json").read_text())["best_step"]
            total = step * cfg["episodes_per_update"]
            extra = cfg["anchor_updates"] * cfg["episodes_per_update"]
            budgets = {"selected_root_episodes": total, "selected_root_episodes_per_domain": total // 7,
                       "selected_root_episodes_per_dataset": total // 14, "own_episodes_each": total + extra,
                       "pooled_root_episodes": total + 7 * extra, "warmup_per_domain": extra,
                       "validation_per_domain_at_checkpoint": cfg["validation_episodes_per_domain"],
                       "paired_evaluation_per_domain": cfg["evaluation_episodes"]}
            save_json(out / "episode_budget.json", budgets)
            report(budgets)
        evaluate(root.eval(), data, cfg, roles, out, args.seed, device, test, report)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
