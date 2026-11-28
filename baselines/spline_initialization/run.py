"""Train the spline initialization pilot, or evaluate its locked bank on outer test domains."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from episodes import Album, fold_roles, stream
from learner import Affine, Spline, classify, embedding, mix, new_encoder


HERE = Path(__file__).resolve().parent
EVALUATION_KEYS = ("spline_dimensions", "evaluation_episodes")


def save_state(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def save_json(path, obj, match=False):
    if match and path.exists():
        if json.loads(path.read_text()) != obj:
            raise ValueError(f"Existing run has different settings or class pools: {path}")
        return
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(temp, path)


def check_protocol(out, cfg, fold, seed, roles):
    training = {k: v for k, v in cfg.items() if k not in EVALUATION_KEYS}
    protocol = {"baseline": "spline_initialization", "fold": fold, "seed": seed,
                "roles": roles, "config": training}
    path = out / "protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous == protocol:
            return
        # Original pilot checkpoints included these evaluation settings.
        for key in (*EVALUATION_KEYS, "spline_dimension"):
            previous["config"].pop(key, None)
        if previous != protocol:
            raise ValueError(f"Existing run has different training settings: {path}")
    save_json(path, protocol, match=False)


def train_update(model, optimizer, album, domains, cfg, rng, device):
    batches = (album.episode(str(rng.choice(domains)), "train", rng, device)
               for _ in range(cfg["episodes_per_update"]))
    return optimize_episodes(model, optimizer, batches, cfg)


def optimize_episodes(model, optimizer, batches, cfg):
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for support, query, _ in batches:
        loss, _ = classify(model, dict(model.named_parameters()), support, query, cfg, training=True)
        (loss / cfg["episodes_per_update"]).backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return total / cfg["episodes_per_update"]


def validation_accuracy(model, cfg, roles, album, seed, device):
    rng = stream(seed, "root validation")
    scores = []
    for _ in range(cfg["validation_episodes"]):
        support, query, _ = album.episode(roles["validation"][0], "outer", rng, device)
        _, accuracy = classify(model, dict(model.named_parameters()), support, query, cfg)
        scores.append(accuracy)
    return float(np.mean(scores))


def train_root(model, cfg, roles, album, out, seed, device, report, *, update_step=None, validate=None):
    if validate is None:
        def validate(model):
            return validation_accuracy(model, cfg, roles, album, seed, device)
    if update_step is None:
        def update_step(model, optimizer, step):
            return train_update(model, optimizer, album, roles["source"], cfg, stream(seed, "root", step), device)
    best_path = out / "root.pt"
    progress = out / "root_progress.pt"
    curve_path = out / "root_curve.json"
    # The curve is published only after all root updates have finished.
    if curve_path.exists() and best_path.exists():
        print("Loading completed root checkpoint", flush=True)
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True)["model"])
        return
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["outer_lr"])
    start, best = 0, -1.0
    history = []
    if progress.exists():
        saved = torch.load(progress, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best = saved["step"], saved["best"]
        if "history" in saved:
            history = saved["history"]
        else:
            # Older checkpoints only retained the best and latest models.
            selected = torch.load(best_path, map_location="cpu", weights_only=True)
            known = {selected["step"]: selected["validation_pct"]}
            if start not in known:
                known[start] = validate(model)
            history = [{"step": s, "validation_pct": known.get(s)}
                       for s in range(1, start + 1) if s % cfg["validate_every"] == 0 or s == start]
            del selected
            save_state(progress, {**saved, "history": history})
        del saved
    for step in range(start + 1, cfg["root_updates"] + 1):
        loss = update_step(model, optimizer, step)
        if step % cfg["validate_every"] and step != cfg["root_updates"]:
            if step == 1 or step % 10 == 0:
                report({"root_step": step, "query_loss": loss})
            continue
        accuracy = validate(model)
        history.append({"step": step, "validation_pct": accuracy})
        if accuracy > best:
            best = accuracy
            save_state(best_path, {"model": model.state_dict(), "step": step, "validation_pct": best})
        save_state(progress, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                              "step": step, "best": best, "history": history})
        report({"root_step": step, "query_loss": loss, "validation_pct": accuracy})
    selected = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(selected["model"])
    curve = {"validations": history, "best_step": selected["step"],
             "best_at_last_validation": history[-1]["validation_pct"] == selected["validation_pct"]}
    save_json(curve_path, curve)


def build_matched_root(root, album, cfg, domains, out, seed, device, report):
    path = out / "root_matched.pt"
    if path.exists():
        return
    matched = new_encoder(device)
    matched.load_state_dict(root.state_dict())
    optimizer = torch.optim.Adam(matched.parameters(), lr=cfg["outer_lr"])
    for step in range(cfg["anchor_updates"]):
        loss = train_update(matched, optimizer, album, domains, cfg,
                            stream(seed, "root matched", step), device)
        if step == 0 or (step + 1) % 10 == 0:
            report({"root_matched_updates": step + 1, "root_matched/query_loss": loss})
    save_state(path, {"model": matched.state_dict()})
    report({"root_matched_updates": cfg["anchor_updates"], "final_query_loss": loss})


def build_bank(root, album, cfg, domains, out, seed, device, report):
    root.eval()
    for domain in domains:
        path = out / f"anchor_{domain}.pt"
        if path.exists():
            continue
        anchor = new_encoder(device)
        anchor.load_state_dict(root.state_dict())
        optimizer = torch.optim.Adam(anchor.parameters(), lr=cfg["outer_lr"])
        for step in range(cfg["anchor_updates"]):
            loss = train_update(anchor, optimizer, album, [domain], cfg,
                                stream(seed, "anchor", domain, step), device)
            if step == 0 or (step + 1) % 10 == 0:
                report({"domain": domain, "anchor_update": step + 1, f"anchor_{domain}/query_loss": loss})
        rng = stream(seed, "knots", domain)
        samples = []
        for _ in range(cfg["knot_episodes"]):
            support, _, _ = album.episode(domain, "train", rng, device)
            samples.append(embedding(root, support))
        knot = torch.from_numpy(np.mean(samples, axis=0))
        save_state(path, {"model": anchor.state_dict(), "knot": knot})
        report({"completed_anchor": domain, "final_warmup_query_loss": loss})


def paired_difference(a, b, rng):
    delta = np.asarray(a) - np.asarray(b)
    samples = rng.choice(delta, (2000, len(delta)), replace=True).mean(1)
    return {"mean_pp": float(delta.mean()), "ci95_pp": np.quantile(samples, [0.025, 0.975]).tolist()}


def evaluate_domain(root, album, cfg, phase, domain, bank, knots, matched, writer, seed, device, report,
                    matched_name="root_matched"):
    has_own_anchor = phase in ("source", "dataset_validation")
    retained = [name for name in bank if name != domain]
    coordinates = np.stack([knots[name] for name in retained])
    fits = {}
    for d in cfg["spline_dimensions"]:
        fits[f"spline_d{d}"] = Spline(coordinates, d)
        fits[f"affine_d{d}"] = Affine(coordinates, d)

    fixed = {"root": dict(root.named_parameters()), matched_name: matched,
             "uniform": mix(bank, retained, np.full(len(retained), 1 / len(retained)))}
    if has_own_anchor:
        fixed["own"] = bank[domain]
    scores = {arm: [] for arm in [*fixed, "nearest", *fits]}
    weight_stats = {arm: [] for arm in fits}
    pool = "diagnostic" if has_own_anchor else "outer"
    rng = stream(seed, "paired evaluation", phase, domain)
    print(f"Evaluating {phase}/{domain}: {cfg['evaluation_episodes']} paired episodes", flush=True)
    for index in range(cfg["evaluation_episodes"]):
        support, query, meta = album.episode(domain, pool, rng, device)
        z = embedding(root, support)
        nearest = retained[np.linalg.norm(coordinates - z, axis=1).argmin()]
        row = {"role": phase, "domain": domain, "episode": index, "dataset": meta["dataset"],
               "classes": json.dumps(meta["classes"]), "support": json.dumps(meta["support"]),
               "query": json.dumps(meta["query"]), "retained_domains": json.dumps(retained),
               "nearest_domain": nearest}
        weights = {}
        for arm in scores:
            if arm in fits:
                w = fits[arm].weights(z)[0]
                weights[arm] = w.tolist()
                weight_stats[arm].append((w.min(), w.max(), np.abs(w).sum()))
                params = mix(bank, retained, w)
            elif arm == "nearest":
                params = bank[nearest]
            else:
                params = fixed[arm]
            loss, score = classify(root, params, support, query, cfg)
            row[arm + "_loss"], row[arm + "_acc"] = loss.item(), score
            scores[arm].append(score)
        row["weights"] = json.dumps(weights)
        writer.writerow(row)
        completed = index + 1
        if completed == 1 or completed % 10 == 0 or completed == cfg["evaluation_episodes"]:
            report({"role": phase, "domain": domain, "episodes_done": completed,
                    "episodes_total": cfg["evaluation_episodes"],
                    f"{phase}_{domain}/running_root_acc_pct": float(np.mean(scores["root"]))})

    comparisons = [(arm, reference) for arm in scores for reference in ("root", matched_name)
                   if arm != reference]
    for d in cfg["spline_dimensions"]:
        comparisons.append((f"spline_d{d}", "uniform"))
        if has_own_anchor:
            comparisons.append((f"spline_d{d}", "own"))
    item = {"role": phase, "episodes": cfg["evaluation_episodes"],
            "accuracy_pct": {arm: float(np.mean(values)) for arm, values in scores.items()},
            "dimensions": {}}
    for arm, reference in comparisons:
        key = f"{arm}_minus_{reference}"
        item[key] = paired_difference(scores[arm], scores[reference], stream(seed, "bootstrap", domain, key))
    for d in cfg["spline_dimensions"]:
        diagnostics = {}
        for method in ("spline", "affine"):
            arm = f"{method}_d{d}"
            low, high, l1 = np.mean(weight_stats[arm], axis=0).tolist()
            diagnostics[method] = {"condition": fits[arm].condition, "mean_min_weight": low,
                                   "mean_max_weight": high, "mean_l1_norm": l1}
        item["dimensions"][str(d)] = diagnostics
    return item


def evaluate(root, album, cfg, roles, out, seed, device, outer_test, report):
    bank, knots = {}, {}
    for domain in roles["source"]:
        saved = torch.load(out / f"anchor_{domain}.pt", map_location="cpu", weights_only=True)
        bank[domain] = {k: v.to(device) for k, v in saved["model"].items()}
        knots[domain] = saved["knot"].numpy()
    matched = torch.load(out / "root_matched.pt", map_location=device, weights_only=True)["model"]
    phases = ["test"] if outer_test else ["source", "validation"]
    label = "test" if outer_test else "pilot"
    dest = out / f"{label}_episodes.csv"
    tmp = dest.with_suffix(".csv.tmp")
    arms = ["root", "root_matched", "uniform", "nearest"]
    if not outer_test:
        arms.append("own")
    for d in cfg["spline_dimensions"]:
        arms.extend((f"spline_d{d}", f"affine_d{d}"))
    fields = ["role", "domain", "episode", "dataset", "classes", "support", "query",
              "retained_domains", "nearest_domain", "weights"]
    fields.extend(f"{arm}_{metric}" for arm in arms for metric in ("acc", "loss"))
    summary = {"evaluation": {k: cfg[k] for k in EVALUATION_KEYS}, "domains": {}}
    if not outer_test:
        curve = json.loads((out / "root_curve.json").read_text())
        summary.update({k: curve[k] for k in ("best_step", "best_at_last_validation")})
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for phase in phases:
            for domain in roles[phase]:
                item = evaluate_domain(root, album, cfg, phase, domain, bank, knots, matched,
                                       writer, seed, device, report)
                summary["domains"][domain] = item
                report({"domain": domain, **item["accuracy_pct"]})
    os.replace(tmp, dest)
    save_json(out / f"{label}_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "pilot.json")
    parser.add_argument("--fold", type=int, choices=range(5), default=0)
    parser.add_argument("--shot", type=int, choices=[1, 5])
    parser.add_argument("--seed", type=int, default=93)
    parser.add_argument("--stage", choices=["pilot", "test"], default="pilot")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.shot is not None:
        cfg["shot"] = args.shot
    roles = fold_roles(cfg, args.fold)
    counts = ["query", "inner_steps", "episodes_per_update", "root_updates", "validate_every",
              "validation_episodes", "anchor_updates", "knot_episodes", "evaluation_episodes"]
    if cfg["shot"] not in (1, 5) or min(cfg[k] for k in counts) < 1:
        raise ValueError("Invalid shot, episode count, or adaptation schedule")
    dims = cfg["spline_dimensions"]
    limit = len(roles["source"]) - 2
    if (not isinstance(dims, list) or not dims
            or any(type(d) is not int or not 1 <= d <= limit for d in dims)
            or len(set(dims)) != len(dims)):
        raise ValueError(f"spline_dimensions must list distinct integers from 1 to {limit}")
    name = f"fold{args.fold}_{cfg['shot']}shot_seed{args.seed}"
    out = args.output / "spline_initialization" / name
    outer_test = args.stage == "test"
    if outer_test and not (out / "pilot_summary.json").is_file():
        raise FileNotFoundError(f"Test evaluation needs a completed pilot in {out}")
    out.mkdir(parents=True, exist_ok=True)
    check_protocol(out, cfg, args.fold, args.seed, roles)
    if outer_test and not (out / "root_matched.pt").exists():
        raise FileNotFoundError("Run the updated pilot once to build root_matched.pt before outer testing")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.stage} data from {args.data} | {name} | device={device} | output={out}", flush=True)
    album = Album(args.data, cfg, roles, outer_test)
    print("Data loaded", flush=True)
    save_json(out / ("test_classes.json" if outer_test else "pilot_classes.json"), album.classes, match=True)
    root = new_encoder(device)
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="ag-meta-6-spline-initialization", name=name + "_" + args.stage,
                         config={"roles": roles, "seed": args.seed, **cfg})

    def report(metrics):
        print(metrics, flush=True)
        if run is not None:
            run.log(metrics)

    try:
        if outer_test:
            root.load_state_dict(torch.load(out / "root.pt", map_location=device, weights_only=True)["model"])
        else:
            train_root(root, cfg, roles, album, out, args.seed, device, report)
            build_matched_root(root, album, cfg, roles["source"], out, args.seed, device, report)
            build_bank(root, album, cfg, roles["source"], out, args.seed, device, report)
        root.eval()
        summary = evaluate(root, album, cfg, roles, out, args.seed, device, outer_test, report)
        if run is not None:
            differences = wandb.Table(columns=["role", "domain", "comparison", "mean_pp", "ci95_low_pp", "ci95_high_pp"])
            accuracies = wandb.Table(columns=["role", "domain", "arm", "accuracy_pct"])
            for domain, item in summary["domains"].items():
                for arm, accuracy in item["accuracy_pct"].items():
                    accuracies.add_data(item["role"], domain, arm, accuracy)
                for key, value in item.items():
                    if "_minus_" in key:
                        differences.add_data(item["role"], domain, key, value["mean_pp"], *value["ci95_pp"])
            run.log({"evaluation/arm_accuracies": accuracies, "evaluation/paired_differences": differences})
        print(f"Evaluation complete: {out}", flush=True)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
