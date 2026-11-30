"""Train on two datasets per source domain and validate on its third dataset."""
import argparse
import csv
import hashlib
import json
import shutil
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from checkpoint_selection import Selection
from episodes import Album, stream
from learner import classify, embedding, new_encoder
from run import evaluate_domain, paired_difference, optimize_episodes, save_json, save_state, train_root


PROTOCOL = "balanced_dataset_holdout_v1"
POOLED = "root_all_anchor_data"


SELECTION_KEYS = ("anchor_validate_every", "pooled_validate_every", "selection_episodes_per_domain")


def protocol_name(cfg):
    if not any(k in cfg for k in SELECTION_KEYS):
        return PROTOCOL
    for k in SELECTION_KEYS:
        if type(cfg.get(k)) is not int or cfg[k] <= 0:
            raise ValueError(f"{k} must be a positive integer when checkpoint selection is enabled")
    return "balanced_dataset_holdout_v2_selected"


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


def root_batch(data, train_keys, seed, step, batch_size, device):
    episodes = []
    for j in range(batch_size):
        pos = (step - 1) * batch_size + j
        cycle, index = divmod(pos, len(train_keys))
        key = stream(seed, "root dataset order", cycle).permutation(train_keys)[index]
        episodes.append(data.sample(str(key), stream(seed, "root episode", pos), device))
    return episodes


def domain_center(encoder, data, cfg, splits, domain, seed, device):
    vectors = []
    for i in range(cfg["knot_episodes"]):
        key = splits[domain]["train"][i % 2]
        support, _, _ = data.sample(key, stream(seed, "knot", domain, i), device)
        vectors.append(embedding(encoder, support))
    return torch.from_numpy(np.mean(vectors, axis=0))


def validation_accuracy(model, data, cfg, splits, domains, seed, device, report, stream_name, count):
    domain_scores = []
    params = dict(model.named_parameters())
    for domain in domains:
        key = splits[domain]["validation"][0]
        rng = stream(seed, stream_name, domain)
        accuracies = []
        for _ in range(count):
            support, query, _ = data.sample(key, rng, device)
            _, accuracy = classify(model, params, support, query, cfg)
            accuracies.append(accuracy)
        domain_scores.append(float(np.mean(accuracies)))
    metric = stream_name.replace(" ", "_")
    report({f"{metric}/{domain}": score for domain, score in zip(domains, domain_scores)})
    return float(np.mean(domain_scores))


def snapshot(model):
    return {name: tensor.detach().to("cpu", copy=True) for name, tensor in model.state_dict().items()}


def train_model_family(root, data, cfg, roles, splits, out, seed, device, report):
    domains = roles["source"]
    batch_size = cfg["episodes_per_update"]
    train_keys = [key for domain in domains for key in splits[domain]["train"]]
    for count in (cfg["validate_every"], cfg["root_updates"]):
        if count * batch_size % len(train_keys):
            raise ValueError("Root validation and final checkpoints must end on a complete training-dataset cycle.")

    def root_step(model, optimizer, step):
        episodes = root_batch(data, train_keys, seed, step, batch_size, device)
        return optimize_episodes(model, optimizer, episodes, cfg)

    def validate(model):
        return validation_accuracy(model, data, cfg, splits, domains, seed, device, report,
                                   "checkpoint validation", cfg["validation_episodes_per_domain"])

    train_root(root, cfg, roles, data, out, seed, device, report, update_step=root_step, validate=validate)
    root.eval()

    for domain in domains:
        path = out / f"anchor_{domain}.pt"
        if path.exists():
            continue
        model = new_encoder(device)
        model.load_state_dict(root.state_dict())
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["outer_lr"])
        selection = None
        if "anchor_validate_every" in cfg:
            selection = Selection(cfg["anchor_validate_every"], cfg["anchor_updates"])
        for step in range(cfg["anchor_updates"]):
            loss = optimize_episodes(model, optimizer, warm_batch(data, cfg, splits, domain, step, seed, device), cfg)
            if step == 0 or (step + 1) % 10 == 0:
                report({"anchor/domain": domain, "anchor/update": step + 1, "anchor/query_loss": loss})
            if selection and selection.due(step + 1):
                score = validation_accuracy(model, data, cfg, splits, [domain], seed, device, report,
                                            "anchor selection", cfg["selection_episodes_per_domain"])
                selection.record(step + 1, score, lambda: snapshot(model))
        knot = domain_center(root, data, cfg, splits, domain, seed, device)
        if selection:
            save_json(out / f"anchor_curve_{domain}.json", selection.curve())
            save_state(path, {**selection.checkpoint(), "knot": knot})
        else:
            save_state(path, {"model": model.state_dict(), "knot": knot})

    train_pooled(root, data, cfg, domains, splits, out, seed, device, report)


def control_name(cfg):
    return f"root_pooled_{cfg['anchor_updates'] * cfg['episodes_per_update']}"


def warm_batch(data, cfg, splits, domain, step, seed, device):
    batch_size = cfg["episodes_per_update"]
    keys = splits[domain]["train"]
    for j in range(batch_size):
        pos = step * batch_size + j
        key = keys[pos % len(keys)]
        yield data.sample(key, stream(seed, "warmup episode", domain, pos), device)


def train_pooled(root, data, cfg, domains, splits, out, seed, device, report, *, prefix_only=False):
    batch_size = cfg["episodes_per_update"]
    path = out / f"{POOLED}.pt"
    control = out / f"{control_name(cfg)}.pt"
    prefix_only = prefix_only or path.exists()
    if control.exists() and prefix_only:
        return
    model = new_encoder(device)
    model.load_state_dict(root.state_dict())
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["outer_lr"])
    selections = {}
    if "anchor_validate_every" in cfg:
        selections[control] = Selection(cfg["anchor_validate_every"], cfg["anchor_updates"])
        if not prefix_only:
            selections[path] = Selection(cfg["pooled_validate_every"], cfg["anchor_updates"] * len(domains))
    completed = 0
    for step in range(cfg["anchor_updates"]):
        for domain in stream(seed, "pooled order", step).permutation(domains).tolist():
            loss = optimize_episodes(model, optimizer, warm_batch(data, cfg, splits, domain, step, seed, device), cfg)
            completed += 1
            if completed == 1 or completed % 10 == 0:
                report({"pooled/update": completed, "pooled/query_loss": loss})
            if selections:
                due = [selection for selection in selections.values() if selection.due(completed)]
                if due:
                    score = validation_accuracy(model, data, cfg, splits, domains, seed, device, report,
                                                "pooled selection", cfg["selection_episodes_per_domain"])
                    for selection in due:
                        selection.record(completed, score, lambda: snapshot(model))
                if prefix_only and completed == cfg["anchor_updates"]:
                    break
            elif completed == cfg["anchor_updates"]:
                save_state(control, {"model": model.state_dict(), "extra_episodes": completed * batch_size})
                if prefix_only:
                    return
        if prefix_only and completed == cfg["anchor_updates"]:
            break
    if selections:
        curve_path = out / "pooled_curve.json"
        curves = json.loads(curve_path.read_text()) if curve_path.exists() else {}
        curves.update({dest.stem: selection.curve() for dest, selection in selections.items()})
        save_json(curve_path, curves)
        for dest, selection in selections.items():
            save_state(dest, {**selection.checkpoint(), "extra_episodes": selection.best_update * batch_size,
                              "max_extra_episodes": selection.limit * batch_size})
    else:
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


def compare_control(model, data, cfg, domains, out, seed, device, phase):
    validation = phase == "dataset_validation"
    control = control_name(cfg)
    references = ["root", "own", POOLED] if validation else ["root", POOLED]
    arms = [*references[:-1], control, POOLED]
    params = dict(model.named_parameters())
    def for_domain(domain):
        def score(support, query):
            return {control: classify(model, params, support, query, cfg)}, {}
        return score

    return compare_saved_episodes(data, cfg, domains, out, seed, device, phase,
                                  {control: references}, arms, for_domain, legacy_control=control)


def compare_saved_episodes(data, cfg, domains, out, seed, device, phase, comparisons,
                           arms, for_domain, progress=None, extra_csv=None, legacy_control=None):
    validation = phase == "dataset_validation"
    rows, results = [], {}
    source = out / f"{phase}_episodes.csv"
    with ExitStack() as files:
        reader = csv.DictReader(files.enter_context(source.open(newline="")))
        extra_reader = None
        if extra_csv is not None:
            extra_name, path = extra_csv
            extra_reader = csv.DictReader(files.enter_context(path.open(newline="")))
        for domain in domains:
            rng = stream(seed, "paired evaluation", phase, domain)
            score_episode = for_domain(domain)
            scores = {arm: [] for arm in arms}
            for index in range(cfg["evaluation_episodes"]):
                row = next(reader, None)
                location = f"{source.name} {domain} episode {index}"
                if row is None or (row["role"], row["domain"], row["episode"]) != (phase, domain, str(index)):
                    raise ValueError(f"Missing or unexpected episode at {location}")
                support, query, meta = data.episode(domain, "diagnostic" if validation else "outer", rng, device)
                for key in ("dataset", "classes", "support", "query"):
                    saved = row[key] if key == "dataset" else json.loads(row[key])
                    if meta[key] != saved:
                        raise ValueError(f"Episode mismatch at {location}: {key}")
                if extra_reader is not None:
                    extra = next(extra_reader, None)
                    keys = ("role", "domain", "episode", "dataset", "classes", "support", "query")
                    if extra is None or any(extra[k] != row[k] for k in keys):
                        raise ValueError(f"Pooled-control episode mismatch at {location}")
                    for metric in ("acc", "loss"):
                        key = f"{extra_name}_{metric}"
                        row[key] = extra[key]
                measured, details = score_episode(support, query)
                for arm, (loss, accuracy) in measured.items():
                    row[f"{arm}_acc"], row[f"{arm}_loss"] = accuracy, loss.item()
                record = {k: row[k] for k in ("role", "domain", "episode", "dataset", "classes", "support", "query")}
                for arm in arms:
                    for metric in ("acc", "loss"):
                        key = f"{arm}_{metric}"
                        record[key] = float(row[key])
                        if not np.isfinite(record[key]):
                            raise ValueError(f"Non-finite {key} at {location}")
                    scores[arm].append(record[f"{arm}_acc"])
                record.update(details)
                rows.append(record)
                if progress and (index == 0 or (index + 1) % 10 == 0 or index + 1 == cfg["evaluation_episodes"]):
                    progress({"phase": phase, "domain": domain, "episodes_done": index + 1,
                              "episodes_total": cfg["evaluation_episodes"]})
            results[domain] = {
                "accuracy_pct": {arm: float(np.mean(values)) for arm, values in scores.items()},
                "paired_difference_pp": {
                    (ref if legacy_control else f"{arm}_minus_{ref}"): paired_difference(
                        scores[arm], scores[ref], stream(seed, "bootstrap", domain, arm, ref))
                    for arm, references in comparisons.items() for ref in references},
            }
        if extra_reader is not None and next(extra_reader, None) is not None:
            raise ValueError(f"Unexpected extra episodes in {extra_csv[1]}")
        if next(reader, None) is not None:
            raise ValueError(f"Unexpected extra episodes in {source}")
    macro = {arm: float(np.mean([item["accuracy_pct"][arm] for item in results.values()])) for arm in arms}
    return rows, {"domains": results, "macro_accuracy_pct": macro, "verified_episodes": len(rows)}


def run_control(root, folder, cfg, roles, splits, out, seed, device, report):
    control = control_name(cfg)
    source_data = DatasetEpisodes(folder, cfg, splits, test=False)
    root.load_state_dict(torch.load(out / "root.pt", map_location=device, weights_only=True)["model"])
    train_pooled(root, source_data, cfg, roles["source"], splits, out, seed, device, report, prefix_only=True)
    state = torch.load(out / f"{control}.pt", map_location="cpu", weights_only=True)
    expected = cfg["anchor_updates"] * cfg["episodes_per_update"]
    if "anchor_validate_every" in cfg:
        update = state["selected_update"]
        valid = (state["max_extra_episodes"] == expected and type(update) is int
                 and 1 <= update <= cfg["anchor_updates"]
                 and state["extra_episodes"] == update * cfg["episodes_per_update"])
    else:
        valid = state["extra_episodes"] == expected
    if not valid:
        raise ValueError(f"Incorrect episode budget in {control}.pt")
    root.load_state_dict(state["model"])
    del state
    root.eval()
    comparisons = {}
    comparisons["dataset_validation"] = compare_control(
        root, source_data, cfg, roles["source"], out, seed, device, "dataset_validation")
    del source_data
    test_data = DatasetEpisodes(folder, cfg, splits, test=True)
    comparisons["test"] = compare_control(root, test_data, cfg, roles["test"], out, seed, device, "test")

    save_comparisons(out / control, comparisons, control, report)


def save_comparisons(dest, comparisons, control, report):
    dest.mkdir(exist_ok=True)
    for phase, (rows, summary) in comparisons.items():
        path = dest / f"{phase}_episodes.csv"
        temp = path.with_suffix(".csv.tmp")
        with temp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, path)
        save_json(dest / f"{phase}_summary.json", summary)
        for domain, item in summary["domains"].items():
            metrics = {f"{phase}/{domain}/{arm}": score for arm, score in item["accuracy_pct"].items()}
            for ref, diff in item["paired_difference_pp"].items():
                name = f"{control}_minus_{ref}" if control else ref
                metrics[f"{phase}/{domain}/{name}_pp"] = diff["mean_pp"]
            report(metrics)
        report({f"{phase}/macro/{arm}": score for arm, score in summary["macro_accuracy_pct"].items()})


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_protocol(out, manifest, source):
    path = out / "protocol.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    provenance = previous.get("reused_root")
    if source is None and provenance:
        manifest["reused_root"] = provenance
        if not all((out / name).is_file() for name in ("root.pt", "root_curve.json")):
            source = Path(provenance["source"])
    if source is None:
        save_json(path, manifest, match=True)
        return

    source = source.resolve()
    original = json.loads((source / "protocol.json").read_text())
    if original["protocol"] != PROTOCOL or any(original[k] != manifest[k]
            for k in ("fold", "seed", "roles", "datasets_by_domain")):
        raise ValueError(f"Incompatible v1 root protocol in {source}")
    ignored = {"evaluation_episodes", "spline_dimensions", *SELECTION_KEYS}
    def training_config(config):
        return {k: v for k, v in config.items() if k not in ignored}
    if training_config(original["config"]) != training_config(manifest["config"]):
        raise ValueError(f"Training configuration differs from {source}")

    root_path = source / "root.pt"
    curve = json.loads((source / "root_curve.json").read_text())
    if torch.load(root_path, map_location="cpu", weights_only=True)["step"] != curve["best_step"]:
        raise ValueError(f"root.pt step differs from root_curve.json best_step in {source}")
    fingerprint = sha256(root_path)
    manifest["reused_root"] = {"source": str(source), "sha256": fingerprint}
    for name in ("root.pt", "root_curve.json"):
        dest = out / name
        if dest.exists() and sha256(dest) != sha256(source / name):
            raise ValueError(f"Existing destination differs from reused root: {dest}")
    save_json(path, manifest, match=True)
    for name in ("root.pt", "root_curve.json"):
        dest = out / name
        if not dest.exists():
            temp = dest.with_suffix(".copy.tmp")
            shutil.copyfile(source / name, temp)
            os.replace(temp, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("balanced.json"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fold", type=int, choices=range(10), default=0)
    parser.add_argument("--shot", type=int, choices=[1, 5], default=5)
    parser.add_argument("--seed", type=int, default=93)
    parser.add_argument("--stage", choices=["train", "test", "pooled_control"], default="train")
    parser.add_argument("--spline-encoder", choices=["root", "protonet"], default="root")
    parser.add_argument("--reuse-root", type=Path, help="Reuse a matching v1 run for v2 baseline training")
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
    protocol = protocol_name(cfg)
    out = args.output / protocol / name
    if args.reuse_root and (protocol == PROTOCOL or args.stage != "train" or args.spline_encoder != "root"):
        parser.error("--reuse-root requires v2 train with the root spline encoder")
    proto = args.spline_encoder == "protonet" and args.stage != "pooled_control"
    if proto:
        from protonet_map import PREFIX, check_inputs, prepare_map, domain_scorer, map_methods
        check_inputs(out, roles["source"], test)
    if test and not proto and not (out / "dataset_validation_summary.json").exists():
        raise FileNotFoundError(f"Complete the training and validation stage first: {out}")
    if args.stage == "pooled_control":
        for filename in ("protocol.json", "root.pt", "dataset_validation_episodes.csv", "test_episodes.csv"):
            if not (out / filename).is_file():
                raise FileNotFoundError(out / filename)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"protocol": protocol, "config": cfg, "roles": roles, "datasets_by_domain": splits,
                "fold": args.fold, "seed": args.seed}
    prepare_protocol(out, manifest, args.reuse_root)
    print(json.dumps(splits, indent=2), flush=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = new_encoder(device)
    run = None
    if args.wandb:
        import wandb
        variant = "_protonet_map" if proto else ""
        extra_config = {"spline_encoder": "protonet", "phase": args.stage} if proto else {}
        run = wandb.init(project="ag-meta-6-spline-initialization", name=f"{protocol}_{name}{variant}_{args.stage}",
                         config={"protocol": protocol, "seed": args.seed, "fold": args.fold, "split": splits, **cfg, **extra_config})

    def report(metrics):
        print(metrics, flush=True)
        if run is not None:
            run.log(metrics)

    try:
        if args.stage == "pooled_control":
            run_control(root, args.data, cfg, roles, splits, out, args.seed, device, report)
            return
        data = DatasetEpisodes(args.data, cfg, splits, test)
        if proto:
            encoder, centers = prepare_map(root, data, cfg, roles["source"], splits, out, args.seed,
                                          device, test, report, root_batch, domain_center)
            phase = "test" if test else "dataset_validation"
            domains = roles["test"] if test else roles["source"]
            scorer = domain_scorer(root.eval(), encoder, centers, out, device, cfg)
            methods = map_methods(cfg)
            shared = ["root", "uniform"]
            if not test:
                shared.append("own")
            budget_control = control_name(cfg)
            control_csv = out / budget_control / f"{phase}_episodes.csv"
            extra_csv = None
            if control_csv.is_file():
                shared.append(budget_control)
                extra_csv = (budget_control, control_csv)
            shared.append(POOLED)
            comparisons = {PREFIX + method: [method, *shared] for method in methods}
            arms = [*shared, *methods, *comparisons]
            comparison = compare_saved_episodes(data, cfg, domains, out, args.seed, device, phase,
                                                comparisons, arms, scorer, progress=report, extra_csv=extra_csv)
            save_comparisons(out / "protonet_map", {phase: comparison}, None, report)
            return
        save_json(out / f"{args.stage}_classes.json", data.album.classes, match=True)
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
            if protocol != PROTOCOL:
                anchors = {d: json.loads((out / f"anchor_curve_{d}.json").read_text())["best_update"]
                           for d in roles["source"]}
                pooled = {name: curve["best_update"] for name, curve in
                          json.loads((out / "pooled_curve.json").read_text()).items()}
                batch = cfg["episodes_per_update"]
                budgets.update(anchor_selected_updates=anchors, pooled_selected_updates=pooled,
                               own_episodes_each={d: total + u * batch for d, u in anchors.items()},
                               pooled_root_episodes=total + pooled[POOLED] * batch,
                               control_root_episodes=total + pooled[control_name(cfg)] * batch)
            save_json(out / "episode_budget.json", budgets)
            report(budgets)
        evaluate(root.eval(), data, cfg, roles, out, args.seed, device, test, report)
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
