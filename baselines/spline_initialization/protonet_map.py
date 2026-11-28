"""A frozen ProtoNet coordinate map for the original balanced specialist bank."""
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F

from learner import Affine, Spline, classify, embedding, mix, new_encoder
from run import save_state


PREFIX = "protonet_map_"


def check_inputs(out, domains, test):
    requirements = {
        "train with spline encoder root": ["protocol.json", "root.pt", "root_curve.json",
                                           *(f"anchor_{d}.pt" for d in domains)],
    }
    if test:
        requirements["test with spline encoder root"] = ["test_episodes.csv"]
        requirements["train with spline encoder protonet"] = ["protonet_map/encoder.pt"]
    else:
        requirements["train with spline encoder root"].append("dataset_validation_episodes.csv")
    missing = [f"{out / name} (created by {stage})" for stage, names in requirements.items()
               for name in names if not (out / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing prerequisites:\n" + "\n".join(missing))


def train_encoder(encoder, data, cfg, domains, splits, updates, seed, device, report, root_batch):
    batch_size = cfg["episodes_per_update"]
    train_keys = [key for domain in domains for key in splits[domain]["train"]]
    optimizer = torch.optim.Adam(encoder.parameters(), lr=cfg["outer_lr"])
    targets = torch.arange(5, device=device).repeat_interleave(cfg["query"])
    encoder.train()
    for step in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for support, query, _ in root_batch(data, train_keys, seed, step, batch_size, device):
            prototypes = encoder(support).reshape(5, cfg["shot"], -1).mean(1)
            logits = -(encoder(query)[:, None, :] - prototypes[None, :, :]).square().sum(-1)
            loss = F.cross_entropy(logits, targets)
            (loss / batch_size).backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(encoder.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 10 == 0 or step == updates:
            report({"protonet/update": step, "protonet/updates_total": updates,
                    "protonet/query_loss": total / batch_size})


def prepare_map(root, data, cfg, domains, splits, out, seed, device, test, report, root_batch, domain_center):
    updates = json.loads((out / "root_curve.json").read_text())["best_step"]
    selected = torch.load(out / "root.pt", map_location="cpu", weights_only=True)
    if type(updates) is not int or not 1 <= updates <= cfg["root_updates"] or selected["step"] != updates:
        raise ValueError("root_curve.json best_step must match the selected root.pt update")
    root.load_state_dict(selected["model"])
    del selected
    # Bind the cached map to the saved protocol, selected root, and specialist bank.
    fingerprints = {}
    for name in ["root.pt", *(f"anchor_{d}.pt" for d in domains)]:
        digest = hashlib.sha256()
        with (out / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        fingerprints[name] = digest.hexdigest()
    metadata = {"version": 1, "protocol": json.loads((out / "protocol.json").read_text()),
                "best_step": updates, "training_episodes": updates * cfg["episodes_per_update"],
                "baseline_sha256": fingerprints}
    path = out / "protonet_map" / "encoder.pt"
    torch.manual_seed(seed)
    encoder = new_encoder(device)
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["metadata"] != metadata or set(saved["centers"]) != set(domains):
            raise ValueError(f"ProtoNet map does not match this run: {path}")
        encoder.load_state_dict(saved["model"])
        centers = saved["centers"]
        print(f"Loaded frozen ProtoNet map from {path}", flush=True)
    else:
        if test:
            raise FileNotFoundError(f"{path} is created by train with spline encoder protonet")
        train_encoder(encoder, data, cfg, domains, splits, updates, seed, device, report, root_batch)
        encoder.eval().requires_grad_(False)
        centers = {}
        for domain in domains:
            centers[domain] = domain_center(encoder, data, cfg, splits, domain, seed, device)
            report({"protonet/center": domain, "protonet/knot_episodes": cfg["knot_episodes"]})
        path.parent.mkdir(exist_ok=True)
        save_state(path, {"model": encoder.state_dict(), "centers": centers, "metadata": metadata})
    return encoder.eval().requires_grad_(False), centers


def map_methods(cfg):
    methods = ["nearest"]
    for dim in cfg["spline_dimensions"]:
        methods.extend((f"spline_d{dim}", f"affine_d{dim}"))
    return methods


def domain_scorer(root, encoder, centers, out, device, cfg):
    bank = {d: torch.load(out / f"anchor_{d}.pt", map_location=device, weights_only=True)["model"]
            for d in centers}

    def for_domain(domain):
        retained = [d for d in centers if d != domain]
        coordinates = np.stack([centers[d].numpy() for d in retained])
        fits = {}
        for dim in cfg["spline_dimensions"]:
            fits[f"spline_d{dim}"] = Spline(coordinates, dim)
            fits[f"affine_d{dim}"] = Affine(coordinates, dim)

        def score(support, query):
            position = embedding(encoder, support)
            nearest = retained[np.linalg.norm(coordinates - position, axis=1).argmin()]
            measurements = {PREFIX + "nearest": classify(root, bank[nearest], support, query, cfg)}
            weights = {}
            for method, fit in fits.items():
                coeff = fit.weights(position)[0]
                weights[method] = coeff.tolist()
                measurements[PREFIX + method] = classify(
                    root, mix(bank, retained, coeff), support, query, cfg)
            details = {"retained_domains": json.dumps(retained), "nearest_domain": nearest,
                       "weights": json.dumps(weights)}
            return measurements, details

        return score

    return for_domain
