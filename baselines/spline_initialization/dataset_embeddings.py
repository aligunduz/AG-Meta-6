"""Neutral dataset embeddings for analysis only.

Step 1: train a ProtoNet (ResNet-18, GroupNorm, from scratch) on all classes of all
        datasets, sampling datasets evenly.
Step 2: embed every dataset with the frozen encoder: one vector z per support set,
        averaged over many episodes.

The encoder is a measuring tool for choosing domains; no experiment uses it.
Outputs go to --output (encoder.pt, loss curve, embeddings.npz, CSV tables, PCA plot).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from balanced_run import root_batch
from episodes import Album, stream
from learner import embedding, new_encoder
from protonet_map import train_encoder
from run import save_json, save_state


class AllDatasets:
    """Every dataset is its own group; episodes draw from all of its eligible classes."""

    def __init__(self, folder, cfg, keys):
        lookup = {k: [k] for k in keys}
        self.album = Album(folder, {**cfg, "domains": lookup}, {"source": [], "validation": keys, "test": []})

    def sample(self, key, rng, device):
        return self.album.episode(key, "outer", rng, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shot", type=int, choices=[1, 5], default=5)
    parser.add_argument("--seed", type=int, default=93)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--embed-episodes", type=int, default=100, help="Support sets per dataset")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = args.shot
    domain_of = {key: domain for domain, keys in cfg["domains"].items() for key in keys}
    keys = sorted(domain_of)
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = AllDatasets(args.data, cfg, keys)
    sizes = {k: int(len(data.album.images[k])) for k in keys}
    classes = {k: len(data.album.classes[k]["outer"]) for k in keys}
    print(f"Loaded {len(keys)} datasets, {sum(sizes.values())} images", flush=True)

    torch.manual_seed(args.seed)
    encoder = new_encoder(device)
    path = args.output / "encoder.pt"
    settings = {"datasets": keys, "shot": args.shot, "seed": args.seed, "updates": args.updates,
                "episodes_per_update": cfg["episodes_per_update"], "outer_lr": cfg["outer_lr"]}
    curve = []

    def report(metrics):
        print(metrics, flush=True)
        if "protonet/query_loss" in metrics:
            curve.append([metrics["protonet/update"], metrics["protonet/query_loss"]])

    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(f"{path} was trained with different settings")
        encoder.load_state_dict(saved["model"])
        print("Loaded trained encoder from", path, flush=True)
    else:
        # Each dataset is its own "domain" with all classes for training.
        splits = {k: {"train": [k]} for k in keys}
        train_encoder(encoder, data, cfg, keys, splits, args.updates, args.seed, device, report, root_batch)
        save_state(path, {"model": encoder.state_dict(), "settings": settings})
        save_json(args.output / "loss_curve.json", curve)
    encoder.eval().requires_grad_(False)

    vectors = []
    for i, key in enumerate(keys):
        rng = stream(args.seed, "neutral embedding", key)
        vectors.append(np.stack([embedding(encoder, data.sample(key, rng, device)[0])
                                 for _ in range(args.embed_episodes)]))
        print(f"Embedded {key} ({i + 1}/{len(keys)})", flush=True)
    z = np.stack(vectors)                                   # datasets x episodes x features
    means = z.mean(1)
    spread = np.sqrt(((z - means[:, None]) ** 2).sum(-1).mean(1))
    np.savez_compressed(args.output / "embeddings.npz", z=z, means=means, datasets=np.array(keys),
                        domains=np.array([domain_of[k] for k in keys]))

    centered = means - means.mean(0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    pcs = centered @ axes[:2].T
    explained = singular ** 2 / (singular ** 2).sum()
    table = pd.DataFrame({"dataset": keys, "domain": [domain_of[k] for k in keys],
                          "classes": [classes[k] for k in keys], "images": [sizes[k] for k in keys],
                          "spread": spread.round(4), "pc1": pcs[:, 0].round(4), "pc2": pcs[:, 1].round(4)})
    table.to_csv(args.output / "datasets.csv", index=False)
    distances = np.linalg.norm(means[:, None] - means[None], axis=-1)
    pd.DataFrame(distances, index=keys, columns=keys).round(4).to_csv(args.output / "distances.csv")
    print(f"\nPC1 + PC2 explain {explained[:2].sum():.1%} of the variance of the dataset means")
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(table.sort_values(["domain", "dataset"]).to_string(index=False), flush=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 7))
        for j, domain in enumerate(cfg["domains"]):
            rows = table[table.domain == domain]
            ax.scatter(rows.pc1, rows.pc2, s=60, color=plt.cm.tab10(j), label=domain)
            for _, row in rows.iterrows():
                ax.annotate(row.dataset, (row.pc1, row.pc2), fontsize=8, xytext=(4, 3), textcoords="offset points")
        ax.set_xlabel(f"PC1 ({explained[0]:.0%})")
        ax.set_ylabel(f"PC2 ({explained[1]:.0%})")
        ax.legend(fontsize=8, loc="best")
        ax.set_title("Dataset embedding means (neutral ProtoNet)")
        fig.tight_layout()
        fig.savefig(args.output / "pca_datasets.png", dpi=150)
    except ImportError:
        pass
    print("Saved to", args.output, flush=True)


if __name__ == "__main__":
    main()
