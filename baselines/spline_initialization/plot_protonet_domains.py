"""Project all Meta-Album datasets with a saved balanced-run ProtoNet encoder."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch

from balanced_run import make_split
from episodes import Album, stream
from learner import Affine, embedding, new_encoder


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox


def collect_embeddings(data_path, manifest, encoder, count, device):
    config = manifest["config"]
    seed = manifest["seed"]
    _, splits = make_split(config, manifest["fold"])
    if splits != manifest["datasets_by_domain"]:
        raise ValueError("The run's dataset splits do not match its configuration.")

    groups = []
    for domain, partitions in splits.items():
        for partition, datasets in partitions.items():
            for dataset in datasets:
                album = Album(data_path, {**config, "domains": {dataset: [dataset]}},
                              {"source": [], "validation": [dataset], "test": []})
                rng = stream(seed, "protonet domain plot", dataset)
                vectors = []
                for _ in range(count):
                    support, _, _ = album.episode(dataset, "outer", rng, "cpu")
                    vectors.append(embedding(encoder, support.to(device)))
                del album
                groups.append((domain, partition, dataset, np.stack(vectors)))
                print(f"Embedded {domain}/{dataset} ({partition}): {count} episodes", flush=True)
    return groups


def label_datasets(ax, rows, colors, renderer):
    points = ax.transData.transform([(row["pc1"], row["pc2"]) for row in rows])
    occupied = [Bbox.from_bounds(x - 5, y - 5, 10, 10) for x, y in points]
    directions = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    offsets = [(distance * dx, distance * dy) for distance in (6, 12, 20, 30, 42)
               for dx, dy in directions]
    for row in rows:
        point = (row["pc1"], row["pc2"])
        color = colors[row["domain"]]
        label = ax.annotate(row["dataset"], point, textcoords="offset points", xytext=offsets[0],
                            fontsize=8, color=color, fontweight="bold", zorder=6)
        label.set_in_layout(False)
        for dx, dy in offsets:
            label.set_position((dx, dy))
            label.set_horizontalalignment("left" if dx > 0 else "right")
            label.set_verticalalignment("bottom" if dy > 0 else "top")
            box = label.get_window_extent(renderer).padded(2)
            if (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)
                    and not any(box.overlaps(other) for other in occupied)):
                break
        occupied.append(box)
        if abs(dx) >= 12:
            leader = ax.annotate("", point, xytext=(dx, dy), textcoords="offset points", zorder=5,
                                 arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})
            leader.set_in_layout(False)


def save_plane(output, groups, centers, fold, count):
    domains = list(dict.fromkeys(group[0] for group in groups))
    source_domains = list(centers)
    knots = np.stack([centers[domain].numpy() for domain in source_domains])
    plane = Affine(knots, 2)
    colors = dict(zip(domains, plt.get_cmap("tab10").colors))
    markers = {"train": "o", "validation": "^", "test": "s"}
    fig, (source_ax, target_ax) = plt.subplots(1, 2, figsize=(16, 8), sharex=True, sharey=True,
                                              layout="constrained")
    rows = []

    for domain, partition, dataset, vectors in groups:
        projected = plane.project(vectors)
        centroid = vectors.mean(axis=0)
        x, y = plane.project(centroid)[0]
        distances = np.linalg.norm(knots - centroid, axis=1)
        other = min((i for i, name in enumerate(source_domains) if name != domain),
                    key=lambda i: distances[i])
        own = distances[source_domains.index(domain)] if domain in centers else ""
        rows.append({"domain": domain, "split": partition, "dataset": dataset, "episodes": count,
                     "pc1": x, "pc2": y, "own_source_knot_distance": own,
                     "nearest_other_source_domain": source_domains[other],
                     "nearest_other_source_knot_distance": distances[other]})
        ax = target_ax if partition == "test" else source_ax
        color = colors[domain]
        ax.scatter(*projected.T, s=8, alpha=0.11, color=color, linewidths=0)
        ax.scatter(x, y, s=62, marker=markers[partition], color=color,
                   edgecolor="white", linewidth=0.8, zorder=3)

    for domain, (x, y) in zip(source_domains, plane.points):
        source_ax.scatter(x, y, s=125, marker="X", color=colors[domain],
                          edgecolor="black", linewidth=0.7, zorder=4)
        target_ax.scatter(x, y, s=65, marker="x", color="0.56", linewidth=0.9, zorder=2)
    target_domains = [domain for domain in domains if domain not in centers]
    for domain in target_domains:
        centroids = np.array([[row["pc1"], row["pc2"]] for row in rows if row["domain"] == domain])
        x, y = centroids.mean(axis=0)
        target_ax.scatter(x, y, s=90, marker="D", facecolor="none", edgecolor=colors[domain],
                          linewidth=1.5, zorder=4)

    source_rows = [row for row in rows if row["split"] != "test"]
    target_rows = [row for row in rows if row["split"] == "test"]
    variance = (plane.points ** 2).sum(axis=0) / ((knots - plane.mean) ** 2).sum()
    fig.suptitle(f"ProtoNet support embeddings | Fold {fold}", fontsize=17)
    source_ax.set_title(f"Source domains | {len(source_rows)} datasets")
    target_ax.set_title(f"Unseen target domains | {len(target_rows)} datasets")
    source_ax.set_ylabel(f"PC2 ({variance[1]:.1%} of source-knot variance)")
    for ax in (source_ax, target_ax):
        ax.set_xlabel(f"PC1 ({variance[0]:.1%} of source-knot variance)")
        ax.set_aspect("equal", adjustable="box")
        ax.margins(0.10)
        ax.grid(alpha=0.18)

    source_keys = [("o", "Training dataset"), ("^", "Held-out validation dataset"),
                   ("X", "Source domain knot")]
    target_keys = [("s", "Test dataset"), ("D", "Test domain center"), ("x", "Source domain knot")]
    for ax, panel_domains, keys in [(source_ax, source_domains, source_keys),
                                     (target_ax, target_domains, target_keys)]:
        handles = [Line2D([], [], marker="o", color=colors[domain], linestyle="none",
                          label=domain.replace("_", " ")) for domain in panel_domains]
        handles.extend(Line2D([], [], marker=marker, color="0.35", linestyle="none", label=label,
                              markerfacecolor="none" if marker == "D" else "0.35")
                       for marker, label in keys)
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
                  ncol=3, frameon=False, fontsize=8)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    label_datasets(source_ax, source_rows, colors, renderer)
    label_datasets(target_ax, target_rows, colors, renderer)

    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "protonet_dataset_plane.png", dpi=200)
    plt.close(fig)
    with (output / "protonet_dataset_centroids.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Folder containing album_128 pickles")
    parser.add_argument("--run", required=True, type=Path, help="Existing fold folder with protocol.json")
    parser.add_argument("--output", required=True, type=Path, help="Folder for the plot and CSV")
    parser.add_argument("--episodes-per-dataset", default=100, type=int)
    args = parser.parse_args()
    if args.episodes_per_dataset <= 0:
        parser.error("--episodes-per-dataset must be positive")

    manifest = json.loads((args.run / "protocol.json").read_text())
    checkpoint = torch.load(args.run / "protonet_map" / "encoder.pt", map_location="cpu", weights_only=True)
    if checkpoint["metadata"]["protocol"] != manifest:
        raise ValueError("The ProtoNet checkpoint belongs to a different run protocol.")
    source_domains = manifest["roles"]["source"]
    if set(checkpoint["centers"]) != set(source_domains):
        raise ValueError("The saved ProtoNet knots do not match the source domains.")
    centers = {domain: checkpoint["centers"][domain] for domain in source_domains}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = new_encoder(device).eval().requires_grad_(False)
    encoder.load_state_dict(checkpoint["model"])
    del checkpoint
    groups = collect_embeddings(args.data, manifest, encoder, args.episodes_per_dataset, device)
    save_plane(args.output, groups, centers, manifest["fold"], args.episodes_per_dataset)
    print(f"Saved ProtoNet dataset plane and centroid distances in {args.output}", flush=True)


if __name__ == "__main__":
    main()
