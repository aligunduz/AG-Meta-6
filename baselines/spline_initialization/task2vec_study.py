"""Task2Vec on the root of an unseen_study.py run: one Fisher embedding per dataset (analysis only).

ProtoNet-based Task2Vec variant (after Achille et al., ICCV 2019). The probe is the study's root, frozen. For an
episode (5-way, support + query images of the dataset's TRAIN classes), the predictive distribution is the
root's ProtoNet softmax over the query images, with prototypes from the support images:

    F_i = E_x E_{y ~ p(y|x)} [ (d log p(y|x) / d theta_i)^2 ]

Monte Carlo estimate: per episode, --mc-samples label draws y ~ p(y|x) for all queries, one backward pass of
sum_x log p(y|x) each. The squared gradient divided by the number of queries is unbiased for the per-query Fisher
(cross terms between queries have zero mean, because every y is drawn from the model). F is then averaged over the
weights of each conv filter (output channel): one value per filter, ~4,800 for this ResNet-18. Only conv weights
are used, so filter j of the embedding is output channel j of a conv weight tensor of the root (see the layout).

Episodes: repeat 0 is the dataset's support stream of unseen_study.py / learned_init.py, so its first N episodes are
exactly the N support episodes. Repeats 1.. are independent draws from the same train classes, to measure how
repeatable the embedding is. Every dataset gets max(N) episodes per repeat; any N is the mean over the first N.
From the same episodes two frozen-mean embeddings are kept: frozen_mean = mean root feature of the support images
(the embedding unseen_study.py and learned_init.py use) and frozen_mean_all = mean over all images of the episode
(support + query), i.e. the same images Fisher sees, for a comparison at equal image budget. The root has seen the train classes of the 16 training
datasets; for the val and test datasets it has not.

Outputs, in <study>/task2vec[_<tag>]/ (resumable per dataset):
  parts/<dataset>.npz        fisher [R, Nmax, filters], frozen_mean and frozen_mean_all [R, Nmax, 512],
                             accuracy [R, Nmax] (per episode)
  task2vec.npz               all datasets stacked (same arrays with a leading dataset axis), roles, filter layout
  repeatability.csv          per dataset, N and descriptor:
                               within    mean distance between repeats of the dataset
                               between   mean distance to the other datasets (across repeats)
                               ratio     within / between (lower = more repeatable relative to dataset differences)
                               rank      mean Spearman correlation (tie-aware), between repeats, of the dataset's
                                         distances to all other datasets (does it rank its neighbors the same way?);
                                         undefined (NaN) for a constant distance profile
  distances_<descriptor>_N<n>.csv   30 x 30 distances from repeat 0 (the deployment episodes)
Distances: Task2Vec's for Fisher (cosine of a/(a+b) and b/(a+b)); centered cosine for both frozen means (centered
on the mean over datasets, as in unseen_study.py's split rules).
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from episodes import Album, stream
from learner import new_encoder
from run import save_json
from specialist_study import log, protonet_logits


def task2vec_distances(a, b, eps=1e-12):
    """Task2Vec distance between every row of a and every row of b."""
    a, b = a[:, None, :], b[None, :, :]
    s = a + b + eps
    a, b = a / s, b / s
    return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + eps)


def centered_cosine_distances(a, b, eps=1e-12):
    """Cosine distance after centering each set on its own mean over datasets."""
    a, b = a - a.mean(0), b - b.mean(0)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + eps)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + eps)
    return 1 - a @ b.T


def spearman(x, y):
    """Spearman correlation with average ranks for ties; NaN when either profile is constant."""
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


DESCRIPTORS = {"fisher": task2vec_distances, "frozen_mean": centered_cosine_distances,
               "frozen_mean_all": centered_cosine_distances}
ARRAYS = ("fisher", "frozen_mean", "frozen_mean_all", "accuracy")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--root", type=Path, default=None,
                        help="Probe weights (.pt with a 'model' key); default: the study's root.pt")
    parser.add_argument("--tag", default="", help="Folder suffix, e.g. for another probe or settings")
    parser.add_argument("--repeats", type=int, default=3, help="Independent episode draws R (repeat 0 = support stream)")
    parser.add_argument("--mc-samples", type=int, default=4, help="Label draws per episode")
    args = parser.parse_args()
    if args.repeats < 2:
        raise ValueError("--repeats must be at least 2 to measure repeatability")
    if args.mc_samples < 1:
        raise ValueError("--mc-samples must be at least 1")

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    seed, Ns = settings["seed"], [int(x) for x in settings["support_episodes"].split(",")]
    n_max = max(Ns)
    role = {k: r for r in ("train", "val", "test") for k in split[r]}
    out = study / ("task2vec" + (f"_{args.tag}" if args.tag else ""))
    (out / "parts").mkdir(parents=True, exist_ok=True)
    root_path = args.root or study / "root.pt"
    save_json(out / "settings.json", {"root": "study root.pt" if args.root is None else str(args.root),
                                      "repeats": args.repeats, "mc_samples": args.mc_samples,
                                      "episodes": n_max, "seed": seed, "shot": settings["shot"],
                                      "query": settings["query"]}, match=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}: "
                         "the episodes would not match the study's")
    keys = sorted(k for group in cfg["domains"].values() for k in group)
    if set(keys) != set(role):
        raise ValueError("The study's split must cover exactly the config's datasets")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]

    net = new_encoder(device)
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
    if args.root is not None:  # same handling as unseen_study.py --start-root (incl. learned_init's continued root)
        saved = torch.load(args.root, map_location=device, weights_only=True)
        state = saved.get("model", saved)
        if all(k.startswith("w.") for k in state):  # learned_init.py ContinuedRoot: w.<i> in the root's key order
            order = list(root)
            if len(state) != len(order):
                raise ValueError(f"{args.root}: {len(state)} tensors, the root has {len(order)}")
            state = {order[int(k[2:])]: v for k, v in state.items()}
        if set(state) != set(root) or any(state[k].shape != root[k].shape for k in root):
            raise ValueError(f"{args.root} does not match the root's weights")
        root = state
    net.load_state_dict(root)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(p.dim() == 4)
    conv = [(n, p) for n, p in net.named_parameters() if p.dim() == 4]
    sizes = [p.shape[0] for _, p in conv]
    offsets = np.cumsum([0] + sizes[:-1]).tolist()
    n_filters = sum(sizes)
    true = torch.arange(5, device=device).repeat_interleave(cfg["query"])
    n_support = 5 * cfg["shot"]
    with torch.no_grad():
        feature_dim = net(torch.zeros(1, 3, 128, 128, device=device)).shape[1]
    log(f"Probe {root_path}: {len(conv)} conv layers, {n_filters} filters; {n_max} episodes x {args.repeats} repeats")

    def episode_stats(s, q, gen):
        features = net(torch.cat([s, q]))
        logits = protonet_logits(features, cfg)
        log_p = F.log_softmax(logits, 1)
        probs = log_p.detach().exp()
        fisher = [torch.zeros(size, device=device) for size in sizes]
        for m in range(args.mc_samples):
            y = torch.multinomial(probs, 1, generator=gen)
            score = log_p.gather(1, y).sum()
            grads = torch.autograd.grad(score, [p for _, p in conv], retain_graph=m < args.mc_samples - 1)
            for f, g in zip(fisher, grads):
                f += g.square().mean(dim=(1, 2, 3))
        fisher = torch.cat(fisher) / (args.mc_samples * len(q))
        accuracy = (logits.detach().argmax(1) == true).float().mean().item() * 100
        features = features.detach()
        return (fisher.cpu().numpy(), features[:n_support].mean(0).cpu().numpy(), features.mean(0).cpu().numpy(),
                accuracy)

    def episodes(key, r):  # repeat 0: identical to unseen_study.py's support(key, n)
        rng = stream(seed, "support", key) if r == 0 else stream(seed, "task2vec repeat", key, r)
        return (album.episode(key, "train", rng, device) for _ in range(n_max))

    parts = {}
    for i, key in enumerate(keys):
        path = out / "parts" / f"{key}.npz"
        if not path.is_file():
            fisher = np.zeros((args.repeats, n_max, n_filters), np.float32)
            mean = np.zeros((args.repeats, n_max, feature_dim), np.float32)
            mean_all = np.zeros((args.repeats, n_max, feature_dim), np.float32)
            accuracy = np.zeros((args.repeats, n_max), np.float32)
            for r in range(args.repeats):
                gen = torch.Generator(device=device)
                gen.manual_seed(int(stream(seed, "task2vec labels", key, r).integers(2 ** 62)))
                for j, (s, q, _) in enumerate(episodes(key, r)):
                    fisher[r, j], mean[r, j], mean_all[r, j], accuracy[r, j] = episode_stats(s, q, gen)
            temp = path.with_name(path.stem + ".tmp.npz")
            np.savez_compressed(temp, fisher=fisher, frozen_mean=mean, frozen_mean_all=mean_all, accuracy=accuracy)
            os.replace(temp, path)
        with np.load(path) as saved:
            parts[key] = {k: saved[k] for k in ARRAYS}
        log(f"{key} ({role[key]}, {i + 1}/{len(keys)}): probe accuracy {parts[key]['accuracy'].mean():.1f}%")

    stacked = {k: np.stack([parts[d][k] for d in keys]) for k in ARRAYS}
    np.savez_compressed(out / "task2vec.npz", **stacked, datasets=np.array(keys),
                        roles=np.array([role[k] for k in keys]), Ns=np.array(Ns),
                        layer_names=np.array([n for n, _ in conv]), layer_offsets=np.array(offsets),
                        layer_sizes=np.array(sizes))

    rows, R, D = [], args.repeats, len(keys)
    for name, distances in DESCRIPTORS.items():
        for n in Ns:
            X = stacked[name][:, :, :n].mean(2)                     # datasets x repeats x dims
            cross = {(r, t): distances(X[:, r], X[:, t]) for r in range(R) for t in range(R) if r != t}
            same = {r: distances(X[:, r], X[:, r]) for r in range(R)}
            pd.DataFrame(same[0], index=keys, columns=keys).round(5).to_csv(out / f"distances_{name}_N{n}.csv")
            for i, key in enumerate(keys):
                others = [j for j in range(D) if j != i]
                within = np.mean([c[i, i] for c in cross.values()])
                between = np.mean([c[i, others].mean() for c in cross.values()])
                rank = np.mean([spearman(same[r][i, others], same[t][i, others])
                                for r in range(R) for t in range(r + 1, R)])
                rows.append({"dataset": key, "role": role[key], "N": n, "descriptor": name,
                             "within": within, "between": between, "ratio": within / between, "rank": rank,
                             "probe_accuracy": float(stacked["accuracy"][i, 0, :n].mean())})
    table = pd.DataFrame(rows)
    table.to_csv(out / "repeatability.csv", index=False)
    summary = table.groupby(["descriptor", "N"]).agg(median_ratio=("ratio", "median"), mean_rank=("rank", "mean"),
                                                     worst_rank=("rank", "min"))
    log("Repeatability (ratio: lower is better; rank: higher is better)\n" + summary.round(3).to_string())
    log("Saved to", out)


if __name__ == "__main__":
    main()
