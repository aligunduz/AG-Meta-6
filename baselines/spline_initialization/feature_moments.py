"""Do the root's feature moments tell which source specialist transfers to a dataset? (analysis only, no training)

Descriptor. The root (frozen; --probe for other weights) is run on a dataset's images. For every normalization layer l
(GroupNorm in this ResNet-18; its input is the output of the conv before it; 20 layers, 4,800 channels in all):

    mu_l    = mean of the conv output over images and spatial positions, per channel          [C_l]
    sigma_l = standard deviation over the same values, per channel                             [C_l]

i.e. the statistics a BatchNorm layer would compute on that data. Distance between source s and target t, per layer
(squared 2-Wasserstein distance between diagonal Gaussians, divided by C_l) and over a part of the network:

    w_l(s, t) = ( ||mu_l^s - mu_l^t||^2 + ||sigma_l^s - sigma_l^t||^2 ) / C_l
    d(s, t)   = mean over the layers l of the part of  w_l(s, t) / median_{s' < s''} w_l(s', s'')

The median runs over pairs of training datasets (source descriptors only), so every layer weighs the same and no
target information enters the scale. Variants: moments_w2 (both terms), moments_mean (mean term only), moments_std
(std term only); parts: all layers, stem+layer1, layer2, layer3, layer4. Controls from the same images and the same
forward pass: frozen_mean (centered cosine distance of the mean final feature, centered on the training datasets'
mean); and fisher (Task2Vec distance) when task2vec_study.py's vectors exist and the targets are the val datasets.

Images.
  source s   train-class images of training dataset s (the classes its specialist trained on), at most --max-images
             (seeded subsample)
  target t   level "deploy": all images (support + query) of the transfer table's own N support episodes of draw r,
             i.e. exactly the images every start was fine-tuned on; level "full": the images of the classes those
             episodes come from (train classes for val targets, val classes for training targets), at most
             --max-images. "full" is a ceiling with many images; "deploy" is what a new dataset offers.
  For training targets, transfer_table.py's support() makes a fresh random stream for every episode, so its N support
  episodes are one episode repeated N times; "deploy" mirrors that exactly.

Test against the transfer table (transfer_table.py output, --table): G_ij = gain of source specialist i + ft on
target j (pp, mean over draws, table_draws.csv). Only starts named like a training dataset are used (no root,
continued root or extra starts); for training targets the own specialist is left out.
  rho        mean over targets of Spearman(-d(i, j), G_ij) over the sources i (within target, so neither the target's
             level nor the table's reference matters); for "deploy" also averaged over the draws
  p          one-sided permutation test on rho: source labels of the distance matrix shuffled (training targets: the
             dataset labels of rows and columns together, as in a Mantel test)
  nearest    G of the source nearest to the target (pp over the table's reference), mean over targets
  knn3       mean G of the 3 nearest sources
  random     mean G over the eligible sources (expected value of a random pick)
  fixed      G of the best fixed source (highest mean G over the targets, chosen in-sample: this favors the control)
  oracle     best G per target (what any choice among these sources could reach here)
  rank       share of the other eligible sources that the nearest one beats (0.5 = chance, 1 = always the best)
Pre-specified primary: moments_w2, all layers, level deploy. Every other row is secondary; with this many rows, a
single small p among them is weak evidence.
Reading: a primary rho near 0 means the moments do not tell which source transfers. rho > 0 together with
nearest - fixed > 0 means choosing by moments beats one start for all datasets. Compare with frozen_mean (and fisher).

Outputs in <study>/feature_moments[_<tag>]/:
  stats/<dataset>_<image set>.npz   mean, std (4,800 each), feature_mean (512), images; layout.json (layers, sizes)
  <table folder>/results.csv        one row per level, descriptor and part
  <table folder>/per_target.csv     per level, descriptor, part, draw and target: nearest source, its G and rank,
                                    the best source, per-target rho
  <table folder>/gains.csv          the G matrix used (sources x targets)
  <table folder>/distances_<level>_<descriptor>_<part>.csv   distances of the primary descriptor and frozen_mean
The statistics are cached per file; the report is rebuilt on every run.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch import nn

from episodes import Album, stream
from learner import new_encoder
from run import save_json
from specialist_study import log
from task2vec_study import task2vec_distances
from transfer_table import load_start

BLOCKS = (("stem+layer1", ("conv1", "bn1", "layer1")), ("layer2", ("layer2",)), ("layer3", ("layer3",)),
          ("layer4", ("layer4",)))
VARIANTS = ("w2", "mean", "std")
PRIMARY = ("deploy", "moments_w2", "all")


class Moments:
    """Per-channel mean and variance of each hooked layer's input, pooled over images and positions (Chan et al.)."""

    def __init__(self, names):
        self.n = dict.fromkeys(names, 0)
        self.mean, self.m2 = {}, {}
        self.feature_sum, self.images = None, 0

    def add(self, name, x):
        nb = x.shape[0] * x.shape[2] * x.shape[3]
        mb = x.mean(dim=(0, 2, 3)).double()
        m2b = x.var(dim=(0, 2, 3), unbiased=False).double() * nb
        n = self.n[name]
        if n == 0:
            self.mean[name], self.m2[name] = mb, m2b
        else:
            delta = mb - self.mean[name]
            total = n + nb
            self.mean[name] = self.mean[name] + delta * (nb / total)
            self.m2[name] = self.m2[name] + m2b + delta.square() * (n * nb / total)
        self.n[name] = n + nb

    def add_features(self, features):
        s = features.double().sum(0)
        self.feature_sum = s if self.feature_sum is None else self.feature_sum + s
        self.images += features.shape[0]

    def result(self, names):
        if self.images == 0:
            raise ValueError("No images")
        return {"mean": torch.cat([self.mean[k] for k in names]).cpu().numpy(),
                "std": torch.cat([(self.m2[k] / self.n[k]).sqrt() for k in names]).cpu().numpy(),
                "feature_mean": (self.feature_sum / self.images).cpu().numpy(),
                "images": np.array(self.images)}


class Probe:
    """Forward hooks on the inputs of every normalization layer of the frozen network."""

    def __init__(self, net):
        self.net, self.names, self.sizes, self.current = net, [], [], None
        for name, module in net.named_modules():
            if isinstance(module, (nn.GroupNorm, nn.BatchNorm2d)):
                self.names.append(name)
                self.sizes.append(int(getattr(module, "num_channels", None) or module.num_features))
                module.register_forward_pre_hook(self._hook(name))

    def _hook(self, name):
        def hook(module, inputs):
            if self.current is not None:
                self.current.add(name, inputs[0].detach().float())
        return hook

    @torch.no_grad()
    def __call__(self, batches):
        self.current = Moments(self.names)
        try:
            for x in batches:
                self.current.add_features(self.net(x))
            return self.current.result(self.names)
        finally:
            self.current = None


def standardize(x):
    """Center and scale the last axis to unit norm (NaN where constant): a dot product is then a correlation."""
    x = x - x.mean(-1, keepdims=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, x / norm, np.nan)


def evaluate(Ds, G, perms, square):
    """rho per draw and target, mean rho and its permutation p. Ds: draws x [rows x targets]; G NaN = not eligible."""
    T = G.shape[1]
    rho = np.full((len(Ds), T), np.nan)
    null, count = np.zeros(len(perms)), 0
    for j in range(T):
        e = np.flatnonzero(np.isfinite(G[:, j]))
        zg = standardize(rankdata(G[e, j]))
        for r, D in enumerate(Ds):
            rho[r, j] = standardize(rankdata(-D[e, j])) @ zg
            Dp = D[perms[:, e], perms[:, [j]]] if square else D[perms[:, e], j]   # perms x eligible sources
            null += standardize(rankdata(-Dp, axis=1)) @ zg
            count += 1
    mean = float(np.mean(rho))
    null /= count
    return rho, mean, float((1 + (null >= mean - 1e-12).sum()) / (1 + len(null)))


def selection(D, G):
    """Per target: the nearest source's G, the 3 nearest, random, best fixed, oracle and the nearest one's rank."""
    T = G.shape[1]
    cols = np.arange(T)
    eligible = np.isfinite(G)
    order = np.argsort(np.where(eligible, D, np.inf), 0, kind="stable")
    near = order[0]
    nearest = G[near, cols]
    knn3 = np.array([G[order[:min(3, eligible[:, j].sum()), j], j].mean() for j in cols])
    score = np.array([G[i, eligible[i]].mean() if eligible[i].any() else -np.inf for i in range(len(G))])
    by_score = np.argsort(-score, kind="stable")
    fixed = np.array([G[next(i for i in by_score if eligible[i, j]), j] for j in cols])
    rank = np.array([(G[eligible[:, j], j] < nearest[j]).sum() / max(1, eligible[:, j].sum() - 1) for j in cols])
    return {"near": near, "nearest": nearest, "knn3": knn3, "random": np.array([G[eligible[:, j], j].mean() for j in cols]),
            "fixed": fixed, "oracle": np.array([G[eligible[:, j], j].max() for j in cols]), "rank": rank}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--table", default="transfer_table", type=Path,
                        help="transfer_table.py output folder (relative to --study or absolute), e.g. transfer_table_train")
    parser.add_argument("--probe", type=Path, default=None,
                        help="Weights to measure with (.pt; learned_init.py's format accepted); default: the study's root")
    parser.add_argument("--tag", default="", help="Suffix of the output folder (use one with --probe)")
    parser.add_argument("--max-images", type=int, default=4000, help="Per dataset and class pool (level full, sources)")
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--task2vec-tag", default="", help="Suffix of task2vec_study.py's folder (fisher control)")
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--permutation-seed", type=int, default=0)
    args = parser.parse_args()

    study = args.study
    table_dir = args.table if args.table.is_absolute() else study / args.table
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    table_set = json.loads((table_dir / "settings.json").read_text())
    seed, n, draws = settings["seed"], int(table_set["n"]), int(table_set["draws"])
    on_train = table_set.get("targets") == "train"
    train_keys = sorted(split["train"])

    # ---------------- the table's gains G ----------------
    gains = pd.read_csv(table_dir / "table_draws.csv", dtype={"draw": str})
    gains = gains[gains.draw == "mean"].pivot(index="start", columns="dataset", values="gain_pp")
    targets = sorted(gains.columns)
    if set(targets) != set(split["train" if on_train else "val"]):
        raise ValueError(f"{table_dir}: targets {targets} do not match the study's {'train' if on_train else 'val'} split")
    sources = sorted(set(gains.index) & set(train_keys))
    if len(sources) < 4:
        raise RuntimeError(f"Only {len(sources)} source specialists in the table: too few to rank")
    rows = targets if on_train else sources        # training targets: square matrix over the 16 datasets (Mantel)
    G = np.full((len(rows), len(targets)), np.nan)
    for a, s in enumerate(rows):
        for b, t in enumerate(targets):
            if s in sources and s != t:
                G[a, b] = gains.loc[s, t]
    reference = "?"
    if (table_dir / "selection.json").is_file():
        reference = json.loads((table_dir / "selection.json").read_text()).get("reference", "?")

    out = study / ("feature_moments" + (f"_{args.tag}" if args.tag else ""))
    stats_dir, res_dir = out / "stats", out / table_dir.name
    stats_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(exist_ok=True)
    save_json(out / "settings.json", {"probe": "study root.pt" if args.probe is None else str(args.probe),
                                      "max_images": args.max_images, "seed": seed, "shot": settings["shot"],
                                      "query": settings["query"]}, match=True)
    pd.DataFrame(G, index=rows, columns=targets).round(4).to_csv(res_dir / "gains.csv")

    # ---------------- data and probe ----------------
    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}")
    keys = sorted(set(train_keys) | set(targets))
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = new_encoder(device)
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
    net.load_state_dict(root if args.probe is None else load_start(args.probe, root, device))
    net.eval()
    probe = Probe(net)
    save_json(stats_dir / "layout.json", {"layers": probe.names, "sizes": probe.sizes}, match=True)
    log(f"Probe: {args.probe or 'study root.pt'}; {len(probe.names)} normalization layers, {sum(probe.sizes)} channels; "
        f"table {table_dir.name} ({'training' if on_train else 'val'} targets, reference {reference}), "
        f"{len(sources)} source specialists, N = {n}, {draws} draws")

    def pool_batches(key, pool):
        idx = np.concatenate([album.indices[key][c] for c in classes[key][pool]])
        if len(idx) > args.max_images:
            idx = stream(seed, "feature moments", key, pool).choice(idx, args.max_images, replace=False)
        idx = np.sort(idx)
        for a in range(0, len(idx), args.batch_size):
            batch = album.images[key][idx[a:a + args.batch_size]]
            yield torch.from_numpy(batch).permute(0, 3, 1, 2).to(device, dtype=torch.float32).div_(255)

    def support_episodes(key, r):  # exactly transfer_table.py's support(key, r)
        if on_train:  # a fresh stream per episode, as in transfer_table.py: N copies of one episode
            return [album.episode(key, "val", stream(seed, "transfer support", key, r), device) for _ in range(n)]
        rng = stream(seed, "support", key) if r == 0 else stream(seed, "task2vec repeat", key, r)
        return [album.episode(key, "train", rng, device) for _ in range(n)]

    def episode_batches(key, r):
        for s, q, _ in support_episodes(key, r):
            yield torch.cat([s, q])

    def cached(name, batches):
        path = stats_dir / f"{name}.npz"
        if not path.is_file():
            stats = probe(batches())
            temp = path.with_name(path.stem + ".tmp.npz")
            np.savez(temp, **stats)
            os.replace(temp, path)
            log(f"Moments of {name}: {int(stats['images'])} images")
        with np.load(path) as saved:
            return {k: saved[k] for k in saved.files}

    pool = "val" if on_train else "train"
    src = {k: cached(f"{k}_train_classes", lambda k=k: pool_batches(k, "train")) for k in train_keys}
    full = {t: cached(f"{t}_{pool}_classes", lambda t=t: pool_batches(t, pool)) for t in targets}
    deploy = {(t, r): cached(f"{t}_support_{'train' if on_train else 'val'}targets_N{n}_draw{r}",
                             lambda t=t, r=r: episode_batches(t, r)) for t in targets for r in range(draws)}

    # ---------------- distances ----------------
    offsets = np.cumsum([0] + probe.sizes[:-1])
    layers = [slice(int(o), int(o + s)) for o, s in zip(offsets, probe.sizes)]
    part_layers = {"all": list(range(len(layers)))}
    for block, prefixes in BLOCKS:
        part_layers[block] = [i for i, name in enumerate(probe.names) if name.split(".")[0] in prefixes]

    def sq(a, b, sl):  # mean over the layer's channels of the squared difference, rows of a x rows of b
        return ((a[:, None, sl] - b[None, :, sl]) ** 2).mean(-1)

    ref_mean = np.stack([src[k]["mean"] for k in train_keys])
    ref_std = np.stack([src[k]["std"] for k in train_keys])
    iu = np.triu_indices(len(train_keys), 1)
    scale = []
    for sl in layers:
        M, V = sq(ref_mean, ref_mean, sl)[iu], sq(ref_std, ref_std, sl)[iu]
        scale.append({"w2": max(np.median(M + V), 1e-12), "mean": max(np.median(M), 1e-12),
                      "std": max(np.median(V), 1e-12)})
    center = np.mean([src[k]["feature_mean"] for k in train_keys], 0)

    def unit(x):
        x = x - center
        return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)

    row_mean = np.stack([src[k]["mean"] for k in rows])
    row_std = np.stack([src[k]["std"] for k in rows])
    row_feat = unit(np.stack([src[k]["feature_mean"] for k in rows]))

    fisher = None
    t2v_path = study / ("task2vec" + (f"_{args.task2vec_tag}" if args.task2vec_tag else "")) / "task2vec.npz"
    if on_train:
        log("fisher control left out: task2vec_study.py's episodes are not the training targets' support episodes")
    elif not t2v_path.is_file():
        log(f"fisher control left out: no {t2v_path}")
    else:
        t2v = np.load(t2v_path)
        names = [str(k) for k in t2v["datasets"]]
        F = t2v["fisher"]                                          # datasets x repeats x episodes x filters
        if F.shape[1] < draws or F.shape[2] < n:
            log(f"fisher control left out: {t2v_path} has {F.shape[1]} repeats x {F.shape[2]} episodes, "
                f"the table needs {draws} x {n}")
        else:
            probe_t2v = json.loads((t2v_path.parent / "settings.json").read_text()).get("root", "?")
            log(f"fisher control from {t2v_path} (probe: {probe_t2v})")
            pick = lambda k: F[names.index(k)].astype(np.float64)
            fisher = {"rows": np.stack([pick(k).mean((0, 1)) for k in rows]),
                      "full": np.stack([pick(t).mean((0, 1)) for t in targets]),
                      "deploy": [np.stack([pick(t)[r, :n].mean(0) for t in targets]) for r in range(draws)]}

    def distances(cols, col_fisher):
        """All descriptors: {(descriptor, part): rows x targets distances} for one set of target statistics."""
        col_mean = np.stack([c["mean"] for c in cols])
        col_std = np.stack([c["std"] for c in cols])
        per = []
        for sl, sc in zip(layers, scale):
            M, V = sq(row_mean, col_mean, sl), sq(row_std, col_std, sl)
            per.append({"w2": (M + V) / sc["w2"], "mean": M / sc["mean"], "std": V / sc["std"]})
        D = {(f"moments_{v}", part): np.mean([per[l][v] for l in ls], 0)
             for v in VARIANTS for part, ls in part_layers.items()}
        D[("frozen_mean", "all")] = 1 - row_feat @ unit(np.stack([c["feature_mean"] for c in cols])).T
        if col_fisher is not None:
            D[("fisher", "all")] = task2vec_distances(fisher["rows"], col_fisher)
        return D

    levels = {"deploy": [distances([deploy[(t, r)] for t in targets], fisher and fisher["deploy"][r])
                         for r in range(draws)],
              "full": [distances([full[t] for t in targets], fisher and fisher["full"])]}

    # ---------------- test against the table ----------------
    perm_rng = np.random.default_rng(args.permutation_seed)
    perms = np.stack([perm_rng.permutation(len(rows)) for _ in range(args.permutations)])
    results, per_target = [], []
    for level, sets in levels.items():
        for desc, part in sets[0]:
            Ds = [s[(desc, part)] for s in sets]
            rho, rho_mean, p = evaluate(Ds, G, perms, on_train)
            sel = [selection(D, G) for D in Ds]
            avg = {k: float(np.mean([s[k] for s in sel])) for k in ("nearest", "knn3", "random", "fixed", "oracle", "rank")}
            results.append({"level": level, "descriptor": desc, "part": part, "rho": rho_mean, "p": p,
                            "nearest_pp": avg["nearest"], "knn3_pp": avg["knn3"],
                            "nearest_minus_fixed_pp": avg["nearest"] - avg["fixed"],
                            "nearest_minus_random_pp": avg["nearest"] - avg["random"],
                            "nearest_rank": avg["rank"], "random_pp": avg["random"], "fixed_pp": avg["fixed"],
                            "oracle_pp": avg["oracle"], "sources": len(sources), "targets": len(targets),
                            "draws": len(Ds)})
            for r, s in enumerate(sel):
                for j, t in enumerate(targets):
                    best = int(np.nanargmax(G[:, j]))
                    per_target.append({"level": level, "descriptor": desc, "part": part,
                                       "draw": r if level == "deploy" else "full", "target": t,
                                       "nearest": rows[s["near"][j]], "nearest_gain_pp": s["nearest"][j],
                                       "nearest_rank": s["rank"][j], "best": rows[best], "best_gain_pp": G[best, j],
                                       "fixed_gain_pp": s["fixed"][j], "rho": rho[r, j]})
            if desc in (PRIMARY[1], "frozen_mean") and part == "all":
                for r, D in enumerate(Ds):
                    name = f"{level}{r if level == 'deploy' else ''}_{desc}_{part}"
                    pd.DataFrame(D, index=rows, columns=targets).round(5).to_csv(res_dir / f"distances_{name}.csv")

    table = pd.DataFrame(results)
    table.to_csv(res_dir / "results.csv", index=False)
    per = pd.DataFrame(per_target)
    per.round(4).to_csv(res_dir / "per_target.csv", index=False)

    first = table.iloc[0]
    show = ["descriptor", "part", "rho", "p", "nearest_pp", "knn3_pp", "nearest_minus_fixed_pp",
            "nearest_minus_random_pp", "nearest_rank"]
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print(f"\nG = gain of source specialist + ft over {reference}+ft (pp), mean over the table's draws; "
              f"{len(sources)} sources, {len(targets)} {'training' if on_train else 'val'} targets"
              + (" (own specialist left out)" if on_train else ""))
        print(f"Without a descriptor: random pick {first.random_pp:+.2f} pp, best fixed source {first.fixed_pp:+.2f} pp "
              f"(in-sample), oracle per target {first.oracle_pp:+.2f} pp")
        for level in ("deploy", "full"):
            sub = table[table.level == level]
            what = (f"the table's {n} support episodes ({draws} draws)" if level == "deploy"
                    else f"up to {args.max_images} images of the target's {pool} classes")
            print(f"\nLevel {level}: target descriptor from {what}; p = permutation test ({args.permutations})")
            print(sub[show].round(3).to_string(index=False))
        prim = table[(table.level == PRIMARY[0]) & (table.descriptor == PRIMARY[1]) & (table.part == PRIMARY[2])].iloc[0]
        print(f"\nPrimary ({PRIMARY[1]}, {PRIMARY[2]} layers, {PRIMARY[0]}): rho {prim.rho:+.3f} (p {prim.p:.4f}), "
              f"nearest - fixed {prim.nearest_minus_fixed_pp:+.2f} pp, nearest - random "
              f"{prim.nearest_minus_random_pp:+.2f} pp, rank {prim.nearest_rank:.2f} (chance 0.50)")
        sub = per[(per.level == PRIMARY[0]) & (per.descriptor == PRIMARY[1]) & (per.part == PRIMARY[2])]
        print(sub[["target", "draw", "nearest", "nearest_gain_pp", "nearest_rank", "best", "best_gain_pp", "rho"]]
              .round(3).to_string(index=False))
    print("\nReading: a primary rho near 0 means the moments do not tell which source transfers. rho > 0 with "
          "nearest - fixed > 0 means choosing by moments beats one start for all datasets. Compare each row with "
          "frozen_mean (and fisher); moments_mean vs moments_w2 shows what the std adds.")
    log("Saved to", res_dir)


if __name__ == "__main__":
    main()
