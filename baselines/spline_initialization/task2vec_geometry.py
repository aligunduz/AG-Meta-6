"""Test 2: do datasets that are close in Task2Vec have specialists that move in similar directions? (CPU, no training)

Uses task2vec_study.py's saved vectors (<study>/task2vec[_<tag>]/task2vec.npz) and the study's specialists
(<study>/specialists/<dataset>.pt). For every pair i, j of specialists that moved from the root:

    s_ij = cos(theta_i - theta_0, theta_j - theta_0)                       (raw)
    s_ij = cos(delta_i - mean delta, delta_j - mean delta)                   (specific: the general move removed)
    d_ij = descriptor distance between datasets i and j, at N support episodes, averaged over the repeats:
             fisher            Task2Vec distance (cosine of a/(a+b) and b/(a+b))
             frozen_mean       centered cosine distance of the mean root feature of the support images
             frozen_mean_all   the same over all images of the episodes (the images Fisher sees)

    rho = Spearman(-d_ij, s_ij) over the pairs: > 0 means "closer datasets, more similar directions".
    p   = one-sided Mantel permutation test (the dataset labels of the distance matrix are shuffled).
Directions are measured over all weights, per block (stem+layer1, layer2, layer3, layer4) and over the
normalization layers only. Also reported: the partial rho of Fisher given frozen_mean_all (rank residuals;
Mantel test permuting the Fisher matrix): does Task2Vec relate to the directions beyond what frozen mean does?
Specialists that kept step 0 (no change) are left out and listed.

Outputs in <study>/task2vec[_<tag>]/geometry/:
  geometry.csv         descriptor, N, part, version (raw / specific), rho, p, pairs
  partial.csv          partial rho of fisher given frozen_mean_all, per N, part and version, with p
  pairs_N<n>.csv       every pair: distances of the three descriptors and the direction cosines (all weights)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

BLOCKS = (("stem+layer1", ("conv1", "bn1", "layer1")), ("layer2", ("layer2",)), ("layer3", ("layer3",)),
          ("layer4", ("layer4",)))


def task2vec_distances(X, eps=1e-12):
    a, b = X[:, None, :], X[None, :, :]
    s = a + b + eps
    a, b = a / s, b / s
    return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + eps)


def centered_cosine_distances(X, eps=1e-12):
    X = X - X.mean(0)
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)
    return 1 - X @ X.T


DESCRIPTORS = {"fisher": task2vec_distances, "frozen_mean": centered_cosine_distances,
               "frozen_mean_all": centered_cosine_distances}


def cosines(G):
    d = np.sqrt(np.clip(np.diag(G), 1e-300, None))
    return G / d[:, None] / d[None, :]


def standardize_rows(R):
    R = R - R.mean(-1, keepdims=True)
    return R / np.linalg.norm(R, axis=-1, keepdims=True)


def residualize(R, f):
    """Residual of each row of R (ranks) after least squares on [1, f] (f: ranks of the control)."""
    A = np.column_stack([np.ones_like(f), f])
    coef = np.linalg.lstsq(A, R.T, rcond=None)[0]
    return R - (A @ coef).T


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--tag", default="", help="Suffix of the task2vec folder (as in task2vec_study.py)")
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0, help="Seed of the permutations")
    args = parser.parse_args()

    folder = args.study / ("task2vec" + (f"_{args.tag}" if args.tag else ""))
    out = folder / "geometry"
    out.mkdir(exist_ok=True)
    t2v = np.load(folder / "task2vec.npz")
    keys = [str(k) for k in t2v["datasets"]]
    role = dict(zip(keys, (str(r) for r in t2v["roles"])))
    Ns = [int(n) for n in t2v["Ns"]]

    # ---------------- specialist directions: Gram matrices per part ----------------
    root = torch.load(args.study / "root.pt", map_location="cpu", weights_only=True)["model"]
    names = [n for n, v in root.items() if v.is_floating_point()]
    deltas, skipped = {}, []
    for key in keys:
        path = args.study / "specialists" / f"{key}.pt"
        if not path.is_file():
            continue
        model = torch.load(path, map_location="cpu", weights_only=True)["model"]
        d = {n: (model[n].float() - root[n].float()).flatten() for n in names}  # float32 to save memory
        if max(float(v.abs().max()) for v in d.values()) == 0:
            skipped.append(key)
        else:
            deltas[key] = d
    targets = [k for k in keys if k in deltas]
    T = len(targets)
    print(f"Specialists that moved: {T} ({sum(role[k] == 'train' for k in targets)} source, "
          f"{sum(role[k] != 'train' for k in targets)} unseen); left out (step 0): {skipped}", flush=True)
    if T < 4:
        raise RuntimeError("Too few specialists that moved from the root")
    part_of = {}
    for n in names:
        parts = ["all weights"]
        if root[n].dim() == 1:
            parts.append("norm layers")
        parts += [b for b, prefixes in BLOCKS if n.split(".")[0] in prefixes]
        part_of[n] = parts
    part_names = ["all weights"] + [b for b, _ in BLOCKS] + ["norm layers"]
    gram = {p: np.zeros((T, T)) for p in part_names}
    for n in names:
        M = torch.stack([deltas[k][n] for k in targets]).double()
        G = (M @ M.T).numpy()
        for p in part_of[n]:
            gram[p] += G
    del deltas
    H = np.eye(T) - np.ones((T, T)) / T
    sims = {(p, "raw"): cosines(gram[p]) for p in part_names}
    sims.update({(p, "specific"): cosines(H @ gram[p] @ H) for p in part_names})

    # ---------------- descriptor distances (mean over repeats), restricted to the specialists ----------------
    idx = [keys.index(k) for k in targets]
    iu = np.triu_indices(T, 1)
    rng = np.random.default_rng(args.seed)
    perms = np.stack([rng.permutation(T) for _ in range(args.permutations)])
    s_ranks = {k: rankdata(v[iu]) for k, v in sims.items()}
    rows, partial_rows, dist = [], [], {}
    for n in Ns:
        for name, fn in DESCRIPTORS.items():
            X = t2v[name][:, :, :n].mean(2).astype(np.float64)        # datasets x repeats x dims
            D = np.mean([fn(X[:, r]) for r in range(X.shape[1])], axis=0)
            D = (D + D.T) / 2
            dist[(name, n)] = D[np.ix_(idx, idx)]
        for name in DESCRIPTORS:
            Dt = dist[(name, n)]
            obs_r = rankdata(-Dt[iu])
            perm_r = rankdata(np.stack([-Dt[np.ix_(p, p)][iu] for p in perms]), axis=1)
            Zo, Zp = standardize_rows(obs_r[None])[0], standardize_rows(perm_r)
            for (part, version), sr in s_ranks.items():
                zs = standardize_rows(sr[None])[0]
                rho, null = float(Zo @ zs), Zp @ zs
                rows.append({"descriptor": name, "N": n, "part": part, "version": version, "rho": rho,
                             "p": float((1 + (null >= rho).sum()) / (1 + len(null))), "pairs": len(sr)})
        # partial: fisher given frozen_mean_all
        f = rankdata(-dist[("frozen_mean_all", n)][iu])
        Dt = dist[("fisher", n)]
        t_res = standardize_rows(residualize(rankdata(-Dt[iu])[None], f))[0]
        t_null = standardize_rows(residualize(rankdata(np.stack([-Dt[np.ix_(p, p)][iu] for p in perms]), axis=1), f))
        for (part, version), sr in s_ranks.items():
            s_res = standardize_rows(residualize(sr[None], f))[0]
            rho, null = float(t_res @ s_res), t_null @ s_res
            partial_rows.append({"N": n, "part": part, "version": version, "partial_rho_fisher_given_frozen_mean_all": rho,
                                 "p": float((1 + (null >= rho).sum()) / (1 + len(null)))})
        pair = {"dataset_i": [targets[i] for i in iu[0]], "dataset_j": [targets[j] for j in iu[1]],
                "role_i": [role[targets[i]] for i in iu[0]], "role_j": [role[targets[j]] for j in iu[1]]}
        pair.update({f"d_{name}": dist[(name, n)][iu] for name in DESCRIPTORS})
        pair.update({"cos_all_raw": sims[("all weights", "raw")][iu], "cos_all_specific": sims[("all weights", "specific")][iu]})
        pd.DataFrame(pair).round(5).to_csv(out / f"pairs_N{n}.csv", index=False)

    table, partial = pd.DataFrame(rows), pd.DataFrame(partial_rows)
    table.to_csv(out / "geometry.csv", index=False)
    partial.to_csv(out / "partial.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", None):
        for version in ("specific", "raw"):
            sub = table[table.version == version]
            print(f"\nrho = Spearman(-distance, direction cosine), {version} directions, {T} specialists, "
                  f"{T * (T - 1) // 2} pairs; p = Mantel ({args.permutations} permutations)")
            print(sub.pivot_table(index=["part", "N"], columns="descriptor", values=["rho", "p"])
                  .reindex(part_names, level=0).round(3).to_string())
        print("\nPartial rho of fisher given frozen_mean_all (does Task2Vec add beyond frozen mean?)")
        print(partial.pivot_table(index=["part", "N"], columns="version",
                                  values=["partial_rho_fisher_given_frozen_mean_all", "p"])
              .reindex(part_names, level=0).round(3).to_string())
    print("\nSaved to", out, flush=True)


if __name__ == "__main__":
    main()
