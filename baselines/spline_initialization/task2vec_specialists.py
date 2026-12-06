"""Does a dataset's Task2Vec Fisher tell which filters its own specialist moves? (analysis only, no training)

Uses task2vec_study.py's saved Fisher vectors (<study>/task2vec[_<tag>]/task2vec.npz) and the study's specialist
checkpoints (<study>/specialists/<dataset>.pt). For a dataset d with a specialist and every conv layer l:

    c_{d,l,j}   = RMS of (specialist_d - root) over the weights of filter j          (how far filter j moved)
    rho_l(F)    = Spearman over the filters j of layer l between F_{l,j} and c_{d,l,j}   (tie-aware)
    rho(F)      = mean over layers of rho_l(F)

computed for every repeat r of the Fisher (mean over its first N episodes) and then averaged over repeats.
Filter rankings compared (all within layer, so overall Fisher magnitude does not matter):
  own              d's own Fisher
  swapped          every other dataset's Fisher used in its place; rho per donor, then the mean over donors
  generic_source   the mean of the source (training) datasets' within-layer percentile ranks, d left out
  generic_all      the same over all other datasets
The primary result is own - generic_source at N = 5 for the unseen datasets with an informative specialist,
one value per dataset (all shown). own - swapped says whether matching the Fisher to the target adds information;
own - generic_source says whether it beats a shared ranking stabilized by averaging.
Specialists that kept step 0 (zero change) have no filter ranking: they are listed but left out of the means and
win rates. Secondary: top-10% overlap (share of the 10% most-moved filters among the 10% highest-ranked, mean over
layers; chance = about 0.10), and own's rank among all donors (share of donors whose rho is below own's).
The specialist changes are measured from the study's root; the Fisher comes from the probe recorded in the
task2vec settings (normally the same root).

Outputs in <study>/task2vec[_<tag>]/specialists_check/:
  per_dataset.csv   per dataset and N: role, specialist step and val gain, rho and overlap of every ranking, diffs
  per_layer.csv     per dataset, N and layer: rho of own and generic_source (where in the network it holds)
  donors_N<n>.csv   rho of every donor's Fisher (columns) for every target specialist (rows), mean over repeats
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata


def standardize(x):
    """Center and scale the last axis to unit norm (NaN where constant), so a dot product is a correlation."""
    x = x - x.mean(-1, keepdims=True)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, x / norm, np.nan)


def overlap_with(top_change, score, k):
    """Share of the filters in top_change that are among the k largest entries of score."""
    return len(top_change & set(np.argsort(-score)[:k].tolist())) / k


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--tag", default="", help="Suffix of the task2vec folder (as in task2vec_study.py)")
    parser.add_argument("--top", type=float, default=0.10, help="Share of filters for the top overlap")
    args = parser.parse_args()

    folder = args.study / ("task2vec" + (f"_{args.tag}" if args.tag else ""))
    out = folder / "specialists_check"
    out.mkdir(exist_ok=True)
    t2v = np.load(folder / "task2vec.npz")
    probe = json.loads((folder / "settings.json").read_text())["root"]
    keys = [str(k) for k in t2v["datasets"]]
    role = dict(zip(keys, (str(r) for r in t2v["roles"])))
    Ns = [int(n) for n in t2v["Ns"]]
    names, offsets, sizes = [str(n) for n in t2v["layer_names"]], t2v["layer_offsets"], t2v["layer_sizes"]
    layers = [slice(int(o), int(o + s)) for o, s in zip(offsets, sizes)]
    fisher = t2v["fisher"].astype(np.float64)                      # datasets x repeats x episodes x filters
    D, R = fisher.shape[:2]
    print(f"Fisher probe: {probe}; {D} datasets, {R} repeats, N = {Ns}, {len(layers)} layers", flush=True)

    # ---------------- specialist filter changes ----------------
    root = torch.load(args.study / "root.pt", map_location="cpu", weights_only=True)["model"]
    change, info = {}, {}
    for key in keys:
        path = args.study / "specialists" / f"{key}.pt"
        if not path.is_file():
            continue
        saved = torch.load(path, map_location="cpu", weights_only=True)
        c = np.concatenate([(saved["model"][n].double() - root[n].double()).square().mean(dim=(1, 2, 3)).sqrt().numpy()
                            for n in names])
        informative = bool(c.max() > 0)
        info[key] = {"specialist_step": int(saved["step"]), "specialist_val_gain": float(
            saved["val_pct"] - saved["history"][0]["val_pct"]), "informative": informative}
        if informative:
            change[key] = c
    targets = [k for k in keys if k in change]
    by_role = {r: sum(info[k]["informative"] for k in info if role[k] == r) for r in ("train", "val", "test")}
    print(f"Specialists found: {len(info)} of {D}; informative (moved from the root): {len(targets)} {by_role}; "
          f"step 0 (left out): {sorted(k for k in info if not info[k]['informative'])}", flush=True)
    if not targets:
        raise RuntimeError("No specialist moved from the root: nothing to compare")

    idx = {k: i for i, k in enumerate(keys)}
    sources = [k for k in keys if role[k] == "train"]
    rows, layer_rows = [], []
    for n in Ns:
        F = fisher[:, :, :n].mean(2)                               # datasets x repeats x filters
        rho_layers = np.full((len(targets), D, R, len(layers)), np.nan)     # target x donor x repeat x layer
        gen_rho = {g: np.full((len(targets), R, len(layers)), np.nan) for g in ("generic_source", "generic_all")}
        overlap = np.full((len(targets), D, R), np.nan)
        gen_overlap = {g: np.full((len(targets), R), np.nan) for g in gen_rho}
        for li, sl in enumerate(layers):
            size = sl.stop - sl.start
            k = max(1, int(round(args.top * size)))
            ranks = rankdata(F[:, :, sl], axis=-1)                 # within-layer ranks, ties averaged
            Zf = standardize(ranks)
            pct = ranks / size
            for ti, t in enumerate(targets):
                c = change[t][sl]
                zc = standardize(rankdata(c))
                rho_layers[ti, :, :, li] = Zf @ zc
                top_c = set(np.argsort(-c)[:k].tolist())
                ov = np.array([[overlap_with(top_c, F[d, r, sl], k) for r in range(R)] for d in range(D)])
                overlap[ti] = ov if li == 0 else overlap[ti] + ov
                for g, pool in (("generic_source", sources), ("generic_all", keys)):
                    donors = [idx[d] for d in pool if d != t]
                    generic = pct[donors].mean(0)                  # repeats x filters
                    gen_rho[g][ti, :, li] = standardize(rankdata(generic, axis=-1)) @ zc
                    gov = np.array([overlap_with(top_c, generic[r], k) for r in range(R)])
                    gen_overlap[g][ti] = gov if li == 0 else gen_overlap[g][ti] + gov
        overlap /= len(layers)
        for g in gen_overlap:
            gen_overlap[g] /= len(layers)

        rho = np.nanmean(rho_layers, axis=-1).mean(-1)            # target x donor (mean over layers, then repeats)
        pd.DataFrame(rho, index=targets, columns=keys).round(4).to_csv(out / f"donors_N{n}.csv")
        ov_mean = overlap.mean(-1)
        for ti, t in enumerate(targets):
            own_i = idx[t]
            others = [j for j in range(D) if j != own_i]
            own = rho[ti, own_i]
            g_rho = {g: float(np.nanmean(v[ti], axis=-1).mean()) for g, v in gen_rho.items()}
            row = {"dataset": t, "role": role[t], "N": n, **info[t],
                   "probe_accuracy": float(t2v["accuracy"][own_i, 0, :n].mean()),
                   "own_rho": own, "swapped_rho": float(rho[ti, others].mean()),
                   "generic_source_rho": g_rho["generic_source"], "generic_all_rho": g_rho["generic_all"],
                   "own_rank_among_donors": float((rho[ti, others] < own).mean()),
                   "own_overlap": float(ov_mean[ti, own_i]), "swapped_overlap": float(ov_mean[ti, others].mean()),
                   "generic_source_overlap": float(gen_overlap["generic_source"][ti].mean()),
                   "generic_all_overlap": float(gen_overlap["generic_all"][ti].mean())}
            for g in ("swapped", "generic_source", "generic_all"):
                row[f"own_minus_{g}"] = row["own_rho"] - row[f"{g}_rho"]
                row[f"overlap_own_minus_{g}"] = row["own_overlap"] - row[f"{g}_overlap"]
            rows.append(row)
            own_layer = rho_layers[ti, own_i].mean(0)
            gen_layer = gen_rho["generic_source"][ti].mean(0)
            for li, name in enumerate(names):
                layer_rows.append({"dataset": t, "role": role[t], "N": n, "layer": name,
                                   "own_rho": own_layer[li], "generic_source_rho": gen_layer[li]})

    table = pd.DataFrame(rows)
    table.to_csv(out / "per_dataset.csv", index=False)
    pd.DataFrame(layer_rows).to_csv(out / "per_layer.csv", index=False)

    table["group"] = np.where(table.role == "train", "source", "unseen")
    summary = table.groupby(["group", "N"]).agg(
        datasets=("dataset", "count"), own_rho=("own_rho", "mean"),
        own_minus_swapped=("own_minus_swapped", "mean"),
        win_vs_swapped=("own_minus_swapped", lambda x: f"{(x > 0).sum()}/{len(x)}"),
        own_minus_generic_source=("own_minus_generic_source", "mean"),
        win_vs_generic_source=("own_minus_generic_source", lambda x: f"{(x > 0).sum()}/{len(x)}"),
        own_minus_generic_all=("own_minus_generic_all", "mean"),
        own_rank_among_donors=("own_rank_among_donors", "mean"),
        overlap_own_minus_generic_source=("overlap_own_minus_generic_source", "mean"))
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("\nSummary (rho = mean within-layer Spearman of Fisher vs filter change; diffs: own minus control)")
        print(summary.round(3).to_string(), flush=True)
        primary = table[(table.group == "unseen") & (table.N == min(Ns))]
        print(f"\nPrimary: own - generic_source at N = {min(Ns)}, unseen datasets")
        print(primary[["dataset", "role", "specialist_val_gain", "probe_accuracy", "own_rho", "generic_source_rho",
                       "own_minus_generic_source", "own_minus_swapped", "own_rank_among_donors"]]
              .round(3).to_string(index=False), flush=True)
    print("\nSaved to", out, flush=True)


if __name__ == "__main__":
    main()
