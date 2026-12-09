"""Cheap transfer screens A, C and LogME for every ordered pair of datasets, from the new study's root.

Uses the study folder of root_study.py (--study: settings.json, split.json, class_split.json, root.pt) and its config.
theta0 is the root (ProtoNet). For every source i and target j (i = j included as a reference, i != j are the pairs):

  A_{i->j} = acc_j(theta_i) - acc_j(theta0)                    theta_i: theta0 after --a-updates ProtoNet updates on i
  C_{i->j} = 1 - L_j(theta0 - eta * u_i) / L_j(theta0)          one value per eta in --c-etas
  L_{i->j} = LogME_j(theta_i) - LogME_j(theta0)

  source data     i's train classes, 5-way episodes with the config's shot
  theta_i         fresh Adam at --a-lr, --a-updates updates of the config's episodes_per_update episodes (no validation)
  u_i             the first step of a fresh Adam on the mean ProtoNet loss of --c-batch source episodes at theta0:
                  g / (|g| + 1e-8) element-wise, so theta0 - eta * u_i is exactly that Adam step at learning rate eta
  L_j             mean ProtoNet loss (cross-entropy over the queries) on --c-target-episodes fixed 5-way episodes of
                  j's train classes
  acc_j           mean nearest-prototype accuracy (%) on --score-episodes fixed variable episodes of j's test classes
                  (the same episodes for theta0 and every theta_i, so A is paired)
  LogME_j         LogME (You et al., 2021) of a fixed labeled set from j's train classes: up to --logme-classes classes
                  with --logme-shots images each, on the model's 512-d features

Accuracy and LogME use features computed once per model and image (GroupNorm: no batch dependence). Every draw
(--draws) redraws everything: source training and gradient episodes and all target episodes and sets, so the
repeatability of each screen is the rank agreement between draws.
--datasets: train / val / test / all or names (roles from split.json); default train,val, the 22 datasets on which
pairs, screens and thresholds are chosen. Known bias: the root trained on the training datasets' train classes.

Outputs in <study>/transfer_screens/ (resumable per draw and source):
  draws/d<draw>/base.json, draws/d<draw>/<source>.json    raw per-episode accuracies, LogME values and C losses
  screens_long.csv          one row per draw, source and target: A_pp, C_<eta>, L and the base values
  screen_<name>.csv         source x target matrix (rows: source), mean over draws
  repeatability.csv         per screen: within-target Spearman between draws 0 and 1 (off-diagonal pairs)
  agreement.csv             per pair of screens: mean within-target Spearman (off-diagonal, mean over draws)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from episodes import Album, stream
from learner import new_encoder
from run import save_json
from specialist_study import log, protonet_logits, protonet_step, query_targets


def draw_indices(album, key, partition, rng, variable):
    """Image indices of one class-major episode (support [way, shot], query [way, query]), without loading images."""
    pool = album.classes[key][partition]
    if variable:
        high = min(album.way_range[1], len(pool))
        way = int(rng.integers(album.way_range[0], high + 1))
        shot = int(rng.integers(album.shot_range[0], album.shot_range[1] + 1))
    else:
        way, shot = 5, album.shot
    classes = rng.choice(pool, size=way, replace=False).tolist()
    draws = np.stack([rng.choice(album.indices[key][c], shot + album.query, replace=False) for c in classes])
    return draws[:, :shot], draws[:, shot:]


def images(album, key, indices, device):
    batch = album.images[key][np.asarray(indices).reshape(-1)]
    return torch.from_numpy(batch).permute(0, 3, 1, 2).to(device, dtype=torch.float32).div_(255)


@torch.no_grad()
def embed(net, album, key, indices, device, batch=500):
    net.eval()
    out = [net(images(album, key, indices[s:s + batch], device)) for s in range(0, len(indices), batch)]
    return torch.cat(out)


def logme(features, labels):
    """LogME (You et al., ICML 2021): mean over classes of the log evidence per sample of a Bayesian linear model
    from the features to the class's one-hot column. Computed from the SVD of the features (n x d, any n and d)."""
    f = np.asarray(features, dtype=np.float64)
    n, d = f.shape
    u, s, _ = np.linalg.svd(f, full_matrices=False)
    s2 = s ** 2
    evidences = []
    for c in np.unique(labels):
        y = (labels == c).astype(np.float64)
        x = u.T @ y
        rest = max(float(y @ y - x @ x), 0.0)  # part of y outside the feature span
        alpha, beta = 1.0, 1.0
        for _ in range(11):
            lam = alpha / beta
            gamma = (s2 / (s2 + lam)).sum()
            m2 = ((beta * s * x / (alpha + beta * s2)) ** 2).sum()  # |m|^2
            res2 = ((alpha * x / (alpha + beta * s2)) ** 2).sum() + rest  # |y - f m|^2
            alpha = gamma / (m2 + 1e-5)
            beta = (n - gamma) / (res2 + 1e-5)
            if abs(alpha / beta - lam) / lam < 0.01:
                break
        log_det = np.log(alpha + beta * s2).sum() + (d - len(s2)) * np.log(alpha)
        evidence = (d / 2 * np.log(alpha) + n / 2 * np.log(beta) - 0.5 * log_det - beta / 2 * (res2 + 1e-5)
                    - alpha / 2 * (m2 + 1e-5) - n / 2 * np.log(2 * np.pi))
        evidences.append(evidence / n)
    return float(np.mean(evidences))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--datasets", default="train,val", help="train / val / test / all or names")
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--a-updates", type=int, default=300, help="K: ProtoNet updates on the source for A and LogME")
    parser.add_argument("--a-lr", type=float, default=1e-4)
    parser.add_argument("--c-batch", type=int, default=8, help="Source episodes in the gradient for C")
    parser.add_argument("--c-etas", default="1e-4,3e-4,1e-3", help="Look-ahead step sizes for C")
    parser.add_argument("--c-target-episodes", type=int, default=8)
    parser.add_argument("--score-episodes", type=int, default=200, help="Variable episodes of each target's test classes")
    parser.add_argument("--logme-classes", type=int, default=20)
    parser.add_argument("--logme-shots", type=int, default=20)
    args = parser.parse_args()
    etas = [float(e) for e in args.c_etas.split(",")]

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    seed = settings["seed"]
    role = {k: r for r in ("train", "val", "test") for k in split[r]}
    cfg = json.loads(args.config.read_text())
    for k in ("shot", "query"):
        if cfg[k] != settings[k]:
            raise ValueError(f"--config has {k} {cfg[k]}, the study used {settings[k]}")
    for k in ("eval_way", "eval_shot"):
        if list(cfg[k]) != list(settings[k]):
            raise ValueError(f"--config has {k} {cfg[k]}, the study used {settings[k]}")

    keys = []
    for item in (t.strip() for t in args.datasets.split(",") if t.strip()):
        keys += sorted(k for k in role if item == "all" or role[k] == item) if item in ("train", "val", "test", "all") else [item]
    keys = sorted(dict.fromkeys(keys))
    if set(keys) - set(role) or len(keys) < 2:
        raise ValueError(f"Bad --datasets: {args.datasets}")

    out = study / "transfer_screens"
    out.mkdir(exist_ok=True)
    save_json(out / "settings.json", {"datasets": keys, "draws": args.draws, "a_updates": args.a_updates,
                                      "a_lr": args.a_lr, "c_batch": args.c_batch, "c_etas": etas,
                                      "c_target_episodes": args.c_target_episodes,
                                      "score_episodes": args.score_episodes, "logme_classes": args.logme_classes,
                                      "logme_shots": args.logme_shots, "seed": seed, "start": "study root.pt"},
              match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]
    if args.logme_shots > album.max_shot + album.query:
        raise ValueError(f"--logme-shots above {album.max_shot + album.query}, the images every eligible class has")
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)
    theta0 = root["model"]
    net = new_encoder(device)
    log(f"Screens on {len(keys)} datasets from root.pt (best step {root['step']}); {args.draws} draws, "
        f"A/LogME after {args.a_updates} updates at {args.a_lr}, C at eta {etas}")

    for draw in range(args.draws):
        folder = out / "draws" / f"d{draw}"
        folder.mkdir(parents=True, exist_ok=True)
        # ---- fixed target material for this draw ----
        score, lm, c_eps, union = {}, {}, {}, {}
        for j in keys:
            rng = stream(seed, "screen score", draw, j)
            score[j] = [draw_indices(album, j, "test", rng, True) for _ in range(args.score_episodes)]
            rng = stream(seed, "screen logme", draw, j)
            pool = album.classes[j]["train"]
            chosen = rng.choice(pool, size=min(args.logme_classes, len(pool)), replace=False)
            lm[j] = np.stack([rng.choice(album.indices[j][c], args.logme_shots, replace=False) for c in chosen])
            rng = stream(seed, "screen C", draw, j)
            c_eps[j] = []
            for _ in range(args.c_target_episodes):
                s, q = draw_indices(album, j, "train", rng, False)
                c_eps[j].append((torch.from_numpy(album.images[j][s.reshape(-1)]).to(device),
                                 torch.from_numpy(album.images[j][q.reshape(-1)]).to(device)))
            union[j] = np.unique(np.concatenate([lm[j].reshape(-1)] + [a.reshape(-1) for e in score[j] for a in e]))
        lm_labels = {j: np.repeat(np.arange(len(lm[j])), args.logme_shots) for j in keys}

        def features_scores(model):
            """Per target: per-episode accuracy (%) on the score episodes and LogME of the labeled set."""
            acc, ev = {}, {}
            for j in keys:
                feats = embed(model, album, j, union[j], device)
                where = lambda a: torch.from_numpy(np.searchsorted(union[j], a.reshape(-1))).to(device)
                rows = []
                for s, q in score[j]:
                    way, shot = s.shape
                    proto = feats[where(s)].reshape(way, shot, -1).mean(1)
                    pred = torch.cdist(feats[where(q)], proto).argmin(1)
                    rows.append((pred == query_targets(q.size, cfg, device)).float().mean().item() * 100)
                acc[j] = rows
                ev[j] = logme(feats[where(lm[j])].cpu().numpy(), lm_labels[j])
            return acc, ev

        @torch.no_grad()
        def target_losses(model):
            model.eval()
            losses = {}
            for j in keys:
                total = 0.0
                for s, q in c_eps[j]:
                    x = torch.cat([s, q]).permute(0, 3, 1, 2).float().div_(255)
                    logits = protonet_logits(model(x), cfg, n_support=len(s))
                    total += F.cross_entropy(logits, query_targets(len(q), cfg, device)).item()
                losses[j] = total / len(c_eps[j])
            return losses

        base_path = folder / "base.json"
        if not base_path.is_file():
            net.load_state_dict(theta0)
            acc, ev = features_scores(net)
            save_json(base_path, {"acc": acc, "logme": ev, "c_loss": target_losses(net)})
        base = json.loads(base_path.read_text())
        log(f"draw {draw}: root accuracy on targets' test classes " +
            ", ".join(f"{j} {np.mean(base['acc'][j]):.1f}" for j in keys))

        for i in keys:
            path = folder / f"{i}.json"
            if path.is_file():
                continue
            start = time.time()
            # ---- C: one fresh-Adam look-ahead step on i's gradient at theta0 ----
            net.load_state_dict(theta0)
            net.train()
            net.zero_grad(set_to_none=True)
            rng = stream(seed, "screen grad", draw, i)
            for _ in range(args.c_batch):
                s, q, _ = album.episode(i, "train", rng, device)
                logits = protonet_logits(net(torch.cat([s, q])), cfg, n_support=len(s))
                (F.cross_entropy(logits, query_targets(len(q), cfg, device)) / args.c_batch).backward()
            direction = {n: (p.grad / (p.grad.abs() + 1e-8)).detach() for n, p in net.named_parameters()}
            net.zero_grad(set_to_none=True)
            c_loss = {}
            for eta in etas:
                with torch.no_grad():
                    for n, p in net.named_parameters():
                        p.copy_(theta0[n] - eta * direction[n])
                c_loss[str(eta)] = target_losses(net)
            del direction
            # ---- A and LogME: K ProtoNet updates on i from theta0 ----
            net.load_state_dict(theta0)
            net.train()
            optimizer = torch.optim.Adam(net.parameters(), lr=args.a_lr)
            losses = []
            for step in range(1, args.a_updates + 1):
                batch = [album.episode(i, "train", stream(seed, "screen train", draw, i, (step - 1) * cfg["episodes_per_update"] + e), device)
                         for e in range(cfg["episodes_per_update"])]
                losses.append(protonet_step(net, optimizer, batch, cfg))
            acc, ev = features_scores(net)
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps({"source": i, "train_loss_last50": float(np.mean(losses[-50:])),
                                        "acc": acc, "logme": ev, "c_loss": c_loss}))
            os.replace(temp, path)
            own = np.mean(acc[i]) - np.mean(base["acc"][i])
            log(f"draw {draw}, source {i} ({role[i]}): {time.time() - start:.0f}s, "
                f"own A {own:+.2f} pp, final loss {np.mean(losses[-50:]):.3f}")

    # ---------------- tables over every finished draw ----------------
    rows = []
    for folder in sorted((out / "draws").glob("d*")):
        draw = int(folder.name[1:])
        base = json.loads((folder / "base.json").read_text())
        for path in sorted(folder.glob("*.json")):
            if path.name == "base.json":
                continue
            res = json.loads(path.read_text())
            i = res["source"]
            for j in keys:
                row = {"draw": draw, "source": i, "target": j, "source_role": role[i], "target_role": role[j],
                       "own": i == j, "root_acc": float(np.mean(base["acc"][j])),
                       "acc": float(np.mean(res["acc"][j])), "root_logme": base["logme"][j],
                       "A_pp": float(np.mean(res["acc"][j]) - np.mean(base["acc"][j])),
                       "L": res["logme"][j] - base["logme"][j]}
                for eta in etas:
                    row[f"C_{eta:g}"] = 1 - res["c_loss"][str(eta)][j] / base["c_loss"][j]
                rows.append(row)
    table = pd.DataFrame(rows)
    table.round(5).to_csv(out / "screens_long.csv", index=False)
    names = ["A_pp", "L"] + [f"C_{eta:g}" for eta in etas]
    for name in names:
        table.pivot_table(index="source", columns="target", values=name, aggfunc="mean").round(5).to_csv(
            out / f"screen_{name}.csv")

    pairs = table[~table["own"]]

    def within_target(a, b):
        """Mean over targets of the Spearman correlation across sources between two columns."""
        rhos = []
        for _, g in a.groupby("target"):
            x, y = g[b[0]].values, g[b[1]].values
            if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0:
                rhos.append(spearmanr(x, y).correlation)
        return float(np.mean(rhos)) if rhos else float("nan"), len(rhos)

    if pairs["draw"].nunique() >= 2:
        wide = pairs[pairs["draw"] == 0].merge(pairs[pairs["draw"] == 1], on=["source", "target"], suffixes=("_0", "_1"))
        rep = [{"screen": n, **dict(zip(("spearman", "targets"), within_target(wide, (n + "_0", n + "_1"))))}
               for n in names]
        pd.DataFrame(rep).round(3).to_csv(out / "repeatability.csv", index=False)
        log("Repeatability (within-target Spearman, draw 0 vs 1): " +
            ", ".join(f"{r['screen']} {r['spearman']:.2f}" for r in rep))
    agree = []
    for a_i, a in enumerate(names):
        for b in names[a_i + 1:]:
            vals = [within_target(g, (a, b))[0] for _, g in pairs.groupby("draw")]
            agree.append({"screen_1": a, "screen_2": b, "spearman": float(np.mean(vals))})
    pd.DataFrame(agree).round(3).to_csv(out / "agreement.csv", index=False)

    mean = pairs.groupby(["target", "source"])[names].mean().reset_index()
    print("\nTop-3 sources per target by A (mean over draws), with root accuracy and own A:")
    own = table[table["own"]].groupby("target")[["A_pp", "root_acc"]].mean()
    for j in keys:
        top = mean[mean["target"] == j].nlargest(3, "A_pp")
        own_a = own["A_pp"].get(j, float("nan"))
        print(f"  {j:9s} ({role[j]:5s}) root {own['root_acc'].get(j, float('nan')):5.1f}%  own {own_a:+5.2f}  "
              + "  ".join(f"{r.source} {r.A_pp:+.2f}" for r in top.itertuples()))
    with pd.option_context("display.width", 200):
        print("\nAgreement between screens (within-target Spearman):\n" + pd.DataFrame(agree).round(2).to_string(index=False))
    log("Saved to", out)


if __name__ == "__main__":
    main()
