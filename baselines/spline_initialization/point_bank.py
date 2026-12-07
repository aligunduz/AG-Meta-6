"""Point bank: many small "mini-datasets", each with its embedding and the direction the root moves for it.

Question: can the direction a model needs (a specialist's change from the root) be predicted from what
the data looks like? Datasets give only 16 such pairs, so here every point is a group of classes
(--classes, e.g. 15-20), taken from the training datasets' classes the root never trained on, without
looking at which dataset a class comes from.

Phase "bank" (resumable, shards of --shard points), for every point:
  1. Classes: a random anchor class and its nearest classes by the root's class embeddings
     (--sampling neighborhood), or random classes (--sampling random). All from one class fold
     (--folds), so points of different folds share no class.
  2. The classes are split: about 2/3 to fine-tune on, 1/3 kept as new classes for evaluation.
  3. Embedding: the root's mean feature over the fine-tuning classes' images.
  4. Root gradient: the descent direction of the root on the point (mean over --grad-episodes), and the
     Adam-scaled version -mean(g) / (sqrt(mean(g^2)) + eps): the sign and consistency of the gradient.
  5. Mini-specialist: the root fine-tuned on the point (--ft-steps, Adam --ft-lr), all weights.
     Its change from the root (delta) is the target direction.
  6. Gain: mini-specialist vs root on the point's kept classes (paired episodes): does the direction
     help new classes of the same region? If not, the direction is mostly noise.
  Stored per point: embedding, gain, the delta and the gradient of the normalization layers exactly
  (GroupNorm scale/shift, ~9.6k numbers) and of all weights as a random sketch per block (stem+layer1,
  layer2, layer3, layer4; --sketch-dim each). Sketches keep cosines between directions approximately.

Phase "check" (any number of finished shards): first, root vs mini-specialist on the points' kept classes
  (are the specialists real?). --min-gain X learns only from points whose mini-specialist gained >= X pp, and
  also scores the held-out points that pass it (files: check_mingain<X>.json). Then: is the direction
  predictable from the embedding?
  For each target (specialist delta or root gradient; normalization layers, all weights, layers 1-3) and
  each input (embedding, or the root gradient as a "what the model needs" description), leave one class
  fold out: predict the held-out points' directions from the other folds' points.
    mean:  the average direction of the training points (the general move, no input at all)
    knn:   average direction of the 10 nearest training points by the input
    krr:   kernel ridge regression from the input (lambda chosen on an inner fold)
  Reported: cosine(prediction, actual), and cosine of the parts beyond the mean direction ("specific"):
  0 = the input says nothing about the dataset-specific part, higher = it does.
  Also: cosine between each point's own root gradient and its specialist delta.

Phase "pilot" (run first, ~50 points): each point's mini-specialist is trained twice with independent
  episodes and saved at --pilot-steps. Reports, per step count: the gain on the kept classes, and whether
  the two runs agree (cosine between runs of the same point vs between different points, also after
  removing the mean direction, and vs points with the most similar dataset mix). If the same point's two
  runs don't agree beyond the general move, its direction is noise and cannot be predicted. Also checks
  the sketch against exact cosines. Files: pilot.npz, pilot.json, pilot_report.json.

The check also uses a baseline input, "dataset mix": only the share of each source dataset among a
point's classes. If it predicts as well as the embedding, the embedding just recognizes the mix.
--task2vec [<tag>] adds each point's Task2Vec (Fisher) vector as an input (point_task2vec.py, folder
task2vec[_<tag>] of the bank; --task2vec-n picks N, default the largest saved). It is used through the Task2Vec
distance: kNN by that distance, kernel ridge with an RBF kernel on it (median bandwidth, as for the others).
Results then go to check[_mingain<X>]_task2vec[_<tag>].json, so earlier check files stay.

Results go to <study>/point_bank[_<tag>]/.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from episodes import Album, stream
from learner import new_encoder
from run import save_json
from specialist_study import log, protonet_logits

BLOCKS = (("stem+layer1", ("conv1", "bn1", "layer1")), ("layer2", ("layer2",)), ("layer3", ("layer3",)),
          ("layer4", ("layer4",)))


def block_of(name):
    for b, (_, prefixes) in enumerate(BLOCKS):
        if name.split(".")[0] in prefixes:
            return b
    raise ValueError(f"No block for parameter {name}")


class Sketch:
    """Count sketch per block: a fixed random sign and bucket for every weight; keeps inner products."""

    def __init__(self, shapes, dim, seed, device):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.dim, self.names = dim, [[] for _ in BLOCKS]
        for n in shapes:
            self.names[block_of(n)].append(n)
        self.bucket, self.sign = [], []
        for names in self.names:
            size = sum(int(np.prod(shapes[n])) for n in names)
            self.bucket.append(torch.randint(0, dim, (size,), generator=g).to(device))
            self.sign.append((torch.randint(0, 2, (size,), generator=g) * 2 - 1).float().to(device))

    def __call__(self, tensors):
        out = []
        for names, bucket, sign in zip(self.names, self.bucket, self.sign):
            flat = torch.cat([tensors[n].flatten().float() for n in names])
            out.append(torch.zeros(self.dim, device=flat.device).index_add_(0, bucket, sign * flat))
        return torch.stack(out).cpu().numpy()


def build(args, out, cfg, album, pool, root, device, mode):
    shot, query = cfg["shot"], cfg["query"]
    net = new_encoder(device)
    net.load_state_dict(root)
    net.eval()
    tune = new_encoder(device)
    names = [n for n, _ in tune.named_parameters()]
    norm_names = [n for n, p in tune.named_parameters() if p.dim() == 1]
    sketch = Sketch({n: tuple(root[n].shape) for n in names}, args.sketch_dim, args.seed, device)
    labels = torch.arange(5, device=device).repeat_interleave(query)
    tensor = lambda a: torch.from_numpy(np.concatenate(a)).permute(0, 3, 1, 2).to(device, torch.float32).div_(255)

    # Class embeddings (root's mean feature over all images of a class) and class folds
    emb_file = out / "class_embeddings.npz"
    if emb_file.is_file():
        Z = np.load(emb_file)["z"]
    else:
        with torch.no_grad():
            Z = np.stack([net(tensor([album.images[k][album.indices[k][c]]])).mean(0).double().cpu().numpy()
                          for k, c in pool])
        np.savez(emb_file, z=Z, classes=np.array([f"{k}/{c}" for k, c in pool]))
    order = stream(args.seed, "point folds").permutation(len(pool))
    fold_of = np.empty(len(pool), int)
    fold_of[order] = np.arange(len(pool)) % args.folds
    Zn = Z.copy()
    for f in range(args.folds):  # centered within each class fold, so no fold depends on another's classes
        Zn[fold_of == f] -= Z[fold_of == f].mean(0)
    Zn /= np.linalg.norm(Zn, axis=1, keepdims=True)
    lo, hi = (int(x) for x in args.classes.split(","))

    def sample(i):
        rng = stream(args.seed, "point", i)
        fold = i % args.folds
        members = np.flatnonzero(fold_of == fold)
        m = min(int(rng.integers(lo, hi + 1)), len(members))
        if args.sampling == "neighborhood":
            anchor = int(rng.choice(members))
            near = members[np.argsort(-(Zn[members] @ Zn[anchor]))][:min(len(members), round(1.5 * m))]
            chosen = [anchor] + rng.choice([c for c in near if c != anchor], m - 1, replace=False).tolist()
        else:
            chosen = rng.choice(members, m, replace=False).tolist()
        chosen = rng.permutation(chosen).tolist()
        n_eval = max(5, round(m / 3))
        if m - n_eval < 5:
            raise ValueError(f"Point {i}: only {m} classes, too few for 5-way fine-tuning and evaluation")
        return fold, chosen[n_eval:], chosen[:n_eval]

    def episode(classes, rng):
        picked = rng.choice(classes, 5, replace=False)
        draws = [album.images[pool[c][0]][rng.choice(album.indices[pool[c][0]][pool[c][1]], shot + query,
                                                     replace=False)] for c in picked]
        return tensor([d[:shot] for d in draws]), tensor([d[shot:] for d in draws])

    def loss_of(model, s, q):
        return F.cross_entropy(protonet_logits(model(torch.cat([s, q])), cfg), labels)

    @torch.no_grad()
    def accuracy(model, s, q):
        return (protonet_logits(model(torch.cat([s, q])), cfg).argmax(1) == labels).float().mean().item() * 100

    if mode == "pilot":
        pilot(args, out, sample, episode, loss_of, accuracy, net, tune, root, norm_names, sketch, pool)
        return

    n_shards = -(-args.points // args.shard)
    for k in range(n_shards):
        npz, meta_file = out / f"points_{k:04d}.npz", out / f"points_{k:04d}.json"
        if npz.is_file() and meta_file.is_file():
            continue
        rows, meta = [], []
        for i in range(k * args.shard, min((k + 1) * args.shard, args.points)):
            fold, ft_classes, eval_classes = sample(i)
            e = Z[ft_classes].mean(0)

            # Root gradient on the point (descent direction)
            tune.load_state_dict(root)
            tune.train()
            rng = stream(args.seed, "point grad", i)
            first = {n: torch.zeros_like(p) for n, p in tune.named_parameters()}
            second = {n: torch.zeros_like(p) for n, p in tune.named_parameters()}
            for _ in range(args.grad_episodes):
                tune.zero_grad(set_to_none=True)
                loss_of(tune, *episode(ft_classes, rng)).backward()
                for n, p in tune.named_parameters():
                    first[n] += p.grad / args.grad_episodes
                    second[n] += p.grad.square() / args.grad_episodes
            tune.zero_grad(set_to_none=True)
            grad = {n: -first[n] for n in first}  # mean descent direction
            adam = {n: -first[n] / (second[n].sqrt() + 1e-8) for n in first}  # sign and consistency, like Adam
            del first, second

            # Mini-specialist
            optimizer = torch.optim.Adam(tune.parameters(), lr=args.ft_lr)
            rng, losses = stream(args.seed, "point ft", i), []
            for _ in range(args.ft_steps):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_of(tune, *episode(ft_classes, rng))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tune.parameters(), 10)
                optimizer.step()
                losses.append(loss.item())
            tune.eval()
            delta = {n: p.detach() - root[n] for n, p in tune.named_parameters()}

            # Gain on the point's kept classes (paired episodes)
            rng, acc_root, acc_spec = stream(args.seed, "point eval", i), [], []
            for _ in range(args.eval_episodes):
                s, q = episode(eval_classes, rng)
                acc_root.append(accuracy(net, s, q))
                acc_spec.append(accuracy(tune, s, q))

            rows.append({
                "embedding": e.astype(np.float32), "fold": fold, "n_classes": len(ft_classes) + len(eval_classes),
                "root_pct": np.mean(acc_root), "spec_pct": np.mean(acc_spec),
                "gain_pp": np.mean(acc_spec) - np.mean(acc_root),
                "loss_first": np.mean(losses[:10]), "loss_last": np.mean(losses[-10:]),
                "delta_size": float(torch.sqrt(sum(d.square().sum() for d in delta.values()))),
                "grad_size": float(torch.sqrt(sum(g.square().sum() for g in grad.values()))),
                "delta_norm": torch.cat([delta[n].flatten() for n in norm_names]).cpu().numpy(),
                "grad_norm": torch.cat([grad[n].flatten() for n in norm_names]).cpu().numpy(),
                "adam_norm": torch.cat([adam[n].flatten() for n in norm_names]).cpu().numpy(),
                "delta_sketch": sketch(delta), "grad_sketch": sketch(grad), "adam_sketch": sketch(adam)})
            meta.append({"point": i, "fold": fold, "ft_classes": [f"{pool[c][0]}/{pool[c][1]}" for c in ft_classes],
                         "eval_classes": [f"{pool[c][0]}/{pool[c][1]}" for c in eval_classes]})
        tmp = out / f"points_{k:04d}.tmp.npz"
        np.savez(tmp, **{key: np.stack([np.asarray(r[key]) for r in rows]) for key in rows[0]})
        os.replace(tmp, npz)
        save_json(meta_file, meta)
        gains = [r["gain_pp"] for r in rows]
        log(f"Shard {k + 1}/{n_shards}: points {meta[0]['point']}-{meta[-1]['point']}, "
            f"mini-specialist gain on kept classes {np.mean(gains):+.2f} pp ({np.mean(np.array(gains) > 0):.0%} > 0)")


def unit(Y):
    return Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-12)


def mean_cos(A, B):
    return float(np.mean(np.sum(unit(A) * unit(B), axis=1)))


def mixes(metas):
    """Share of each source dataset among a point's fine-tuning classes (classes are "dataset/class")."""
    sources = sorted({c.split("/")[0] for m in metas for c in m["ft_classes"]})
    mix = np.zeros((len(metas), len(sources)))
    for r, m in enumerate(metas):
        for c in m["ft_classes"]:
            mix[r, sources.index(c.split("/")[0])] += 1 / len(m["ft_classes"])
    return mix


def pilot(args, out, sample, episode, loss_of, accuracy, net, tune, root, norm_names, sketch, pool):
    """Each point's mini-specialist trained twice (independent episodes), saved at several step counts."""
    steps = sorted(int(x) for x in args.pilot_steps.split(","))
    rows, meta = [], []
    for i in range(args.pilot_points):  # the same first points as the bank
        fold, ft_classes, eval_classes = sample(i)
        rng = stream(args.seed, "point eval", i)
        evals = [episode(eval_classes, rng) for _ in range(args.eval_episodes)]
        root_acc = float(np.mean([accuracy(net, s, q) for s, q in evals]))
        gains, dnorm, dsketch, exact, first = np.zeros((2, len(steps))), [], [], np.zeros(len(steps)), {}
        for r in range(2):
            tune.load_state_dict(root)
            tune.train()
            optimizer = torch.optim.Adam(tune.parameters(), lr=args.ft_lr)
            rng, norms, sketches = stream(args.seed, "pilot ft", i, r), [], []
            for step in range(1, steps[-1] + 1):
                optimizer.zero_grad(set_to_none=True)
                loss_of(tune, *episode(ft_classes, rng)).backward()
                torch.nn.utils.clip_grad_norm_(tune.parameters(), 10)
                optimizer.step()
                if step in steps:
                    j = steps.index(step)
                    tune.eval()
                    delta = {n: p.detach() - root[n] for n, p in tune.named_parameters()}
                    gains[r, j] = np.mean([accuracy(tune, s, q) for s, q in evals]) - root_acc
                    norms.append(torch.cat([delta[n].flatten() for n in norm_names]).cpu().numpy())
                    sketches.append(sketch(delta))
                    flat = torch.cat([d.flatten() for d in delta.values()])
                    if r == 0:
                        first[step] = flat
                    else:  # exact cosine of the two runs' full changes, to validate the sketch
                        exact[j] = float(F.cosine_similarity(flat, first[step], dim=0))
                    tune.train()
            dnorm.append(np.stack(norms))
            dsketch.append(np.stack(sketches))
        rows.append({"fold": fold, "root_pct": root_acc, "gain_pp": gains, "delta_norm": np.stack(dnorm),
                     "delta_sketch": np.stack(dsketch), "exact_cos": exact})
        meta.append({"point": i, "fold": fold, "ft_classes": [f"{pool[c][0]}/{pool[c][1]}" for c in ft_classes],
                     "eval_classes": [f"{pool[c][0]}/{pool[c][1]}" for c in eval_classes]})
        del evals, first
        if (i + 1) % 10 == 0:
            log(f"Pilot: {i + 1}/{args.pilot_points} points")
    np.savez(out / "pilot.npz", steps=np.array(steps),
             **{key: np.stack([np.asarray(r[key]) for r in rows]) for key in rows[0]})
    save_json(out / "pilot.json", meta)
    pilot_report(args, out)


def pilot_report(args, out):
    z = np.load(out / "pilot.npz")
    meta = json.loads((out / "pilot.json").read_text())
    steps, gain = z["steps"].tolist(), z["gain_pp"]
    P = len(meta)
    mix = unit(mixes(meta))
    sim = mix @ mix.T
    np.fill_diagonal(sim, -np.inf)
    similar = np.argsort(-sim, axis=1)[:, :5]  # the 5 points with the most similar dataset mix
    off = ~np.eye(P, dtype=bool)
    report = {"points": P, "steps": steps, "by_step": []}
    print(f"\nPilot: {P} points, each mini-specialist trained twice with independent episodes.")
    print("gain = mini-specialist vs root on the point's kept classes (both runs); "
          "same = cosine between the two runs of one point;")
    print("other = between different points; similar mix = between points with the most similar dataset mix;")
    print("specific = after removing the mean direction (the general move). Repeatable if same >> other.\n")
    print(f"{'steps':>5s} {'gain':>6s} {'>0':>5s} | {'part':12s} {'same':>6s} {'other':>6s} | "
          f"{'same spec':>9s} {'other spec':>10s} {'similar mix':>11s}")
    for j, s in enumerate(steps):
        row = {"steps": s, "gain_pp": round(float(gain[:, :, j].mean()), 3),
               "share_gain_above_0": round(float((gain[:, :, j] > 0).mean()), 3)}
        parts = {"norm layers": z["delta_norm"][:, :, j], "all weights": z["delta_sketch"][:, :, j].reshape(P, 2, -1)}
        for part, D in parts.items():
            U0, U1 = unit(D[:, 0].astype(np.float64)), unit(D[:, 1].astype(np.float64))
            m = np.concatenate([U0, U1]).mean(0)
            C = U0 @ U1.T
            R0, R1 = unit(U0 - m), unit(U1 - m)
            Cs = R0 @ R1.T
            row[part] = {"same": round(float(np.diag(C).mean()), 3), "other": round(float(C[off].mean()), 3),
                         "same_specific": round(float(np.diag(Cs).mean()), 3),
                         "other_specific": round(float(Cs[off].mean()), 3),
                         "similar_mix_specific": round(float(np.take_along_axis(Cs, similar, 1).mean()), 3)}
            v = row[part]
            first = part == "norm layers"
            s_txt = str(s) if first else ""
            g_txt = f"{row['gain_pp']:+.2f}" if first else ""
            p_txt = f"{row['share_gain_above_0']:.0%}" if first else ""
            print(f"{s_txt:>5s} {g_txt:>6s} {p_txt:>5s} | {part:12s} {v['same']:+6.3f} "
                  f"{v['other']:+6.3f} | {v['same_specific']:+9.3f} {v['other_specific']:+10.3f} "
                  f"{v['similar_mix_specific']:+11.3f}")
        sk = parts["all weights"]
        sketch_cos = np.sum(unit(sk[:, 0].astype(np.float64)) * unit(sk[:, 1].astype(np.float64)), 1)
        row["exact_vs_sketch_cos"] = {"exact": round(float(z["exact_cos"][:, j].mean()), 3),
                                      "sketch": round(float(sketch_cos.mean()), 3),
                                      "max_abs_diff": round(float(np.abs(sketch_cos - z["exact_cos"][:, j]).max()), 3)}
        report["by_step"].append(row)
    print("\nSketch check (all weights, cosine between the two runs): " + "; ".join(
        f"{r['steps']} steps exact {r['exact_vs_sketch_cos']['exact']:+.3f} vs sketch "
        f"{r['exact_vs_sketch_cos']['sketch']:+.3f}" for r in report["by_step"]))
    save_json(out / "pilot_report.json", report)
    log("Saved to", out)


def task2vec_sqdist(Fp):
    """Squared Task2Vec distances between all rows of Fp (cosine of a/(a+b) and b/(a+b)), chunked."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.as_tensor(Fp, dtype=torch.float32, device=device)
    P = len(X)
    chunk = max(1, int(5e7 // (P * X.shape[1])))
    D = torch.empty(P, P)
    for s in range(0, P, chunk):
        a, b = X[s:s + chunk, None, :], X[None, :, :]
        total = a + b + 1e-12
        an, bn = a / total, b / total
        D[s:s + chunk] = (1 - (an * bn).sum(-1) / (an.norm(dim=-1) * bn.norm(dim=-1) + 1e-12)).cpu()
    D = ((D + D.T) / 2).clamp_min(0).double().numpy()
    np.fill_diagonal(D, 0)
    return D ** 2


def check(args, out):
    shards = sorted(p for p in out.glob("points_*.npz") if not p.name.endswith(".tmp.npz")
                    and p.with_suffix(".json").is_file())
    if not shards:
        raise FileNotFoundError(f"No finished shards in {out}")
    data = [np.load(p) for p in shards]
    cat = lambda key: np.concatenate([d[key] for d in data])
    fold, E = cat("fold"), cat("embedding").astype(np.float64)
    gain, root_pct, spec_pct = cat("gain_pp"), cat("root_pct"), cat("spec_pct")
    P = len(fold)
    good = gain >= args.min_gain if args.min_gain is not None else np.ones(P, bool)
    ds, gs = cat("delta_sketch").astype(np.float64), cat("grad_sketch").astype(np.float64)
    targets = {
        "specialist, norm layers": unit(cat("delta_norm").astype(np.float64)),
        "specialist, all weights": unit(ds.reshape(P, -1)),
        "specialist, layers 1-3": unit(ds[:, :3].reshape(P, -1)),
        "root gradient, norm layers": unit(cat("grad_norm").astype(np.float64)),
        "root gradient, all weights": unit(gs.reshape(P, -1)),
    }
    metas = [m for p in shards for m in json.loads(p.with_suffix(".json").read_text())]
    has_adam = "adam_sketch" in data[0].files
    if has_adam:
        targets["Adam gradient, norm layers"] = unit(cat("adam_norm").astype(np.float64))
        targets["Adam gradient, all weights"] = unit(cat("adam_sketch").astype(np.float64).reshape(P, -1))
    inputs = {"embedding": E, "root gradient": unit(gs.reshape(P, -1)),
              "dataset mix": mixes(metas)}  # baseline: only which source datasets the classes come from
    if has_adam:
        inputs["Adam gradient"] = targets["Adam gradient, all weights"]
    if args.task2vec is not None:
        t2v_dir = out / ("task2vec" + (f"_{args.task2vec}" if args.task2vec else ""))
        files = [t2v_dir / p.name.replace("points_", "task2vec_") for p in shards]
        missing = [f.name for f in files if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"Task2Vec missing for {len(missing)} shards in {t2v_dir} (first: {missing[0]})")
        tv = [np.load(f) for f in files]
        if not np.array_equal(np.concatenate([t["point"] for t in tv]), [m["point"] for m in metas]):
            raise ValueError("Task2Vec points do not match the bank's points")
        saved_ns = [int(n) for n in tv[0]["Ns"]]
        t2v_n = args.task2vec_n or max(saved_ns)
        if t2v_n not in saved_ns:
            raise ValueError(f"--task2vec-n {t2v_n} not saved; available: {saved_ns}")
        Fp = np.concatenate([t["fisher"][:, saved_ns.index(t2v_n)] for t in tv]).astype(np.float64)
        log(f"Task2Vec input: N = {t2v_n} episodes per point; computing {P} x {P} Task2Vec distances")
        inputs[f"task2vec N={t2v_n}"] = {"sqdist": task2vec_sqdist(Fp)}
    folds = sorted(set(fold.tolist()))
    lambdas = [1e-3, 1e-2, 1e-1, 1.0, 10.0]

    def sqdist(A, B):
        return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T, 0)

    def prepare(X, a, b):
        """Standardize on a, RBF kernel (median bandwidth), eigendecomposition for fast ridge solves."""
        if isinstance(X, dict):  # precomputed squared distances (Task2Vec): same kernel and kNN on them
            ia, ib = np.flatnonzero(a), np.flatnonzero(b)
            Daa, Dba = X["sqdist"][np.ix_(ia, ia)], X["sqdist"][np.ix_(ib, ia)]
            sub = stream(args.seed, "bandwidth").choice(len(ia), min(len(ia), 500), replace=False)
            d = Daa[np.ix_(sub, sub)]
            gamma = 1.0 / np.median(d[d > 0])
            w, V = np.linalg.eigh(np.exp(-gamma * Daa))
            return {"a": a, "b": b, "w": w, "V": V, "KV": np.exp(-gamma * Dba) @ V,
                    "nearest": np.argsort(Dba, axis=1)[:, :10]}
        mu, sd = X[a].mean(0), X[a].std(0) + 1e-8
        Xa, Xb = (X[a] - mu) / sd, (X[b] - mu) / sd
        sub = Xa[stream(args.seed, "bandwidth").choice(len(Xa), min(len(Xa), 500), replace=False)]
        d = sqdist(sub, sub)
        gamma = 1.0 / np.median(d[d > 0])
        w, V = np.linalg.eigh(np.exp(-gamma * sqdist(Xa, Xa)))
        nearest = np.argsort(sqdist(Xb, Xa), axis=1)[:, :10]
        return {"a": a, "b": b, "w": w, "V": V, "KV": np.exp(-gamma * sqdist(Xb, Xa)) @ V, "nearest": nearest}

    def krr(fit, Y, lams):
        mu = Y[fit["a"]].mean(0)
        proj = fit["V"].T @ (Y[fit["a"]] - mu)
        return {lam: mu + fit["KV"] @ (proj / (fit["w"] + lam)[:, None]) for lam in lams}

    # 1. Are the mini-specialists real? (root vs mini-specialist on the point's kept classes)
    q = lambda x: [round(float(v), 2) for v in np.percentile(x, [10, 50, 90])]
    report = {"points": P, "folds": len(folds), "min_gain": args.min_gain, "points_kept": int(good.sum()),
              "specialists": {"root_pct": round(float(root_pct.mean()), 2), "spec_pct": round(float(spec_pct.mean()), 2),
                              "gain_pp_mean": round(float(gain.mean()), 2), "gain_pp_p10_p50_p90": q(gain),
                              "share_gain_above_0": round(float((gain > 0).mean()), 3),
                              "share_gain_at_least_3": round(float((gain >= 3).mean()), 3)},
              "own_gradient_vs_specialist": {}, "prediction": []}
    for kind in ("root gradient", "Adam gradient"):
        for part in ("norm layers", "all weights"):
            if f"{kind}, {part}" not in targets:
                continue
            Yd, Yg = targets[f"specialist, {part}"][good], targets[f"{kind}, {part}"][good]
            report["own_gradient_vs_specialist"][f"{kind}, {part}"] = {
                "cos": round(mean_cos(Yg, Yd), 3),
                "cos_specific": round(mean_cos(Yg - Yg.mean(0), Yd - Yd.mean(0)), 3)}

    # 2. Can held-out points' directions be predicted? Learned from kept (good) points of the other folds;
    #    scored on all held-out points and on the held-out points that pass the gain filter.
    sums = {}
    for iname, X in inputs.items():
        for f in folds:
            tr, te = (fold != f) & good, fold == f
            inner = folds[(folds.index(f) + 1) % len(folds)]
            outer_fit = prepare(X, tr, te)
            inner_fit = prepare(X, tr & (fold != inner), (fold == inner) & good)
            for tname, Y in targets.items():
                if "gradient" in tname and "gradient" in iname:
                    continue
                inner_preds = krr(inner_fit, Y, lambdas)
                best = max(lambdas, key=lambda lam: mean_cos(inner_preds[lam], Y[inner_fit["b"]]))
                mu = Y[tr].mean(0)
                pred = {"mean": np.tile(mu, (int(te.sum()), 1)),
                        "knn": Y[tr][outer_fit["nearest"]].mean(1),
                        "krr": krr(outer_fit, Y, [best])[best]}
                actual = Y[te]
                for subset, mask in (("all", np.ones(int(te.sum()), bool)), ("kept", good[te])):
                    if not mask.any():
                        continue
                    scores = {m: mean_cos(v[mask], actual[mask]) for m, v in pred.items()}
                    scores.update({f"{m}_specific": mean_cos(pred[m][mask] - mu, actual[mask] - mu)
                                   for m in ("knn", "krr")})
                    base_err = np.square(pred["mean"][mask] - actual[mask]).sum(1).mean()
                    scores.update({f"{m}_error_reduction": 1 - np.square(pred[m][mask] - actual[mask]).sum(1).mean()
                                   / base_err for m in ("knn", "krr")})
                    acc = sums.setdefault((subset, tname, iname), {m: 0.0 for m in scores} | {"n": 0})
                    for m, v in scores.items():
                        acc[m] += v * mask.sum()
                    acc["n"] += int(mask.sum())
    for (subset, tname, iname), acc in sums.items():
        n = acc.pop("n")
        report["prediction"].append({"held_out": subset, "target": tname, "input": iname, "n": n,
                                     **{m: round(v / n, 3) for m, v in acc.items()}})
    name = "check" + ("" if args.min_gain is None else f"_mingain{args.min_gain:g}")
    if args.task2vec is not None:
        name += "_task2vec" + (f"_{args.task2vec}" if args.task2vec else "")
    name += ".json"
    save_json(out / name, report)

    s = report["specialists"]
    print(f"\nPoints: {P} in {len(folds)} class folds.")
    print(f"Mini-specialist vs root on the points' kept (new) classes: root {s['root_pct']:.2f}%, "
          f"specialist {s['spec_pct']:.2f}%, gain {s['gain_pp_mean']:+.2f} pp "
          f"(10/50/90%: {s['gain_pp_p10_p50_p90']}); gain > 0: {s['share_gain_above_0']:.0%}, "
          f">= 3 pp: {s['share_gain_at_least_3']:.0%}")
    if args.min_gain is not None:
        print(f"Gain filter: only points with gain >= {args.min_gain:g} pp are learned from: "
              f"{report['points_kept']} of {P}")
    print("Own root gradient vs own specialist delta (cosine; specific = after removing the mean directions):")
    for part, v in report["own_gradient_vs_specialist"].items():
        print(f"  {part:28s} cos {v['cos']:+.3f}   specific {v['cos_specific']:+.3f}")
    for subset in ("all", "kept"):
        rows = [r for r in report["prediction"] if r["held_out"] == subset]
        if not rows or (subset == "kept" and args.min_gain is None):
            continue
        label = "all held-out points" if subset == "all" else f"held-out points with gain >= {args.min_gain:g} pp"
        print(f"\nPredicting directions of {label} (cosine with the actual direction; leave one class fold out):")
        print(f"{'target':28s} {'input':14s} {'mean':>7s} {'knn':>7s} {'krr':>7s} {'knn spec':>9s} {'krr spec':>9s} "
              f"{'knn err-':>9s} {'krr err-':>9s}")
        for r in rows:
            print(f"{r['target']:28s} {r['input']:14s} {r['mean']:+7.3f} {r['knn']:+7.3f} {r['krr']:+7.3f} "
                  f"{r['knn_specific']:+9.3f} {r['krr_specific']:+9.3f} "
                  f"{r['knn_error_reduction']:+9.1%} {r['krr_error_reduction']:+9.1%}")
    print("\nmean = the general move only; knn/krr = predicted from the input; spec = only the part beyond the "
          "general move (0 = the input tells nothing specific); err- = squared error reduction vs the mean "
          "(> 0 = better than the general move).")
    log("Saved to", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py (root, splits)")
    parser.add_argument("--phase", choices=["pilot", "bank", "check", "both"], default="both")
    parser.add_argument("--pilot-points", type=int, default=50)
    parser.add_argument("--pilot-steps", default="25,50,100", help="Step counts saved in the pilot")
    parser.add_argument("--points", type=int, default=2000, help="Can be raised later to extend the bank")
    parser.add_argument("--classes", default="15,20", help="Min,max classes per point")
    parser.add_argument("--sampling", choices=["neighborhood", "random"], default="neighborhood")
    parser.add_argument("--pool", default="test,val",
                        help="Class partitions of the training datasets to draw from (the root never trained on these)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--ft-steps", type=int, default=100)
    parser.add_argument("--ft-lr", type=float, default=1e-4)
    parser.add_argument("--grad-episodes", type=int, default=10)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--sketch-dim", type=int, default=2048, help="Sketch size per block (4 blocks)")
    parser.add_argument("--shard", type=int, default=100)
    parser.add_argument("--seed", type=int, default=None, help="Default: the study's seed")
    parser.add_argument("--tag", default="")
    parser.add_argument("--min-gain", type=float, default=None,
                        help="Check only: learn only from points whose mini-specialist gained at least this (pp)")
    parser.add_argument("--task2vec", nargs="?", const="", default=None,
                        help="Check only: add the points' Task2Vec vectors (point_task2vec.py) as an input; "
                             "optional value: that run's --tag")
    parser.add_argument("--task2vec-n", type=int, default=None, help="Check only: N of the Task2Vec vectors")
    args = parser.parse_args()

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    if args.seed is None:
        args.seed = settings["seed"]
    out = study / ("point_bank" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(exist_ok=True)
    save_json(out / "settings.json", {**{k: getattr(args, k) for k in (
        "seed", "classes", "sampling", "pool", "folds", "sketch_dim", "eval_episodes")},
        "centering": "fold"}, match=True)
    if args.phase == "pilot":
        save_json(out / "settings_pilot.json", {k: getattr(args, k) for k in ("ft_lr", "pilot_points", "pilot_steps")},
                  match=True)
    if args.phase in ("bank", "both"):
        save_json(out / "settings_bank.json", {k: getattr(args, k) for k in ("ft_lr", "ft_steps", "grad_episodes")},
                  match=True)

    if args.phase in ("pilot", "bank", "both"):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = json.loads(args.config.read_text())
        cfg["shot"] = settings["shot"]
        keys = split["train"]
        album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
        parts = args.pool.split(",")
        pool = [(k, c) for k in sorted(keys) for p in parts for c in classes[k][p] if c in album.indices[k]]
        log(f"Pool: {len(pool)} classes from {len(keys)} training datasets ({args.pool} classes); "
            f"{args.points} points of {args.classes} classes, {args.folds} class folds")
        root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
        build(args, out, cfg, album, pool, root, device, "pilot" if args.phase == "pilot" else "bank")
    if args.phase in ("check", "both"):
        check(args, out)


if __name__ == "__main__":
    main()
