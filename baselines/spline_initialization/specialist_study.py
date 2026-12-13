"""Generalist vs. specialist study on all 30 Meta-Album datasets in one run.

Every dataset is split by classes (seeded): train / val / test (default 60% / 10% / 30%,
at least 5 classes each). All models share ONE initialization and use the same learner
(--learner: ProtoNet by default, or first-order Proto-MAML):

  root          the generalist, trained from the shared init on the train classes of all 30 datasets
  30 specialists trained on the train classes of one dataset each, starting either from the
                shared init or from the trained root (--specialist-start, default: root)

Checkpoints are selected on the val classes (early stopping with patience). Step 0, the
starting weights, is always a candidate, so a kept model is never worse than its starting
point on val. Then, on the test classes, with paired episodes:

  main          init / root / own specialist / uniform average of the 30 specialists
  cross         every specialist and the root on every dataset (30 x 31 matrix)
  interpolation accuracy along (1 - a) * root + a * specialist on its own dataset
  weights       norms, distances and cosines of all 31 models (from init and from root)
  embeddings    root-feature support embeddings per dataset (train and test classes)

The run is resumable: finished models and finished phases are reused when it restarts.
Shared files (class split, init, root, root embeddings) go to
<output>/specialist_study/<learner>_seed<seed>_<shot>shot/, and everything that depends on the
specialists to its subfolder specialists_from_<start>/, so both starts can sit side by side.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call
from torch.nn import functional as F

from episodes import Album, stream
from learner import classify, embedding, mix, new_encoder
from run import optimize_episodes, paired_difference, save_json, save_state

BLOCKS = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")


def episode_shape(n_support, n_query, cfg):
    """(way, shot) of an episode from its support and query sizes; queries per class are cfg["query"]."""
    way, rest = divmod(n_query, cfg["query"])
    if rest or way < 1 or n_support % way:
        raise ValueError(f"Episode sizes {n_support} support / {n_query} query do not fit {cfg['query']} queries per class")
    return way, n_support // way


def protonet_logits(features, cfg, n_support=None):
    """Negative squared distances of the query features to the class prototypes.

    Support and query are class-major (class 0's images first). Without n_support the episode is 5-way with
    cfg["shot"] shots (the original fixed protocol); with n_support, way and shot follow from the sizes, so any
    way and shot work.
    """
    if n_support is None:
        way, shot = 5, cfg["shot"]
    else:
        way, shot = episode_shape(n_support, len(features) - n_support, cfg)
    support, query = features[:way * shot], features[way * shot:]
    prototypes = support.reshape(way, shot, -1).mean(1)
    return -(query[:, None, :] - prototypes[None, :, :]).square().sum(-1)


def query_targets(n_query, cfg, device):
    """Class labels of a class-major query set with cfg["query"] images per class."""
    return torch.arange(n_query // cfg["query"], device=device).repeat_interleave(cfg["query"])


def protonet_step(model, optimizer, batches, cfg):
    """One ProtoNet update over a batch of episodes (any way and shot)."""
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for support, query, _ in batches:
        logits = protonet_logits(model(torch.cat([support, query])), cfg, n_support=len(support))
        targets = query_targets(len(query), cfg, logits.device)
        loss = F.cross_entropy(logits, targets)
        (loss / cfg["episodes_per_update"]).backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return total / cfg["episodes_per_update"]


@torch.no_grad()
def protonet_score(net, params, support, query, cfg):
    """Nearest-prototype classification with the given weights (any way and shot); returns (loss, accuracy %)."""
    logits = protonet_logits(functional_call(net, params, (torch.cat([support, query]),)), cfg,
                             n_support=len(support))
    targets = query_targets(len(query), cfg, logits.device)
    loss = F.cross_entropy(logits, targets)
    return loss, (logits.argmax(1) == targets).float().mean().item() * 100


# Set in main() from --learner: how a model is scored on an episode and how it is updated.
SCORE, STEP = protonet_score, protonet_step


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def split_classes(album, keys, seed, test_fraction, val_fraction):
    split = {}
    for key in keys:
        classes = sorted(album.classes[key]["outer"])
        stream(seed, "class split", key).shuffle(classes)
        n_test = max(5, round(test_fraction * len(classes)))
        n_val = max(5, round(val_fraction * len(classes)))
        if len(classes) - n_test - n_val < 5:
            raise ValueError(f"{key}: {len(classes)} classes are too few for a train/val/test split")
        split[key] = {"test": sorted(classes[:n_test]), "val": sorted(classes[n_test:n_test + n_val]),
                      "train": sorted(classes[n_test + n_val:])}
        album.classes[key] = split[key]
    return split


def accuracy_on(net, params, album, cfg, key, partition, rng_name, seed, episodes, device):
    rng = stream(seed, rng_name, key)
    scores = []
    for _ in range(episodes):
        support, query, _ = album.episode(key, partition, rng, device)
        scores.append(SCORE(net, params, support, query, cfg)[1])
    return float(np.mean(scores))


def train_model(name, net, start_state, lr, cfg, args, device, path, sampler, validate):
    """Adam training from start_state with validation (step 0 included), patience and resumable progress."""
    if path.is_file():
        saved = torch.load(path, map_location=device, weights_only=True)
        log(f"{name}: loaded (best step {saved['step']}, val {saved['val_pct']:.2f}%)")
        return saved
    # AGM_PROGRESS_DIR (e.g. /content/agm_progress in Colab) keeps the large mid-run checkpoints (model, Adam
    # state and best weights, saved at every check) on the runtime's own disk: on Drive each overwrite and the
    # final delete send a copy to the trash, which fills the Drive. The cost: a run cut off by a disconnect
    # restarts from step 0 in a new runtime. Unset, they stay next to the model as before.
    progress_dir = os.environ.get("AGM_PROGRESS_DIR")
    if progress_dir:
        progress = Path(progress_dir) / path.parent.parent.name / (path.stem + "_progress.pt")
        progress.parent.mkdir(parents=True, exist_ok=True)
    else:
        progress = path.with_name(path.stem + "_progress.pt")
    net.load_state_dict(start_state)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    start, best, best_step, waited, history, best_state = 0, -1.0, 0, 0, [], None
    if not progress.is_file():
        # The starting weights are the first candidate.
        best = validate(net)
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        history.append({"step": 0, "val_pct": best, "train_loss": float("nan")})
        log(f"{name}: step 0 val {best:.2f}%")
    else:
        saved = torch.load(progress, map_location=device, weights_only=True)
        net.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best, best_step, waited, history = (saved["step"], saved["best"], saved["best_step"],
                                                   saved["waited"], saved["history"])
        best_state = saved["best_state"]
        log(f"{name}: resuming at step {start}")
    updates, every, patience = args.updates[name == "root"], args.every[name == "root"], args.patience[name == "root"]
    losses = []
    for step in range(start + 1, updates + 1):
        losses.append(STEP(net, optimizer, sampler(step), cfg))
        if step % every and step != updates:
            continue
        score = validate(net)
        history.append({"step": step, "val_pct": score, "train_loss": float(np.mean(losses))})
        losses = []
        if score > best:
            best, best_step, waited = score, step, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
        log(f"{name}: step {step}/{updates} loss {history[-1]['train_loss']:.3f} "
            f"val {score:.2f}% (best {best:.2f}% at {best_step})")
        stop = waited >= patience
        if not stop and step != updates:
            save_state(progress, {"model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                                  "best": best, "best_step": best_step, "waited": waited,
                                  "history": history, "best_state": best_state})
        if stop:
            log(f"{name}: early stop after {patience} checks without improvement")
            break
    saved = {"model": best_state, "step": best_step, "val_pct": best, "history": history}
    save_state(path, saved)
    progress.unlink(missing_ok=True)
    return saved


def flat(state, prefix=None):
    return torch.cat([v.flatten().float().cpu() for k, v in state.items()
                      if v.is_floating_point() and (prefix is None or k.split(".")[0] == prefix)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--shot", type=int, choices=[1, 5], default=5)
    parser.add_argument("--seed", type=int, default=93, help="Shared init, class split and episodes")
    parser.add_argument("--learner", choices=["protonet", "protomaml"], default="protonet")
    parser.add_argument("--test-fraction", type=float, default=0.3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--root-updates", type=int, default=15000)
    parser.add_argument("--root-validate-every", type=int, default=500)
    parser.add_argument("--root-patience", type=int, default=6)
    parser.add_argument("--specialist-updates", type=int, default=3000)
    parser.add_argument("--specialist-validate-every", type=int, default=200)
    parser.add_argument("--specialist-patience", type=int, default=5)
    parser.add_argument("--specialist-start", choices=["root", "init"], default="root",
                        help="Start specialists from the trained root or from the shared init")
    parser.add_argument("--specialist-lr", type=float, default=1e-4, help="Adam learning rate for specialists")
    parser.add_argument("--specialist-val-episodes", type=int, default=100, help="Val episodes per specialist check")
    parser.add_argument("--val-episodes", type=int, default=20, help="Per dataset per root check")
    parser.add_argument("--test-episodes", type=int, default=200, help="Per dataset, main comparison")
    parser.add_argument("--cross-episodes", type=int, default=40, help="Per dataset for the 30 x 31 matrix; 0 skips")
    parser.add_argument("--interp-episodes", type=int, default=20, help="Per dataset per alpha; 0 skips")
    parser.add_argument("--embed-episodes", type=int, default=50, help="Support sets per dataset and partition")
    parser.add_argument("--tag", default="", help="Suffix for the specialists folder, to keep runs with other settings apart")
    args = parser.parse_args()
    global SCORE, STEP
    SCORE, STEP = ((protonet_score, protonet_step) if args.learner == "protonet"
                   else (classify, optimize_episodes))
    # Index 1 = root, index 0 = specialist.
    args.updates = (args.specialist_updates, args.root_updates)
    args.every = (args.specialist_validate_every, args.root_validate_every)
    args.patience = (args.specialist_patience, args.root_patience)

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = args.shot
    domain_of = {key: domain for domain, keys in cfg["domains"].items() for key in keys}
    keys = sorted(domain_of)
    out = args.output / "specialist_study" / f"{args.learner}_seed{args.seed}_{args.shot}shot"
    sub = out / (f"specialists_from_{args.specialist_start}" + (f"_{args.tag}" if args.tag else ""))
    (sub / "specialists").mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("config", "data", "output", "updates", "every", "patience", "tag")}
    settings.update({k: cfg[k] for k in ("query", "inner_steps", "inner_lr", "outer_lr", "episodes_per_update")})
    # The shared folder may come from an earlier run: only the settings that shape the split, init and root must match.
    shared_keys = ("shot", "seed", "learner", "test_fraction", "val_fraction", "root_updates", "root_validate_every",
                   "root_patience", "val_episodes", "query", "outer_lr", "episodes_per_update")
    shared = {k: settings[k] for k in shared_keys}
    if (out / "settings.json").is_file():
        before = json.loads((out / "settings.json").read_text())
        changed = {k: (before.get(k), v) for k, v in shared.items() if before.get(k) != v}
        if changed:
            raise ValueError(f"{out} was made with different root settings (old, new): {changed}")
    else:
        save_json(out / "settings.json", shared)
    save_json(sub / "settings.json", settings, match=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    split = split_classes(album, keys, args.seed, args.test_fraction, args.val_fraction)
    save_json(out / "class_split.json", split, match=True)
    log(f"{len(keys)} datasets loaded on {device}")

    torch.manual_seed(args.seed)
    net = new_encoder(device)
    if (out / "init.pt").is_file():
        init = torch.load(out / "init.pt", map_location=device, weights_only=True)["model"]
    else:
        init = {k: v.detach().clone() for k, v in net.state_dict().items()}
        save_state(out / "init.pt", {"model": init})

    # ---------------- training ----------------
    def root_sampler(step):
        for j in range(cfg["episodes_per_update"]):
            pos = (step - 1) * cfg["episodes_per_update"] + j
            cycle, index = divmod(pos, len(keys))
            key = str(stream(args.seed, "root order", cycle).permutation(keys)[index])
            yield album.episode(key, "train", stream(args.seed, "root train", pos), device)

    def root_validate(model):
        model.eval()
        params = dict(model.named_parameters())
        score = float(np.mean([accuracy_on(model, params, album, cfg, k, "val", "val", args.seed,
                                           args.val_episodes, device) for k in keys]))
        model.train()
        return score

    root = train_model("root", net, init, cfg["outer_lr"], cfg, args, device, out / "root.pt", root_sampler,
                       root_validate)
    specialist_start = root["model"] if args.specialist_start == "root" else init
    bank, info = {}, {}
    for i, key in enumerate(keys):
        def sampler(step, key=key):
            for j in range(cfg["episodes_per_update"]):
                pos = (step - 1) * cfg["episodes_per_update"] + j
                yield album.episode(key, "train", stream(args.seed, "specialist train", key, pos), device)

        def validate(model, key=key):
            model.eval()
            score = accuracy_on(model, dict(model.named_parameters()), album, cfg, key, "val", "val",
                                args.seed, args.specialist_val_episodes, device)
            model.train()
            return score

        log(f"Specialist {i + 1}/{len(keys)}: {key} (from {args.specialist_start})")
        saved = train_model(key, net, specialist_start, args.specialist_lr, cfg, args, device,
                            sub / "specialists" / f"{key}.pt", sampler, validate)
        bank[key] = saved["model"]
        info[key] = {"best_step": saved["step"], "val_pct": saved["val_pct"]}
    net.eval()
    root_params = root["model"]
    uniform = mix(bank, keys, np.full(len(keys), 1 / len(keys)))

    # ---------------- main comparison ----------------
    main_csv = sub / "main_episodes.csv"
    arms = ["init", "root", "own", "uniform_specialists"]
    if main_csv.is_file():
        main = pd.read_csv(main_csv)
        log("Main comparison: loaded")
    else:
        rows, z_test = [], {}
        for key in keys:
            rng = stream(args.seed, "test", key)
            fixed = {"init": init, "root": root_params, "own": bank[key], "uniform_specialists": uniform}
            for e in range(args.test_episodes):
                support, query, meta = album.episode(key, "test", rng, device)
                row = {"dataset": key, "domain": domain_of[key], "episode": e, "classes": json.dumps(meta["classes"])}
                for arm, params in fixed.items():
                    loss, acc = SCORE(net, params, support, query, cfg)
                    row[f"{arm}_acc"], row[f"{arm}_loss"] = acc, loss.item()
                rows.append(row)
            log(f"Main comparison: {key} done")
        main = pd.DataFrame(rows)
        main.to_csv(main_csv, index=False)

    # ---------------- cross matrix ----------------
    cross_csv = sub / "cross_matrix_accuracy.csv"
    if args.cross_episodes and not cross_csv.is_file():
        cols = ["root", *keys]
        matrix = pd.DataFrame(index=keys, columns=cols, dtype=float)
        for key in keys:
            rng = stream(args.seed, "cross", key)
            scores = {c: [] for c in cols}
            for _ in range(args.cross_episodes):
                support, query, _ = album.episode(key, "test", rng, device)
                for c in cols:
                    scores[c].append(SCORE(net, root_params if c == "root" else bank[c], support, query, cfg)[1])
            matrix.loc[key] = {c: np.mean(v) for c, v in scores.items()}
            log(f"Cross matrix: {key} done")
        matrix.round(3).to_csv(cross_csv)
        matrix[keys].sub(matrix["root"], axis=0).round(3).to_csv(sub / "cross_matrix_gain_over_root.csv")

    # ---------------- interpolation root -> own specialist ----------------
    interp_csv = sub / "interpolation_root_to_specialist.csv"
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    if args.interp_episodes and not interp_csv.is_file():
        table = {}
        for key in keys:
            rng = stream(args.seed, "interpolation", key)
            episodes = [album.episode(key, "test", rng, device)[:2] for _ in range(args.interp_episodes)]
            table[key] = {}
            for a in alphas:
                params = {k: (1 - a) * root_params[k] + a * bank[key][k] if root_params[k].is_floating_point()
                          else root_params[k] for k in root_params}
                table[key][f"alpha_{a}"] = float(np.mean([SCORE(net, params, s, q, cfg)[1] for s, q in episodes]))
            log(f"Interpolation: {key} done")
        pd.DataFrame(table).T.round(3).to_csv(interp_csv)

    # ---------------- embeddings ----------------
    emb_path = out / "embeddings_root.npz"
    if not emb_path.is_file():
        root_net = new_encoder(device)
        root_net.load_state_dict(root_params)
        root_net.eval()
        z = {}
        for part in ("train", "test"):
            per_dataset = []
            for k in keys:
                rng = stream(args.seed, "embed", part, k)
                per_dataset.append(np.stack([embedding(root_net, album.episode(k, part, rng, device)[0])
                                             for _ in range(args.embed_episodes)]))
            z[part] = np.stack(per_dataset)
        np.savez_compressed(emb_path, z_train=z["train"], z_test=z["test"], datasets=np.array(keys))
        del root_net
    emb = np.load(emb_path)
    knots = emb["z_train"].mean(1)

    # ---------------- weights ----------------
    # All weight geometry comes from one Gram matrix, so only one copy of the 32 models is held.
    names = ["init", "root", *keys]
    states = {"init": init, "root": root_params, **bank}
    size = flat(init).numel()
    vectors = torch.empty(len(names), size)
    for i, n in enumerate(names):
        vectors[i] = flat(states[n])
    gram = torch.zeros(len(names), len(names), dtype=torch.float64)
    for start in range(0, size, 1 << 22):
        chunk = vectors[:, start:start + (1 << 22)].double()
        gram += chunk @ chunk.T
    del vectors, chunk
    gram = gram.numpy()

    def centered(ref):  # Gram matrix of (theta - theta_ref)
        return gram - gram[:, [ref]] - gram[[ref], :] + gram[ref, ref]

    def cosines(g):
        norm = np.sqrt(np.clip(np.diag(g), 1e-30, None))
        return g / np.outer(norm, norm), norm

    sq = np.diag(gram)
    distance = np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2 * gram, 0, None))
    cos_init, norm_init = cosines(centered(0))
    cos_root, norm_root = cosines(centered(1))
    pd.DataFrame(distance, index=names, columns=names).round(3).to_csv(sub / "weights_distance.csv")
    pd.DataFrame(cos_init[1:, 1:], index=names[1:], columns=names[1:]).round(4).to_csv(
        sub / "weights_cosine_from_init.csv")
    pd.DataFrame(cos_root[2:, 2:], index=keys, columns=keys).round(4).to_csv(sub / "weights_cosine_from_root.csv")
    blocks = {}
    for n in names[1:]:
        blocks[n] = {b: float((flat(states[n], b) - flat(init, b)).norm()) for b in BLOCKS}
    pd.DataFrame(blocks).T.round(3).to_csv(sub / "weights_block_norm_from_init.csv")
    index = {n: i for i, n in enumerate(names)}

    # ---------------- per-dataset report ----------------
    cross_gain = pd.read_csv(sub / "cross_matrix_gain_over_root.csv", index_col=0) if args.cross_episodes else None
    interp = pd.read_csv(interp_csv, index_col=0) if args.interp_episodes else None
    knot_dist = np.linalg.norm(knots[:, None] - knots[None], axis=-1)
    report = []
    for i, key in enumerate(keys):
        g = main[main.dataset == key]
        diff = paired_difference(g["own_acc"].values, g["root_acc"].values, stream(args.seed, "bootstrap", key))
        row = {"dataset": key, "domain": domain_of[key], "train_classes": len(split[key]["train"]),
               "val_classes": len(split[key]["val"]), "test_classes": len(split[key]["test"]),
               "specialist_best_step": info[key]["best_step"], "specialist_val_pct": info[key]["val_pct"],
               **{f"{arm}_pct": g[f"{arm}_acc"].mean() for arm in arms},
               "own_minus_root_pp": diff["mean_pp"], "ci_low": diff["ci95_pp"][0], "ci_high": diff["ci95_pp"][1],
               "norm_specialist_from_init": float(norm_init[index[key]]),
               "norm_specialist_from_root": float(norm_root[index[key]]),
               "cos_specialist_root_from_init": float(cos_init[index[key], 1]),
               "nearest_dataset_root_z": keys[int(np.argsort(knot_dist[i])[1])],
               "nearest_dataset_dist": float(np.sort(knot_dist[i])[1])}
        if cross_gain is not None:
            others = cross_gain.loc[key].drop(key)
            row.update({"best_other_specialist": others.idxmax(), "best_other_gain_pp": others.max()})
        if interp is not None:
            row.update({c: interp.loc[key, c] for c in interp.columns})
        report.append(row)
    report = pd.DataFrame(report)
    report.round(3).to_csv(sub / "report_per_dataset.csv", index=False)
    summary = {
        "specialist_start": args.specialist_start,
        "root_best_step": root["step"], "root_val_pct": root["val_pct"],
        "specialists_kept_at_step_0": int((report.specialist_best_step == 0).sum()),
        "mean_pct": {arm: float(report[f"{arm}_pct"].mean()) for arm in arms},
        "specialist_better_significant": int((report.ci_low > 0).sum()),
        "specialist_worse_significant": int((report.ci_high < 0).sum()),
        "datasets": len(keys),
    }
    save_json(sub / "summary.json", summary)
    show = ["dataset", "domain", "train_classes", "specialist_best_step", "init_pct", "root_pct", "own_pct",
            "uniform_specialists_pct", "own_minus_root_pp", "ci_low", "ci_high", "norm_specialist_from_root"]
    if cross_gain is not None:
        show += ["best_other_specialist", "best_other_gain_pp"]
    with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 250):
        print("\nPer dataset (test classes):")
        print(report[show].sort_values("own_minus_root_pp", ascending=False).round(2).to_string(index=False))
    print("\nSummary:", json.dumps(summary, indent=2))
    log("Saved to", sub)


if __name__ == "__main__":
    main()
