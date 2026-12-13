"""Ground-truth transfer B: FO-Proto-MAML from scratch on a target alone, or on a target plus one source dataset.

Uses the study folder of root_study.py (--study: settings.json, class_split.json, split.json, init.pt) and its
config (--config, e.g. balanced_10shot.json: shot, query, eval_way, eval_shot, inner_steps, inner_lr, outer_lr,
episodes_per_update).

    B_{i->j} = acc_j(theta_{j+i}) - acc_j(theta_j)

  alone run  (target j)          every training episode from j's train classes
  pair run   (target j, source i) per update, episodes alternate j, i, j, i, ... (50/50 with 2 episodes per update)
Both start from the study's init.pt (the fresh init the root used) and train with FO-Proto-MAML: per episode,
--inner-steps / cfg inner_steps SGD steps (cfg inner_lr) on the support set from a prototype-initialized linear
head, then the query loss at the adapted weights, first-order (learner.py's scheme, here for any way and shot).
Training episodes are 5-way with the config's shot; checkpoints and scores use variable episodes (episodes.py).

  checkpoint  every --validate-every updates on --val-episodes variable episodes of j's val classes (the same
              episodes for every run of target j); step 0 is a candidate; stop after --patience checks without
              improvement, at most --updates updates (specialist_study.train_model)
  score       --test-episodes fixed variable episodes of j's test classes, the same for every run of target j,
              adapted with the same inner loop: so alone and pair runs of j are paired episode by episode

--targets: comma-separated datasets, or train / val / test / all (roles from split.json); alone runs for each.
--pairs: comma-separated target:source pairs (e.g. MD_6:MD_5_BIS); pair runs for each, needs the target's alone
run for B (it is trained first if missing, unless --skip-alone: then another process trains it and the report
shows B once it exists). --seed-tag changes the training episode streams (a second seed for a
pair's sign check); the init, checkpoint and score episodes stay the same.
Test datasets may be trained and scored (their own-alone results are the final control), but they must not be used
to choose screens, pairs or thresholds: the report marks their role.

Outputs in <study>/pair_transfer[_<seed-tag>]/ (resumable per run):
  models/<target>__<source or alone>.pt          the checkpoint (specialist_study format: model, step, val_pct, history)
  episodes/<target>__<source or alone>.csv       accuracy (%) and way/shot of every score episode
  report.csv                                     per run: role, best step, val, test accuracy; per pair: B with 95% CI
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.func import functional_call
from torch.nn import functional as F

import specialist_study
from episodes import Album, stream
from learner import new_encoder
from run import paired_difference, save_json
from specialist_study import episode_shape, log, query_targets, train_model


def protomaml(encoder, initial, support, query, cfg, training=False):
    """First-order Proto-MAML on one episode of any way and shot (class-major support and query).

    The head starts from the prototypes (w = 2c, b = -|c|^2), the backbone and head take cfg["inner_steps"] SGD
    steps (cfg["inner_lr"]) on the support set; the query loss at the adapted weights is returned. With training=True
    the loss carries first-order gradients to the initial backbone and the prototype path, as in learner.classify.
    """
    way, shot = episode_shape(len(support), len(query), cfg)
    ys = torch.arange(way, device=support.device).repeat_interleave(shot)
    with torch.set_grad_enabled(training):
        features = functional_call(encoder, initial, (support,))
        prototypes = features.reshape(way, shot, -1).mean(1)
        weight, bias = 2 * prototypes, -prototypes.square().sum(1)

    fast = {k: p.detach().requires_grad_() for k, p in initial.items()}
    w, b = weight.detach().requires_grad_(), bias.detach().requires_grad_()
    for _ in range(cfg["inner_steps"]):
        with torch.enable_grad():
            logits = F.linear(functional_call(encoder, fast, (support,)), w, b)
            grads = torch.autograd.grad(F.cross_entropy(logits, ys), (*fast.values(), w, b))
        lr = cfg["inner_lr"]
        with torch.no_grad():
            fast = {k: (p - lr * g).requires_grad_() for (k, p), g in zip(fast.items(), grads)}
            w = (w - lr * grads[-2]).requires_grad_()
            b = (b - lr * grads[-1]).requires_grad_()

    with torch.set_grad_enabled(training):
        if training:  # first-order: the adaptation's displacement is a constant, the prototype path stays
            fast = {k: initial[k] + (p - initial[k]).detach() for k, p in fast.items()}
            w = weight + (w - weight).detach()
            b = bias + (b - bias).detach()
        logits = F.linear(functional_call(encoder, fast, (query,)), w, b)
        targets = query_targets(len(query), cfg, query.device)
        loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite query loss")
        accuracy = (logits.detach().argmax(1) == targets).float().mean().item() * 100
    return loss, accuracy


def protomaml_step(model, optimizer, batches, cfg):
    """One FO-Proto-MAML update over a batch of episodes (replaces specialist_study.STEP for train_model)."""
    optimizer.zero_grad(set_to_none=True)
    params = dict(model.named_parameters())
    total = 0.0
    for support, query, _ in batches:
        loss, _ = protomaml(model, params, support, query, cfg, training=True)
        (loss / cfg["episodes_per_update"]).backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10, error_if_nonfinite=True)
    optimizer.step()
    return total / cfg["episodes_per_update"]


def score_episodes(net, album, cfg, key, partition, rng, episodes, device):
    """Accuracy (%), way and shot of each variable episode, adapted with the inner loop."""
    params = {k: v.detach() for k, v in net.named_parameters()}
    rows = []
    for _ in range(episodes):
        support, query, meta = album.episode(key, partition, rng, device, variable=True)
        rows.append((protomaml(net, params, support, query, cfg)[1], meta["way"], meta["shot"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--targets", default="", help="Alone runs: datasets, or train / val / test / all")
    parser.add_argument("--pairs", default="", help="Pair runs: comma-separated target:source")
    parser.add_argument("--updates", type=int, default=5000, help="Maximum updates per run")
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--val-episodes", type=int, default=50, help="Variable episodes of the target's val classes")
    parser.add_argument("--test-episodes", type=int, default=200, help="Variable episodes of the target's test classes")
    parser.add_argument("--lr", type=float, default=None, help="Outer Adam learning rate (default: the config's outer_lr)")
    parser.add_argument("--seed-tag", default="", help="Second seed: other training episode streams, own folder")
    parser.add_argument("--skip-alone", action="store_true",
                        help="Do not train missing alone runs of pair targets (another process is training them); "
                             "B is reported once the alone run exists")
    args = parser.parse_args()
    # specialist_study.train_model reads index 0 for a non-root model
    args.updates, args.every, args.patience = ((args.updates,) * 2, (args.validate_every,) * 2, (args.patience,) * 2)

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
    lr = args.lr if args.lr is not None else cfg["outer_lr"]

    def expand(text):
        out = []
        for item in (t.strip() for t in text.split(",") if t.strip()):
            out += sorted(k for k in role if item == "all" or role[k] == item) if item in ("train", "val", "test", "all") else [item]
        unknown = sorted(set(out) - set(role))
        if unknown:
            raise ValueError(f"Unknown datasets: {unknown}")
        return list(dict.fromkeys(out))

    targets = expand(args.targets)
    pairs = []
    for item in (t.strip() for t in args.pairs.split(",") if t.strip()):
        target, _, source = item.partition(":")
        if not source or target == source or {target, source} - set(role):
            raise ValueError(f"Bad pair {item!r}: use target:source with two different known datasets")
        pairs.append((target, source))
    for target, _ in pairs:  # B needs the target's alone run
        if target not in targets and not args.skip_alone:
            targets.append(target)
    if not targets and not pairs:
        raise ValueError("Give --targets and/or --pairs")

    out = study / ("pair_transfer" + (f"_{args.seed_tag}" if args.seed_tag else ""))
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "episodes").mkdir(exist_ok=True)
    save_json(out / "settings.json", {"learner": "fo-proto-maml", "inner_steps": cfg["inner_steps"],
                                      "inner_lr": cfg["inner_lr"], "outer_lr": lr,
                                      "episodes_per_update": cfg["episodes_per_update"], "updates": args.updates[0],
                                      "validate_every": args.every[0], "patience": args.patience[0],
                                      "val_episodes": args.val_episodes, "test_episodes": args.test_episodes,
                                      "seed": seed, "seed_tag": args.seed_tag, "start": "study init.pt"}, match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keys = sorted(role)
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]
    init = torch.load(study / "init.pt", map_location=device, weights_only=True)["model"]
    net = new_encoder(device)
    specialist_study.STEP = protomaml_step  # train_model's update rule
    stream_tag = ["pair train"] + ([args.seed_tag] if args.seed_tag else [])
    log(f"FO-Proto-MAML from init.pt: {len(targets)} alone runs, {len(pairs)} pair runs; lr {lr}, "
        f"{cfg['inner_steps']} inner steps at {cfg['inner_lr']}, up to {args.updates[0]} updates")

    def run(target, source):
        name = f"{target}__{source or 'alone'}"
        path = out / "episodes" / f"{name}.csv"
        if path.is_file():
            return
        mix = [target] if source is None else [target, source]

        def sampler(step):
            for j in range(cfg["episodes_per_update"]):
                pos = (step - 1) * cfg["episodes_per_update"] + j
                key = mix[pos % len(mix)]
                yield album.episode(key, "train", stream(seed, *stream_tag, name, pos), device)

        def validate(model):
            model.eval()
            rows = score_episodes(model, album, cfg, target, "val", stream(seed, "pair val", target),
                                  args.val_episodes, device)
            model.train()
            return float(np.mean([r[0] for r in rows]))

        saved = train_model(name, net, init, lr, cfg, args, device, out / "models" / f"{name}.pt", sampler, validate)
        net.load_state_dict(saved["model"])
        net.eval()
        rows = score_episodes(net, album, cfg, target, "test", stream(seed, "pair test", target),
                              args.test_episodes, device)
        temp = path.with_suffix(".tmp.csv")
        pd.DataFrame(rows, columns=["accuracy", "way", "shot"]).round(4).to_csv(temp, index=False)
        os.replace(temp, path)
        log(f"{name} ({role[target]}): best step {saved['step']}, val {saved['val_pct']:.2f}%, "
            f"test {np.mean([r[0] for r in rows]):.2f}%")

    for target in targets:
        run(target, None)
    for target, source in pairs:
        run(target, source)

    # ---------------- report over every finished run in the folder ----------------
    report = []
    for csv in sorted((out / "episodes").glob("*.csv")):
        if csv.name.endswith(".tmp.csv"):
            continue
        target, _, source = csv.stem.partition("__")
        # other runtimes write into the same folder on Drive: a run whose files cannot be read here (not synced
        # yet, or lost when Drive was full) is left out of this report instead of stopping it
        try:
            saved = torch.load(out / "models" / f"{csv.stem}.pt", map_location="cpu", weights_only=True)
            acc = pd.read_csv(csv)["accuracy"].values
        except Exception as error:
            log(f"Report: skipping {csv.stem} ({type(error).__name__}: {error})")
            continue
        row = {"target": target, "source": source, "target_role": role[target],
               "source_role": role.get(source, ""), "best_step": int(saved["step"]),
               "val_pct": float(saved["val_pct"]), "test_pct": float(acc.mean())}
        alone = out / "episodes" / f"{target}__alone.csv"
        try:
            alone_acc = pd.read_csv(alone)["accuracy"].values if source != "alone" and alone.is_file() else None
        except Exception as error:
            log(f"Report: no B for {csv.stem} ({type(error).__name__}: {error})")
            alone_acc = None
        if alone_acc is not None and len(alone_acc) == len(acc):
            d = paired_difference(acc, alone_acc, stream(seed, "bootstrap pair", csv.stem))
            row.update({"B_pp": d["mean_pp"], "ci_low": d["ci95_pp"][0], "ci_high": d["ci95_pp"][1],
                        "sign": int(d["ci95_pp"][0] > 0) - int(d["ci95_pp"][1] < 0)})
        report.append(row)
    table = pd.DataFrame(report)
    table.round(3).to_csv(out / "report.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print("\n" + table.round(2).to_string(index=False))
    log("Saved to", out)


if __name__ == "__main__":
    main()
