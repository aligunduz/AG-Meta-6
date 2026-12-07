"""Anchor bank: K starting points trained for adaptability, on top of the continued root (roadmap idea 5).

Uses the root, split and class split of an unseen_study.py run (--study) and its continued root (--continued,
learned_init.py --conditioning continued). The base theta_b (--base: the root by default, or the continued root) stays
frozen; anchor k adds a low-rank residual to every conv layer:

    theta_k = theta_b + Delta_k,     Delta_k = { A_{k,l} B_{k,l} }_l,     A_{k,l}: out x rank,  B_{k,l}: rank x (in*kh*kw)

Base. The continued root was trained (and early-stopped) on the same pool the anchors train on, so residuals on top
of it only overfit (the first K=1 runs: best step 0 at every rank). From the root, every run, K=1 included, learns from
that pool as the continued root did, and the continued root is the external reference.

Every training dataset d belongs to one anchor a(d). An update draws one training dataset (uniformly), takes
--tasks-per-update tasks from it and trains only its anchor on the post-adaptation query loss:

    min_{Delta_1..Delta_K}  sum_d  E_{tau ~ d}  L_Q( U_m(theta_{a(d)}, S_tau) )

  task     support: --adapt-episodes episodes from the dataset's train classes; query: one episode from its test
           classes (the classes the continued root trained on), as in the evaluation protocol (adapt on some
           classes, score on new ones)
  m = 0    plain ProtoNet loss of the query episode at the anchor (screening run)
  m > 0    U_m = m Adam steps (lr --inner-lr, one support episode per step, cycling) on ALL weights from the anchor;
           first-order: the query-loss gradient at the adapted weights is applied to the anchor's residual
  penalty  optional (--norm-penalty lambda): + lambda * sum_l ||Delta_{k,l}||^2 / (||W_{b,l}||^2 + 1e-8) for the anchor
           being trained, which keeps each anchor near the base relative to every layer's own size

Assignment. At the start: random and balanced (seeded). At every check: each anchor's post-adaptation query loss on
every training dataset is measured on --assign-tasks tasks of their own stream ("anchor assign", independent of the
training stream "anchor train"), and the balanced assignment (each anchor at most ceil(16/K) datasets) that
minimizes the total loss is solved exactly (linear assignment).

Validation (on the 6 val datasets, post-adaptation accuracy with the same m): every val dataset picks its anchor on
--val-tasks tasks of one stream ("anchor choose") and is scored on --val-tasks tasks of another ("anchor score").
  cross-fitted  mean score of the picked anchors          (the checkpoint is chosen on this)
  oracle        mean of the best anchor's score per dataset, picked on the score stream itself (upper bound)
  fixed         the best single anchor for all val datasets, on the score stream
  base          the base itself (no residual), on the same score tasks
  continued     the continued root, on the same score tasks
Every stream except the initial assignment is the same for every run (K, rank, m, base), so validation and assignment
numbers are paired across runs.
Training always runs --updates updates (matched total budget); --patience > 0 stops early instead.

Logged at every check (history.json, loss_matrix.csv, geometry.csv): the dataset x anchor loss and accuracy matrix,
the assignment and how many datasets changed anchor, updates received by each anchor, residual norms, pairwise
distances and cosines between the anchors' residuals, the relative size of every layer's residual
rho_{k,l} = ||Delta_{k,l}|| / ||W_{b,l}|| (rho.csv; mean and max in the log), and the validation numbers above.
Residual checkpoints at every check (checkpoints/step_XXXXXX.pt, small: only A and B) for trajectories.

Outputs in <study>/anchor_bank/K<K>_r<rank>_m<m>_<base>[_<tag>]/: anchor_<k>.pt for the chosen checkpoint (full weights in
the specialists' format, for transfer_table.py --extra-starts and --bank). --export-step S writes the anchors of
checkpoint S to step_S/anchor_<k>.pt instead, without training. Resumable.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from episodes import Album, stream
from learner import new_encoder
from run import save_json, save_state
from specialist_study import log, protonet_logits, protonet_step
from transfer_table import load_start


class AnchorBank(nn.Module):
    """K low-rank residuals on the conv layers of a frozen base."""

    def __init__(self, base, conv_names, k, rank, init_std, seed):
        super().__init__()
        self.names, self.k = conv_names, k
        self.shapes = [base[n].shape for n in conv_names]
        device = base[conv_names[0]].device
        self.A, self.B = nn.ModuleList(), nn.ModuleList()
        for i in range(k):
            g = torch.Generator().manual_seed(seed * 1000 + i)  # every anchor its own, reproducible start
            self.A.append(nn.ParameterList([nn.Parameter(
                (torch.randn(s[0], rank, generator=g) / rank ** 0.5).to(device)) for s in self.shapes]))
            self.B.append(nn.ParameterList([nn.Parameter(
                (torch.randn(rank, int(np.prod(s[1:])), generator=g) * init_std).to(device)) for s in self.shapes]))

    def delta(self, i):
        return {n: (self.A[i][j] @ self.B[i][j]).view(self.shapes[j]) for j, n in enumerate(self.names)}

    def params(self, i, base):
        d = self.delta(i)
        return {n: base[n] + d[n] if n in d else base[n] for n in base}


def balanced_assignment(loss, cap):
    """Datasets (rows) to anchors (columns), each anchor at most cap datasets, minimal total loss."""
    rows, cols = linear_sum_assignment(np.repeat(loss, cap, axis=1))
    out = np.empty(len(loss), dtype=int)
    out[rows] = cols // cap
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--continued", required=True, type=Path, help="The continued root's model.pt")
    parser.add_argument("--k", type=int, required=True, help="Number of anchors")
    parser.add_argument("--rank", type=int, default=8, help="Residual rank per conv layer, per anchor")
    parser.add_argument("--m", type=int, default=0, help="Adaptation steps inside the objective (0 = plain ProtoNet)")
    parser.add_argument("--inner-lr", type=float, default=1e-4, help="Adam lr of the adaptation steps")
    parser.add_argument("--adapt-episodes", type=int, default=5, help="Support episodes per task (m > 0)")
    parser.add_argument("--base", choices=["root", "continued"], default="root", help="The frozen base of the anchors")
    parser.add_argument("--lr", type=float, default=3e-4, help="Adam lr of the residuals")
    parser.add_argument("--norm-penalty", type=float, default=0.0, help="Weight of the relative-norm penalty (0 = off)")
    parser.add_argument("--init-std", type=float, default=1e-3, help="Std of B at the start (A ~ N(0, 1/rank))")
    parser.add_argument("--updates", type=int, default=3000, help="Total updates (matched across runs)")
    parser.add_argument("--tasks-per-update", type=int, default=4)
    parser.add_argument("--check-every", type=int, default=100, help="Updates between assignment + validation")
    parser.add_argument("--assign-tasks", type=int, default=8, help="Tasks per training dataset per assignment")
    parser.add_argument("--val-tasks", type=int, default=30, help="Tasks per val dataset per stream (choose, score)")
    parser.add_argument("--patience", type=int, default=0, help="Checks without improvement before stopping; 0 = never")
    parser.add_argument("--tag", default="")
    parser.add_argument("--export-step", type=int, default=None, help="Export the anchors of this checkpoint only")
    args = parser.parse_args()

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    class_split = json.loads((study / "class_split.json").read_text())
    seed, train_keys, val_keys = settings["seed"], sorted(split["train"]), split["val"]
    name = f"K{args.k}_r{args.rank}_m{args.m}_{args.base}" + (f"_{args.tag}" if args.tag else "")
    out = study / "anchor_bank" / name
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    run_settings = {k: v for k, v in vars(args).items() if k not in ("config", "data", "study", "export_step")}
    run_settings.update({"continued": str(args.continued), "seed": seed, "shot": settings["shot"],
                         "query": settings["query"]})
    save_json(out / "settings.json", run_settings, match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
    continued = {k: v.detach() for k, v in load_start(args.continued, root, device).items()}
    base = {k: v.detach() for k, v in root.items()} if args.base == "root" else continued
    net, tune = new_encoder(device), new_encoder(device)
    net.load_state_dict(base)
    net.eval()
    conv_names = [n for n, p in net.named_parameters() if p.dim() == 4]
    base_norm = {n: float(base[n].norm()) for n in conv_names}
    bank = AnchorBank(base, conv_names, args.k, args.rank, args.init_std, seed)
    log(f"{name}: base {args.base}, {args.k} anchor(s), rank {args.rank}: {sum(p.numel() for p in bank.parameters()):,} trainable numbers "
        f"({sum(p.numel() for p in bank.parameters()) // args.k:,} per anchor) on {len(conv_names)} conv layers")

    def export(state, step, val, history, folder):
        bank.load_state_dict(state)
        folder.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            for i in range(args.k):
                weights = {n: v.detach().clone() for n, v in bank.params(i, base).items()}
                save_state(folder / f"anchor_{i}.pt", {"model": weights, "step": step, "val_pct": val,
                                                       "history": history})
        log(f"{name}: anchors of step {step} saved to {folder}")

    if args.export_step is not None:
        saved = torch.load(out / "checkpoints" / f"step_{args.export_step:06d}.pt", map_location=device,
                           weights_only=True)
        export(saved["bank"], args.export_step, saved["val"]["crossfit"], [], out / f"step_{args.export_step}")
        return

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}")
    cfg_one = {**cfg, "episodes_per_update": 1}
    loaded = sorted(set(train_keys) | set(val_keys))
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in loaded}}, {"source": [], "validation": loaded, "test": []})
    for k in loaded:
        album.classes[k] = class_split[k]
    targets = torch.arange(5, device=device).repeat_interleave(cfg["query"])
    cap = math.ceil(len(train_keys) / args.k)

    def task(key, rng):
        """(support episodes from the train classes, query episode from the test classes)."""
        support = [album.episode(key, "train", rng, device)[:2] for _ in range(args.adapt_episodes)] if args.m else []
        return support, album.episode(key, "test", rng, device)[:2]

    def adapt(start, support):
        """m Adam steps on all weights from start; returns the adapted network."""
        tune.load_state_dict(start)
        tune.train()
        optimizer = torch.optim.Adam(tune.parameters(), lr=args.inner_lr)
        for i in range(args.m):
            s, q = support[i % len(support)]
            protonet_step(tune, optimizer, [(s, q, None)], cfg_one)
        return tune

    @torch.no_grad()
    def evaluate(i, t):
        """(query loss, accuracy %) of anchor i (or of the given weights) after adaptation on task t."""
        support, (s, q) = t
        params = i if isinstance(i, dict) else bank.params(i, base)
        if args.m:
            with torch.enable_grad():  # the adaptation steps need gradients
                model = adapt({n: v.detach() for n, v in params.items()}, support)
            model.eval()
            logits = protonet_logits(model(torch.cat([s, q])), cfg)
        else:
            logits = protonet_logits(functional_call(net, params, (torch.cat([s, q]),)), cfg)
        return F.cross_entropy(logits, targets).item(), (logits.argmax(1) == targets).float().mean().item() * 100

    def measure(check):
        """Loss and accuracy of every anchor on every training dataset, on the assignment stream."""
        loss, acc = np.zeros((len(train_keys), args.k)), np.zeros((len(train_keys), args.k))
        for d, key in enumerate(train_keys):
            rng = stream(seed, "anchor assign", key, check)
            for _ in range(args.assign_tasks):
                t = task(key, rng)
                for i in range(args.k):
                    l, a = evaluate(i, t)
                    loss[d, i] += l / args.assign_tasks
                    acc[d, i] += a / args.assign_tasks
        return loss, acc

    def scores(key, stream_name, with_refs):
        """Accuracy of every anchor (then the base and the continued root) on --val-tasks tasks of one val stream."""
        rng = stream(seed, stream_name, key)
        acc = np.zeros(args.k + 2)
        for _ in range(args.val_tasks):
            t = task(key, rng)
            for i in range(args.k):
                acc[i] += evaluate(i, t)[1] / args.val_tasks
            if with_refs:
                acc[-2] += evaluate(base, t)[1] / args.val_tasks
                if args.base == "root":
                    acc[-1] += evaluate(continued, t)[1] / args.val_tasks
        if with_refs and args.base == "continued":
            acc[-1] = acc[-2]
        return acc

    base_score = None

    def validate():
        nonlocal base_score
        choose = np.stack([scores(k, "anchor choose", False)[:args.k] for k in val_keys])
        full = np.stack([scores(k, "anchor score", base_score is None) for k in val_keys])
        if base_score is None:
            base_score = full[:, args.k:].copy()  # base, continued (fixed weights: measured once)
        score = full[:, :args.k]
        picked = choose.argmax(1)
        rows = np.arange(len(val_keys))
        return {"crossfit": float(score[rows, picked].mean()), "oracle": float(score.max(1).mean()),
                "fixed": float(score.mean(0).max()), "fixed_anchor": int(score.mean(0).argmax()),
                "base": float(base_score[:, 0].mean()), "continued": float(base_score[:, 1].mean()),
                "picked": dict(zip(val_keys, picked.tolist())),
                "per_anchor": score.mean(0).round(3).tolist()}

    @torch.no_grad()
    def geometry():
        deltas = [torch.cat([v.flatten() for v in bank.delta(i).values()]) for i in range(args.k)]
        norms = [float(d.norm()) for d in deltas]
        pairs = [{"i": i, "j": j, "cos": float(F.cosine_similarity(deltas[i], deltas[j], dim=0)),
                  "distance": float((deltas[i] - deltas[j]).norm())}
                 for i in range(args.k) for j in range(i + 1, args.k)]
        rho = [{n: float(v.norm()) / base_norm[n] for n, v in bank.delta(i).items()} for i in range(args.k)]
        return norms, pairs, rho

    optimizer = torch.optim.Adam(bank.parameters(), lr=args.lr)
    progress = out / "progress.pt"
    if progress.is_file():
        saved = torch.load(progress, map_location=device, weights_only=False)
        bank.load_state_dict(saved["bank"])
        optimizer.load_state_dict(saved["optimizer"])
        start, assign, counts, history = saved["step"], np.array(saved["assign"]), np.array(saved["counts"]), saved["history"]
        best, best_step, best_state, waited, base_score = (saved["best"], saved["best_step"], saved["best_state"],
                                                           saved["waited"], saved["base_score"])
        log(f"{name}: resuming at step {start}")
    else:
        start, counts, history, waited = 0, np.zeros(args.k, dtype=int), [], 0
        order = stream(seed, "anchor initial assignment", args.k).permutation(len(train_keys))
        assign = np.empty(len(train_keys), dtype=int)
        assign[order] = np.arange(len(train_keys)) % args.k  # random and balanced
        best, best_step, best_state = -1.0, 0, None

    def check(step):
        nonlocal assign, best, best_step, best_state, waited
        bank.eval()
        loss, acc = measure(step)
        new = balanced_assignment(loss, cap)
        changed = int((new != assign).sum())
        val = validate()
        norms, pairs, rho = geometry()
        rows = [{"step": step, "dataset": key, "anchor": i, "loss": loss[d, i], "acc": acc[d, i],
                 "assigned_before": int(assign[d] == i), "assigned_after": int(new[d] == i)}
                for d, key in enumerate(train_keys) for i in range(args.k)]
        pd.DataFrame(rows).round(4).to_csv(out / "loss_matrix.csv", mode="a", index=False,
                                           header=not (out / "loss_matrix.csv").is_file())
        pd.DataFrame([{"step": step, "i": i, "norm": n} for i, n in enumerate(norms)]
                     + [{"step": step, **p} for p in pairs]).round(5).to_csv(
            out / "geometry.csv", mode="a", index=False, header=not (out / "geometry.csv").is_file())
        pd.DataFrame([{"step": step, "anchor": i, "layer": n, "rho": v} for i, r in enumerate(rho) for n, v in r.items()]
                     ).round(6).to_csv(out / "rho.csv", mode="a", index=False, header=not (out / "rho.csv").is_file())
        rho_mean = [float(np.mean(list(r.values()))) for r in rho]
        rho_max = [float(np.max(list(r.values()))) for r in rho]
        assign = new
        history.append({"rho_mean": rho_mean, "rho_max": rho_max, "step": step, "val": val, "assign": dict(zip(train_keys, assign.tolist())),
                        "changed": changed, "updates_per_anchor": counts.tolist(),
                        "train_loss_assigned": float(loss[np.arange(len(train_keys)), assign].mean()),
                        "norms": norms, "pairs": pairs})
        save_json(out / "history.json", history)
        torch.save({"bank": bank.state_dict(), "assign": assign.tolist(), "counts": counts.tolist(), "val": val},
                   out / "checkpoints" / f"step_{step:06d}.pt")
        if val["crossfit"] > best:
            best, best_step, waited = val["crossfit"], step, 0
            best_state = {k: v.detach().clone() for k, v in bank.state_dict().items()}
        else:
            waited += 1
        cos = ", ".join(f"{p['i']}-{p['j']} {p['cos']:+.2f}" for p in pairs) or "-"
        log(f"{name}: step {step} | val crossfit {val['crossfit']:.2f}% oracle {val['oracle']:.2f}% "
            f"fixed {val['fixed']:.2f}% (anchor {val['fixed_anchor']}) base {val['base']:.2f}% "
            f"continued {val['continued']:.2f}% | "
            f"assignment changed {changed}/{len(train_keys)} sizes {np.bincount(assign, minlength=args.k).tolist()} "
            f"| updates {counts.tolist()} | norms {[round(n, 2) for n in norms]} "
            f"| rho mean {[round(r, 4) for r in rho_mean]} max {[round(r, 4) for r in rho_max]} | cos {cos}")
        bank.train()

    if start == 0:
        check(0)
    bank.train()
    losses = []
    for step in range(start + 1, args.updates + 1):
        rng = stream(seed, "anchor train", step)
        d = int(rng.integers(len(train_keys)))
        key, i = train_keys[d], int(assign[d])
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.tasks_per_update):
            support, (s, q) = task(key, rng)
            if args.m == 0:
                logits = protonet_logits(functional_call(net, bank.params(i, base), (torch.cat([s, q]),)), cfg)
                loss = F.cross_entropy(logits, targets)
                (loss / args.tasks_per_update).backward()
            else:  # first-order: the gradient at the adapted weights, applied to the anchor's residual
                with torch.no_grad():
                    start_weights = {n: v.detach() for n, v in bank.params(i, base).items()}
                model = adapt(start_weights, support)
                model.zero_grad(set_to_none=True)
                loss = F.cross_entropy(protonet_logits(model(torch.cat([s, q])), cfg), targets)
                loss.backward()
                grads = {n: p.grad.detach() for n, p in model.named_parameters() if n in bank.names}
                d_ = bank.delta(i)
                (sum((d_[n] * grads[n]).sum() for n in bank.names) / args.tasks_per_update).backward()
            losses.append(loss.item())
        if args.norm_penalty:
            d_ = bank.delta(i)
            (args.norm_penalty * sum(d_[n].square().sum() / (base_norm[n] ** 2 + 1e-8) for n in bank.names)).backward()
        torch.nn.utils.clip_grad_norm_(bank.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        counts[i] += 1
        if step % args.check_every and step != args.updates:
            continue
        log(f"{name}: step {step}/{args.updates} train query loss {np.mean(losses):.3f}")
        losses = []
        check(step)
        if args.patience and waited >= args.patience:
            log(f"{name}: early stop after {args.patience} checks without improvement")
            break
        if step != args.updates:
            torch.save({"bank": bank.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                        "assign": assign.tolist(), "counts": counts.tolist(), "history": history, "best": best,
                        "best_step": best_step, "best_state": best_state, "waited": waited,
                        "base_score": base_score}, progress)

    summary = {"best_step": best_step, "val_crossfit": best, "updates_per_anchor": counts.tolist(),
               "final_assign": dict(zip(train_keys, assign.tolist())),
               "val_at_best": next(h["val"] for h in history if h["step"] == best_step)}
    save_json(out / "summary.json", summary)
    export(best_state, best_step, best, [{"step": h["step"], "val_pct": h["val"]["crossfit"]} for h in history], out)
    progress.unlink(missing_ok=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
