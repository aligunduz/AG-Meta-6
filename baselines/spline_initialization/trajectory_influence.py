"""Trajectory influence (TracIn with Adam's preconditioner): along the all-source training path, how much did each
source's updates lower or raise a target's val loss? A cheap harm screen, judged against the pairwise ground truth B.

The uniform all-source FO-Proto-MAML run (subset_training.py --mix uniform, set "all") is replayed from init.pt with
the same episode streams (the cycle order of --trajectory's run, repeat --rep). Every target's all run trains on the
same 22 datasets in equal turns (only the order inside each cycle differs), so one replay serves every target. At
checkpoints s_c = 0, E, 2E, ... (E = --every) the script measures, at theta_c:

    G_j(theta_c)   mean FO-Proto-MAML loss gradient on --target-episodes 5-way episodes of target j's val classes
    g_i(theta_c)   mean FO-Proto-MAML loss gradient on --source-episodes 5-way episodes of dataset i's train classes
    P_c            Adam's preconditioner at step s_c: 1 / (sqrt(v_c / (1 - b2^s_c)) + eps)   (checkpoint 0 uses P_E)

and sums over the path up to target j's horizon H_j (the best step of its stored all model):

    help(i -> j) = sum_c E_c <G_j(theta_c), P_c g_i(theta_c)>,          E_c = min(E, H_j - s_c)

Under uniform mixing every update holds 1/|pool| of each dataset, so i's updates changed j's val loss by about
    dL_pred(i -> j) = -(lr / |pool|) * help(i -> j)          (first order; momentum and clipping ignored)
help > 0: i's steps lowered j's val loss (helpful); help < 0: they raised it (harmful).
Variants: adam_dot (above), sgd_dot (P = 1, plain TracIn), adam_cos and cos (per-checkpoint cosines, E_c-weighted
mean). Windows: the whole path and its thirds (early, middle, late of H_j). Every measurement uses two disjoint
halves of its episodes (a, b); the split-half Spearman of the help scores from a and from b says how much is noise.

Judged against B (pair_transfer/report.csv on test classes, val_check.csv on val classes) over sources i != j:
within-target Spearman, and the overlap of the k lowest-scored sources with the k harmful ones (B interval below 0;
chance k^2 / n). The old root screens on the same targets (transfer_screens/screens_long.csv: A, C, LogME) are
listed beside it. Rule (step 1 of the shadow-path idea): adam_dot over the whole path has mean Spearman with B on
test >= --rule-rho and flags more harmful sources than chance; only then is the Hessian correction worth adding.

Outputs in <study>/trajectory_influence/ (resumable: state.pt after every checkpoint):
  rows.csv      per checkpoint, target and dataset: dot products, cosines, gradient norms, losses
  scores.csv    per target, source, variant and window: help score, dL_pred (adam_dot), B on test and val
  vs_B.csv      per target, variant and window: Spearman with B, top overlap, chance, split-half Spearman
  summary.csv   mean over targets per variant and window
  check.csv     per target: predicted (sum over all 22 datasets) vs actual change of the val loss, checkpoint 0 to last
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episodes import Album, stream
from learner import new_encoder
from pair_transfer import protomaml, protomaml_step
from run import save_json
from specialist_study import log

VARIANTS = ("adam_dot", "sgd_dot", "adam_cos", "cos")
WINDOWS = ("all", "early", "middle", "late")


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def rank_corr(a, b):
    a, b = pd.Series(np.asarray(a, dtype=float)).rank(), pd.Series(np.asarray(b, dtype=float)).rank()
    return float(a.corr(b)) if len(a) > 2 else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--targets", default="ACT_40,DOG,PLT_VIL,TEX_ALOT", help="Targets with full rows of B")
    parser.add_argument("--trajectory", default="",
                        help="Whose uniform all run to replay (default: the first target with a stored one)")
    parser.add_argument("--rep", type=int, default=0, help="Repeat of the all run to replay")
    parser.add_argument("--every", type=int, default=100, help="E: updates between checkpoints")
    parser.add_argument("--source-episodes", type=int, default=8, help="Per dataset and checkpoint (two halves)")
    parser.add_argument("--target-episodes", type=int, default=16, help="Per target and checkpoint (two halves)")
    parser.add_argument("--horizon", type=int, default=0,
                        help="H for targets without a stored all model (default: the longest stored horizon)")
    parser.add_argument("--rule-rho", type=float, default=0.4)
    args = parser.parse_args()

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
    epu = cfg["episodes_per_update"]
    trained = study / "subset_training_uniform"
    uniform_settings = json.loads((trained / "settings.json").read_text())
    if uniform_settings.get("mix") != "uniform":
        raise ValueError(f"{trained} was not trained with --mix uniform")
    lr = uniform_settings["outer_lr"]
    for name in ("source_episodes", "target_episodes"):
        n = getattr(args, name)
        if n < 2 or n % 2:
            raise ValueError(f"--{name.replace('_', '-')} must be even and at least 2 (two halves)")

    plan = json.loads((trained / "plan.json").read_text())
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    if not targets or set(targets) - set(role):
        raise ValueError(f"Bad --targets: {args.targets}")
    tag = [f"rep{args.rep}"] if args.rep else []

    def stored(t):
        path = trained / "models" / f"{t}__all__r{args.rep}.pt"
        return path if path.is_file() and "all" in plan.get(t, {}) else None

    trajectory = args.trajectory or next((t for t in targets if stored(t)), "")
    if "all" not in plan.get(trajectory, {}):
        raise ValueError("--trajectory must be a target with an 'all' set in the uniform plan")
    pool = sorted([trajectory, *plan[trajectory]["all"]])
    for t in targets:
        if t not in pool:
            raise ValueError(f"{t} is not among the {len(pool)} datasets of {trajectory}'s all run")
        if "all" in plan.get(t, {}) and sorted([t, *plan[t]["all"]]) != pool:
            raise ValueError(f"{t}: its all set differs from {trajectory}'s")
    horizon = {t: int(torch.load(stored(t), map_location="cpu", weights_only=True)["step"])
               for t in targets if stored(t)}
    fallback = args.horizon or (max(horizon.values()) if horizon else 0)
    for t in targets:
        horizon.setdefault(t, fallback)
        if horizon[t] < args.every:
            raise ValueError(f"{t}: horizon {horizon[t]} is below --every (no stored all model? give --horizon)")
    points = list(range(0, max(horizon.values()), args.every))
    if len(points) < 2:
        raise ValueError("The longest horizon must exceed --every")

    out = study / "trajectory_influence"
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "settings.json", {"method": "trajectory influence (TracIn with Adam's preconditioner)",
                                      "replay_of": f"{trajectory}__all__r{args.rep}", "pool": pool,
                                      "targets": targets, "horizons": horizon, "every": args.every,
                                      "source_episodes": args.source_episodes,
                                      "target_episodes": args.target_episodes, "outer_lr": lr,
                                      "episodes_per_update": epu, "inner_steps": cfg["inner_steps"],
                                      "inner_lr": cfg["inner_lr"], "seed": seed}, match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in pool}}, {"source": [], "validation": pool, "test": []})
    for k in pool:
        album.classes[k] = dict(classes[k])
    net = new_encoder(device)
    names = [n for n, _ in net.named_parameters()]
    params = [p for _, p in net.named_parameters()]
    pdict = dict(net.named_parameters())
    sizes = [p.numel() for p in params]
    init = torch.load(study / "init.pt", map_location=device, weights_only=True)["model"]
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)  # as specialist_study.train_model
    b2, eps = optimizer.param_groups[0]["betas"][1], optimizer.param_groups[0]["eps"]

    def flat_params():
        return torch.cat([p.detach().reshape(-1) for p in params]).clone()

    @torch.no_grad()
    def set_flat(vec):
        offset = 0
        for p, n in zip(params, sizes):
            p.copy_(vec[offset:offset + n].view_as(p))
            offset += n

    def preconditioner():
        parts = []
        for p in params:
            state = optimizer.state[p]
            v_hat = state["exp_avg_sq"] / (1 - b2 ** float(state["step"]))
            parts.append((v_hat.sqrt() + eps).reciprocal().reshape(-1))
        return torch.cat(parts)

    def mean_grad(episodes):
        net.zero_grad(set_to_none=True)
        total = 0.0
        for support, query in episodes:
            loss, _ = protomaml(net, pdict, support, query, cfg, training=True)
            (loss / len(episodes)).backward()
            total += loss.item()
        return torch.cat([p.grad.reshape(-1) for p in params]), total / len(episodes)

    def draw(key, partition, label, half, n):
        """The same n episodes at every checkpoint (common random numbers across the path)."""
        rng = stream(seed, label, key, half)
        return [album.episode(key, partition, rng, device)[:2] for _ in range(n)]

    def train_batch(step):  # subset_training.py's uniform sampler of the replayed run
        for e in range(epu):
            pos = (step - 1) * epu + e
            cycle, index = divmod(pos, len(pool))
            key = str(stream(seed, "subset order", *tag, trajectory, "all", cycle).permutation(pool)[index])
            yield album.episode(key, "train", stream(seed, "subset source", *tag, key, cycle), device)

    def measure(s, P):
        net.train()
        half_t, half_s = args.target_episodes // 2, args.source_episodes // 2
        tg = {}
        for j in targets:
            ga, la = mean_grad(draw(j, "val", "trajectory target", "a", half_t))
            gb, lb = mean_grad(draw(j, "val", "trajectory target", "b", half_t))
            g = (ga + gb) / 2
            pg = P * g
            tg[j] = {"ra": ga, "rb": gb, "pa": P * ga, "pb": P * gb, "g": g, "pg": pg,
                     "gpg": float(torch.dot(g, pg)), "norm": float(g.norm()), "loss": (la + lb) / 2}
        found = []
        for d in pool:
            sa, la = mean_grad(draw(d, "train", "trajectory source", "a", half_s))
            sb, lb = mean_grad(draw(d, "train", "trajectory source", "b", half_s))
            g = (sa + sb) / 2
            gpg, gnorm = float(torch.dot(g, P * g)), float(g.norm())
            for j in targets:
                T = tg[j]
                adam, sgd = float(torch.dot(T["pg"], g)), float(torch.dot(T["g"], g))
                found.append({"step": s, "target": j, "source": d, "own": d == j,
                              "adam_dot": adam, "adam_dot_a": float(torch.dot(T["pa"], sa)),
                              "adam_dot_b": float(torch.dot(T["pb"], sb)),
                              "sgd_dot": sgd, "sgd_dot_a": float(torch.dot(T["ra"], sa)),
                              "sgd_dot_b": float(torch.dot(T["rb"], sb)),
                              "adam_cos": adam / math.sqrt(max(T["gpg"] * gpg, 1e-30)),
                              "cos": sgd / max(T["norm"] * gnorm, 1e-30),
                              "target_grad_norm": T["norm"], "source_grad_norm": gnorm,
                              "target_val_loss": T["loss"], "source_train_loss": (la + lb) / 2})
            del sa, sb, g
        del tg
        net.zero_grad(set_to_none=True)
        return found

    # ---------------- replay with checkpoints ----------------
    state_path, rows_path = out / "state.pt", out / "rows.csv"
    if state_path.is_file() and rows_path.is_file():
        state = torch.load(state_path, map_location=device, weights_only=True)
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step = int(state["step"])
        rows = pd.read_csv(rows_path).to_dict("records")
        log(f"Resuming the replay at step {step}")
    else:
        net.load_state_dict(init)
        step, rows = 0, []
    done = {int(r["step"]) for r in rows}
    log(f"Trajectory influence: replay {trajectory}__all__r{args.rep} ({len(pool)} datasets) to step {points[-1]}, "
        f"{len(points)} checkpoints every {args.every}; targets {', '.join(f'{t} (H {horizon[t]})' for t in targets)}")
    started, measured = time.time(), 0
    for s in points[1:]:
        if s in done:
            continue
        net.train()
        while step < s:
            step += 1
            protomaml_step(net, optimizer, list(train_batch(step)), cfg)
        P = preconditioner()
        if 0 not in done:  # checkpoint 0 is measured at init.pt with the preconditioner of step E
            here = flat_params()
            set_flat(torch.cat([init[n].reshape(-1).float() for n in names]))
            rows += measure(0, P)
            set_flat(here)
            done.add(0)
            del here
        rows += measure(s, P)
        done.add(s)
        del P
        write_csv(pd.DataFrame(rows), rows_path)
        temp = state_path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, temp)
        os.replace(temp, state_path)
        measured += 1
        per = (time.time() - started) / measured
        left = sum(1 for p in points[1:] if p not in done)
        losses = {r["target"]: r["target_val_loss"] for r in rows if r["step"] == s}
        log(f"step {s}: target val loss " + ", ".join(f"{t} {v:.3f}" for t, v in losses.items()) +
            f"; {per / 60:.1f} min per checkpoint, about {left * per / 60:.0f} min left")

    # ---------------- report ----------------
    table = pd.DataFrame(rows)
    table["own"] = table["own"].astype(str).str.lower() == "true"
    b_test, b_val = study / "pair_transfer" / "report.csv", study / "pair_transfer" / "val_check.csv"
    truth = {}
    if b_test.is_file():
        truth["test"] = pd.read_csv(b_test).rename(columns={"B_pp": "B", "sign": "B_sign"})
    if b_val.is_file():
        truth["val"] = pd.read_csv(b_val).rename(columns={"B_val": "B", "sign_val": "B_sign"})
    if not truth:
        raise FileNotFoundError(f"No B: {b_test} or {b_val}")
    screens_path = study / "transfer_screens" / "screens_long.csv"
    screens = pd.read_csv(screens_path) if screens_path.is_file() else None

    def judge(score, t):
        """Spearman with B and overlap of the k lowest scores with the k harmful sources, on test and val B."""
        row = {}
        for label, frame in truth.items():
            b = frame[(frame["target"] == t) & frame["source"].isin(score.index)].dropna(subset=["B"])
            b = b.set_index("source")
            common = score.index.intersection(b.index)
            if len(common) < 3:
                continue
            harm = set(b.loc[common][b.loc[common, "B_sign"] == -1].index)
            flagged = set(score[common].nsmallest(len(harm)).index) if harm else set()
            row.update({f"spearman_B_{label}": rank_corr(score[common], b.loc[common, "B"]),
                        f"hits_{label}": len(flagged & harm), f"harmful_{label}": len(harm),
                        f"chance_{label}": len(harm) ** 2 / len(common), "sources": len(common)})
        return row

    score_rows, vs_rows, checks = [], [], []
    for t in targets:
        H = horizon[t]
        need = [s for s in points if s < H]
        g = table[(table["target"] == t) & (table["step"] < H)].copy()
        if set(need) - set(g["step"].astype(int)):
            log(f"{t}: {len(set(need) - set(g['step'].astype(int)))} checkpoints missing, skipped in the report")
            continue
        g["w"] = np.minimum(args.every, H - g["step"])
        g["window"] = np.where(g["step"] < H / 3, "early", np.where(g["step"] < 2 * H / 3, "middle", "late"))
        loss = g.groupby("step")["target_val_loss"].first()
        last = max(need)
        full = g[g["step"] < last]  # whole intervals between checkpoint 0 and the last one
        checks.append({"target": t, "horizon": H, "checkpoints": len(need), "last_checkpoint": last,
                       "val_loss_0": loss[0], "val_loss_last": loss[last], "dL_actual": loss[last] - loss[0],
                       "dL_pred": -(lr / len(pool)) * args.every * float(full["adam_dot"].sum())})
        for window in WINDOWS:
            part = g if window == "all" else g[g["window"] == window]
            part = part[~part["own"]]
            if part.empty:
                continue
            by = part["source"]
            sums = {v: (part[v] * part["w"]).groupby(by).sum()
                    for v in ("adam_dot", "adam_dot_a", "adam_dot_b", "sgd_dot", "sgd_dot_a", "sgd_dot_b")}
            for v in ("adam_cos", "cos"):
                sums[v] = (part[v] * part["w"]).groupby(by).sum() / part["w"].groupby(by).sum()
            for v in VARIANTS:
                halves = (rank_corr(sums[f"{v}_a"], sums[f"{v}_b"].loc[sums[f"{v}_a"].index])
                          if f"{v}_a" in sums else float("nan"))
                vs_rows.append({"target": t, "variant": v, "window": window, **judge(sums[v], t),
                                "split_half": halves})
                for source, value in sums[v].items():
                    row = {"target": t, "source": source, "variant": v, "window": window, "help": value}
                    if v == "adam_dot":
                        row["dL_pred"] = -(lr / len(pool)) * value
                    for label, frame in truth.items():
                        hit = frame[(frame["target"] == t) & (frame["source"] == source)]["B"]
                        row[f"B_{label}"] = float(hit.iloc[0]) if len(hit) else float("nan")
                    score_rows.append(row)
        if screens is not None:  # the old root screens on the same target, for comparison
            sc = screens[(screens["target"] == t) & ~screens["own"].astype(str).str.lower().eq("true")]
            sc = sc[sc["source"].isin(pool)]
            for col in [c for c in sc.columns if c == "A_pp" or c == "L" or c.startswith("C_")]:
                vs_rows.append({"target": t, "variant": f"screen_{col}", "window": "root",
                                **judge(sc.groupby("source")[col].mean(), t), "split_half": float("nan")})
    if not vs_rows:
        log("Nothing to report yet")
        return
    vs = pd.DataFrame(vs_rows)
    write_csv(pd.DataFrame(score_rows).round(6), out / "scores.csv")
    write_csv(vs.round(4), out / "vs_B.csv")
    write_csv(pd.DataFrame(checks).round(5), out / "check.csv")
    numeric = [c for c in vs.columns if c.startswith(("spearman", "split"))]
    counts = [c for c in vs.columns if c.startswith(("hits", "harmful", "chance"))]
    summary = vs.groupby(["variant", "window"]).agg({**{c: "mean" for c in numeric}, **{c: "sum" for c in counts},
                                                     "target": "count"}).rename(columns={"target": "targets"})
    summary = summary.reset_index()
    write_csv(summary.round(4), out / "summary.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print("\nWhole path and root screens, per target:\n" +
              vs[vs["window"].isin(["all", "root"])].round(2).to_string(index=False))
        print("\nMean over targets (hits, harmful and chance summed):\n" + summary.round(2).to_string(index=False))
        print("\nVal-loss change, checkpoint 0 to last (predicted from adam_dot over all 22 datasets vs actual):\n" +
              pd.DataFrame(checks).round(4).to_string(index=False))
    main_row = summary[(summary["variant"] == "adam_dot") & (summary["window"] == "all")]
    if len(main_row) and "spearman_B_test" in main_row:
        r = main_row.iloc[0]
        signal = bool(r["spearman_B_test"] >= args.rule_rho and r["hits_test"] > r["chance_test"])
        log(f"Rule (adam_dot, whole path, {int(r['targets'])} targets): mean Spearman with B on test "
            f"{r['spearman_B_test']:.2f} (needs >= {args.rule_rho}), harmful flagged {int(r['hits_test'])}/"
            f"{int(r['harmful_test'])} (chance {r['chance_test']:.1f}) -> signal {signal}")
    log("Saved to", out)


if __name__ == "__main__":
    main()
