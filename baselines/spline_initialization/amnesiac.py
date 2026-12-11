"""Amnesiac unlearning: replay the all-source training with a per-dataset ledger, then subtract a dataset group's share.

The all-source FO-Proto-MAML model of subset_training.py --mix uniform is the sum of its updates. Replaying its
training from init.pt with the same episode streams, up to the step its checkpoint was picked at, every update is
split exactly by dataset: each update's episodes give per-dataset gradients g_t^(d) (gradient clipping scales them
by the shared factor c_t), Adam keeps one first-moment buffer per dataset, and the second moment and bias
corrections are shared, so

    m_t^(d) = b1 m_{t-1}^(d) + (1 - b1) c_t g_t^(d)          (sum over d = Adam's m_t)
    dtheta_t^(d) = -lr / (1 - b1^t) * m_t^(d) / (sqrt(v_t / (1 - b2^t)) + eps)
    A_d = sum_t dtheta_t^(d),   theta_replay = theta_0 + sum_d A_d

(torch Adam's defaults: b1 0.9, b2 0.999, eps 1e-8, no weight decay). For a target t and dataset group S:

    theta_amn(S, l) = theta_replay - l * sum_{d in S} A_d

S is the fold's harmful list H_k (all sources minus minus_harmful_f<k>, amnesiac_harmful) or its random list R_k
(all sources minus minus_random_f<k>, amnesiac_random, the control). l is chosen over --lams by mean accuracy on
--val-episodes variable episodes of the target's val classes (stream "amnesiac val"). Score: fold 1 on test half
T2, fold 2 on T1, the same --test-episodes and stream ("crossfit score", target, half) as unlearning.py, so
all, minus_harmful and minus_random reproduce crossfit_scores.csv. Arms: all (stored), all_replay, minus_harmful,
minus_random, amnesiac_harmful, amnesiac_random. Replay check: relative distance of theta_replay to the stored all
model, ||theta_replay - theta_all|| / ||theta_all - theta_0||, and both models' scores.

Single-source harm estimate (Experiment 2), per source i of the target's pool and each l in --single-lams:
    H_hat(i) = acc_val(theta_replay - l * A_i) - acc_val(theta_replay)       (positive: removing i helps)
compared in the summary with B on test classes (pair_transfer/report.csv) and on val classes (val_check.csv).

Outputs in <study>/amnesiac/ (resumable per target and repeat; every target and repeat writes its own files, so
runtimes may run different --targets at once; the report covers every finished run in the folder):
  runs/<target>__r<rep>.json      replay check, chosen l per fold and list
  parts/<target>__r<rep>__<name>.csv   candidates and single rows of that run (merged below)
  episodes/<target>__<arm>__f<k>__r<rep>.csv   accuracy, way, shot of every score episode
  report.csv, summary.csv, candidates.csv, single.csv, single_vs_B.csv
"""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episodes import Album, stream
from learner import new_encoder
from pair_transfer import protomaml, score_episodes
from run import paired_difference, save_json
from specialist_study import log

HALF = {1: "T2", 2: "T1"}
ARMS = ("all", "all_replay", "minus_harmful", "minus_random", "amnesiac_harmful", "amnesiac_random")


def floats(text):
    return [float(x) for x in text.split(",") if x.strip()]


def ints(text):
    return [int(x) for x in text.split(",") if x.strip()]


def write_csv(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(temp, index=False)
    os.replace(temp, path)


def rank_corr(a, b):
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(a.corr(b)) if len(a) > 2 else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="The study's config, e.g. balanced_10shot.json")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of root_study.py")
    parser.add_argument("--targets", default="DOG,PLT_VIL")
    parser.add_argument("--folds", default="1,2")
    parser.add_argument("--reps", default="0,1")
    parser.add_argument("--plan", type=Path, default=None,
                        help="Plan with all, minus_harmful_f<k>, minus_random_f<k> (default: subset_training_uniform/plan.json)")
    parser.add_argument("--halves", type=Path, default=None, help="Default: <study>/crossfit_halves.json")
    parser.add_argument("--lams", default="0.25,0.5,0.75,1", help="Scales l for the group subtraction (all > 0)")
    parser.add_argument("--single-lams", default="1", help="Scales l for the single-source estimate")
    parser.add_argument("--val-episodes", type=int, default=100)
    parser.add_argument("--test-episodes", type=int, default=200)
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
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    folds, reps = ints(args.folds), ints(args.reps)
    lams, single_lams = floats(args.lams), floats(args.single_lams)
    if not lams or min(lams) <= 0 or not single_lams:
        raise ValueError("--lams must be positive numbers and --single-lams non-empty")
    if set(folds) - set(HALF):
        raise ValueError("--folds must be 1 and/or 2")

    plan = json.loads((args.plan or trained / "plan.json").read_text())
    halves = json.loads((args.halves or study / "crossfit_halves.json").read_text())
    lists = {}
    for t in targets:
        if t not in role or t not in plan or t not in halves:
            raise ValueError(f"{t}: needs a role, a plan entry and halves")
        everything = set(plan[t]["all"])
        for k in folds:
            for which, name in (("harmful", f"minus_harmful_f{k}"), ("random", f"minus_random_f{k}")):
                kept = set(plan[t][name])
                if kept - everything or not everything - kept:
                    raise ValueError(f"{t}/{name}: must keep a strict subset of all")
                lists[(t, k, which)] = sorted(everything - kept)
            for rep in reps:
                for arm in ("all", f"minus_harmful_f{k}", f"minus_random_f{k}"):
                    if not (trained / "models" / f"{t}__{arm}__r{rep}.pt").is_file():
                        raise FileNotFoundError(trained / "models" / f"{t}__{arm}__r{rep}.pt")
    keys = sorted({k for t in targets for k in [t, *plan[t]["all"]]})

    out = study / "amnesiac"
    for sub in ("runs", "parts", "episodes"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    save_json(out / "settings.json", {"method": "amnesiac (per-dataset Adam ledger)", "replay_of": str(trained),
                                      "outer_lr": lr, "episodes_per_update": epu, "inner_steps": cfg["inner_steps"],
                                      "inner_lr": cfg["inner_lr"], "lams": lams, "single_lams": single_lams,
                                      "val_episodes": args.val_episodes, "test_episodes": args.test_episodes,
                                      "seed": seed}, match=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = dict(classes[k])
    for t in targets:
        for h in ("T1", "T2"):
            if set(halves[t][h]) - set(classes[t]["test"]):
                raise ValueError(f"{t}/{h} has classes outside the target's test classes")
            album.classes[t][h] = list(halves[t][h])
    default_ways = album.way_range
    net = new_encoder(device)
    names = [n for n, _ in net.named_parameters()]
    if set(names) != set(net.state_dict()):
        raise ValueError("The encoder has buffers; the ledger expects parameters only")
    params = [p for _, p in net.named_parameters()]
    pdict = dict(net.named_parameters())
    sizes = [p.numel() for p in params]
    init = torch.load(study / "init.pt", map_location=device, weights_only=True)["model"]

    def to_flat(state):
        return torch.cat([state[n].reshape(-1).float() for n in names])

    @torch.no_grad()
    def set_flat(vec):
        offset = 0
        for p, n in zip(params, sizes):
            p.copy_(vec[offset:offset + n].view_as(p))
            offset += n

    def grad_flat():
        return torch.cat([p.grad.reshape(-1) for p in params])

    def val_accuracy(vec, t, episodes):
        set_flat(vec)
        net.eval()
        album.way_range = default_ways
        rows = score_episodes(net, album, cfg, t, "val", stream(seed, "amnesiac val", t), episodes, device)
        return float(np.mean([r[0] for r in rows]))

    def score_half(vec, t, half):
        set_flat(vec)
        net.eval()
        album.way_range = (default_ways[0], int(halves[t]["max_way"]))
        try:
            return score_episodes(net, album, cfg, t, half, stream(seed, "crossfit score", t, half),
                                  args.test_episodes, device)
        finally:
            album.way_range = default_ways

    def replay(t, rep, steps):
        """Replay the uniform all run of target t, repeat rep, for `steps` updates; per-dataset ledger A."""
        datasets = sorted([t, *plan[t]["all"]])
        index = {d: i for i, d in enumerate(datasets)}
        tag = [f"rep{rep}"] if rep else []
        theta = to_flat(init)
        set_flat(theta)
        net.train()
        n_params = theta.numel()
        moment = torch.zeros(len(datasets), n_params, device=device)
        ledger = torch.zeros_like(moment)
        buffer = torch.empty_like(moment)
        second = torch.zeros(n_params, device=device)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for step in range(1, steps + 1):
            grads = {}
            for e in range(epu):  # subset_training.py's uniform sampler, episode by episode
                pos = (step - 1) * epu + e
                cycle, position = divmod(pos, len(datasets))
                key = str(stream(seed, "subset order", *tag, t, "all", cycle).permutation(datasets)[position])
                support, query, _ = album.episode(key, "train", stream(seed, "subset source", *tag, key, cycle), device)
                net.zero_grad(set_to_none=True)
                loss, _ = protomaml(net, pdict, support, query, cfg, training=True)
                (loss / epu).backward()
                g = grad_flat()
                grads[index[key]] = grads[index[key]] + g if index[key] in grads else g
            total = torch.stack(list(grads.values())).sum(0)
            norm = total.norm()
            if not torch.isfinite(norm):
                raise FloatingPointError(f"{t} r{rep}: non-finite gradient at step {step}")
            clip = min(1.0, 10.0 / (float(norm) + 1e-6))  # clip_grad_norm_(..., 10)
            second.mul_(b2).addcmul_(total, total, value=(1 - b2) * clip * clip)
            moment.mul_(b1)
            for d, g in grads.items():
                moment[d].add_(g, alpha=(1 - b1) * clip)
            denom = (second.sqrt() / math.sqrt(1 - b2 ** step)).add_(eps)
            torch.div(moment, denom, out=buffer)
            buffer.mul_(-lr / (1 - b1 ** step))
            ledger.add_(buffer)
            theta.add_(buffer.sum(0))
            set_flat(theta)
            if step % 500 == 0 or step == steps:
                log(f"{t} r{rep}: replay step {step}/{steps}")
        del moment, buffer, second
        net.zero_grad(set_to_none=True)
        return theta, ledger, index

    log(f"Amnesiac unlearning: {len(targets)} targets, folds {folds}, repeats {reps}; l in {lams}")
    for t in targets:
        for rep in reps:
            run_path = out / "runs" / f"{t}__r{rep}.json"
            if run_path.is_file():
                continue
            saved = torch.load(trained / "models" / f"{t}__all__r{rep}.pt", map_location=device, weights_only=True)
            stored = to_flat(saved["model"])
            theta, ledger, index = replay(t, rep, int(saved["step"]))
            start = to_flat(init)
            gap = float((theta - stored).norm() / (stored - start).norm())
            check = float(((theta - start) - ledger.sum(0)).norm() / (theta - start).norm())
            base_val = val_accuracy(theta, t, args.val_episodes)
            record = {"target": t, "rep": rep, "replayed_steps": int(saved["step"]), "replay_gap": gap,
                      "ledger_sum_error": check, "all_replay_val_pct": base_val,
                      "all_stored_val_pct": val_accuracy(stored, t, args.val_episodes), "folds": {}}
            log(f"{t} r{rep}: replay distance to stored all {gap:.4f} (relative), ledger sum error {check:.2e}; "
                f"val replay {base_val:.2f}%, stored {record['all_stored_val_pct']:.2f}%")
            cand_rows, single_rows = [], []
            for k in folds:
                record["folds"][k] = {}
                edits = {}
                for which in ("harmful", "random"):
                    sources = lists[(t, k, which)]
                    share = ledger[[index[d] for d in sources]].sum(0)
                    best = None
                    for lam in lams:
                        acc = val_accuracy(theta - lam * share, t, args.val_episodes)
                        cand_rows.append({"target": t, "rep": rep, "fold": k, "list": which, "lam": lam,
                                          "val_pct": acc, "all_replay_val_pct": base_val,
                                          "share_norm_rel": float(share.norm() / (theta - start).norm())})
                        if best is None or acc > best[0] + 1e-9:
                            best = (acc, lam)
                    record["folds"][k][which] = {"sources": sources, "lam": best[1], "val_pct": best[0]}
                    edits[which] = theta - best[1] * share
                    log(f"{t} r{rep} f{k} {which} ({len(sources)} sources): l {best[1]}, val {best[0]:.2f}% "
                        f"(all replay {base_val:.2f}%)")
                half = HALF[k]
                arms = {"all": stored, "all_replay": theta,
                        "minus_harmful": to_flat(torch.load(trained / "models" / f"{t}__minus_harmful_f{k}__r{rep}.pt",
                                                            map_location=device, weights_only=True)["model"]),
                        "minus_random": to_flat(torch.load(trained / "models" / f"{t}__minus_random_f{k}__r{rep}.pt",
                                                           map_location=device, weights_only=True)["model"]),
                        "amnesiac_harmful": edits["harmful"], "amnesiac_random": edits["random"]}
                for arm, vec in arms.items():
                    rows = score_half(vec, t, half)
                    write_csv(pd.DataFrame(rows, columns=["accuracy", "way", "shot"]).round(4),
                              out / "episodes" / f"{t}__{arm}__f{k}__r{rep}.csv")
                    log(f"{t} r{rep} f{k} {arm} on {half}: {np.mean([r[0] for r in rows]):.2f}%")
                del arms, edits
            for source in sorted(plan[t]["all"]):
                for lam in single_lams:
                    acc = val_accuracy(theta - lam * ledger[index[source]], t, args.val_episodes)
                    single_rows.append({"target": t, "rep": rep, "source": source, "lam": lam, "val_pct": acc,
                                        "H_hat_pp": acc - base_val})
            log(f"{t} r{rep}: single-source estimates done")
            write_csv(pd.DataFrame(cand_rows).round(4), out / "parts" / f"{t}__r{rep}__candidates.csv")
            write_csv(pd.DataFrame(single_rows).round(4), out / "parts" / f"{t}__r{rep}__single.csv")
            save_json(run_path, record)
            del theta, ledger, stored

    # ---------------- report over every finished run in the folder (any runtime's targets) ----------------
    for name in ("candidates", "single"):
        parts = sorted((out / "parts").glob(f"*__{name}.csv"))
        if parts:
            write_csv(pd.concat([pd.read_csv(p) for p in parts], ignore_index=True), out / f"{name}.csv")
    report = []
    for run_path in sorted((out / "runs").glob("*.json")):
        record = json.loads(run_path.read_text())
        t, rep = record["target"], int(record["rep"])
        for fold_key, choice in sorted(record["folds"].items()):
            k = int(fold_key)
            files = {arm: out / "episodes" / f"{t}__{arm}__f{k}__r{rep}.csv" for arm in ARMS}
            if not all(p.is_file() for p in files.values()):
                continue
            acc = {arm: pd.read_csv(p)["accuracy"].values for arm, p in files.items()}
            row = {"target": t, "fold": k, "scored_on": HALF[k], "rep": rep, "replay_gap": round(record["replay_gap"], 4),
                   "lam_harmful": choice["harmful"]["lam"], "lam_random": choice["random"]["lam"],
                   **{arm: round(float(a.mean()), 2) for arm, a in acc.items()}}
            for a, b in (("amnesiac_harmful", "all_replay"), ("amnesiac_random", "all_replay"),
                         ("amnesiac_harmful", "amnesiac_random"), ("minus_harmful", "all"),
                         ("amnesiac_harmful", "minus_harmful"), ("all_replay", "all")):
                d = paired_difference(acc[a], acc[b], stream(seed, "bootstrap amnesiac", t, k, rep, a, b))
                row[f"{a}-{b}"] = round(d["mean_pp"], 2)
                row[f"{a}-{b} ci"] = f"[{d['ci95_pp'][0]:.1f}, {d['ci95_pp'][1]:.1f}]"
            report.append(row)
    if not report:
        return
    table = pd.DataFrame(report)
    write_csv(table, out / "report.csv")
    summary = []
    for t, g in table.groupby("target"):
        ah, ar = g["amnesiac_harmful-all_replay"].mean(), g["amnesiac_random-all_replay"].mean()
        mh = g["minus_harmful-all"].mean()
        summary.append({"target": t, "runs": len(g), "amnesiac_harmful-all_replay": ah,
                        "positive": int((g["amnesiac_harmful-all_replay"] > 0).sum()), "amnesiac_random-all_replay": ar,
                        "amnesiac_harmful-amnesiac_random": g["amnesiac_harmful-amnesiac_random"].mean(),
                        "minus_harmful-all": mh, "recovery": ah / mh if mh > 0 else float("nan"),
                        "replay_gap_max": g["replay_gap"].max(), "all_replay-all": g["all_replay-all"].mean()})
    summary = pd.DataFrame(summary)
    write_csv(summary.round(3), out / "summary.csv")

    single_path = out / "single.csv"
    if single_path.is_file():
        single = pd.read_csv(single_path)
        b_test = study / "pair_transfer" / "report.csv"
        b_val = study / "pair_transfer" / "val_check.csv"
        comp = []
        for (t, lam), g in single.groupby(["target", "lam"]):
            est = g.groupby("source")["H_hat_pp"].mean()
            row = {"target": t, "lam": lam, "sources": len(est)}
            for label, path, col, sign in (("test", b_test, "B_pp", "sign"), ("val", b_val, "B_val", "sign_val")):
                if not path.is_file():
                    continue
                bt = pd.read_csv(path)
                bt = bt[(bt["target"] == t) & bt["source"].isin(est.index)].set_index("source")
                common = est.index.intersection(bt.index)
                if len(common) < 3:
                    continue
                row[f"spearman_vs_-B_{label}"] = rank_corr(est[common], -bt.loc[common, col])
                harm = set(bt.loc[common][bt.loc[common, sign] == -1].index)  # B interval below 0
                top = set(est[common].sort_values(ascending=False).index[:max(1, len(harm))])
                row[f"top_overlap_B_{label}"] = f"{len(top & harm)}/{len(harm)}"
            comp.append(row)
        if comp:
            write_csv(pd.DataFrame(comp).round(3), out / "single_vs_B.csv")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_rows", None):
        print("\n" + table.to_string(index=False))
        print("\n" + summary.round(2).to_string(index=False))
        if (out / "single_vs_B.csv").is_file():
            print("\n" + pd.read_csv(out / "single_vs_B.csv").to_string(index=False))
    works = bool((summary["amnesiac_harmful-all_replay"] > 0).all()
                 and (summary["amnesiac_harmful-amnesiac_random"] > 0).all())
    replaces = works and bool((summary["recovery"] >= 0.5).all())
    log(f"Rule over {', '.join(summary['target'])}: works {works}; "
        f"recovers at least half of minus_harmful's gain on every target {replaces}")
    log("Saved to", out)


if __name__ == "__main__":
    main()
