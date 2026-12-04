"""Learned initialization for unseen datasets: support-set embedding -> low-rank weight change.

Uses the root, split and specialists of an unseen_study.py run (--study). The root stays frozen.
Every conv layer l of the root gets a low-rank change whose size per direction is predicted from
the embedding e of the dataset's support sets:

  delta_W_l(e) = A_l diag(c_l(e)) B_l,      c(e) = 1 + f(e)      (A_l: out x r, B_l: r x in*k*k)
  theta_new    = theta_root + delta(e)

f is a small MLP (embedding -> L*r numbers). f, A and B are trained end-to-end on episodes of the
16 training datasets: e is the mean root embedding of a few support sets from the dataset's TRAIN
classes, and the loss is the ProtoNet loss on an episode from its TEST classes, which the root never
saw. That matches the situation of a new dataset. Optionally (--guide), a second loss pulls delta(e)
toward the dataset's specialist direction when that specialist gained on its own val classes.

--conditioning none gives the control: the same model with a constant input, i.e. one learned
change for every dataset. If the embedding version is not better, the embedding adds nothing.

--conditioning continued gives the extra-training baseline: no small network; ALL root weights are trained
further with plain ProtoNet on exactly the same episodes (same draws, optimizer settings, validation and
early stopping). The root never saw these classes, so this asks whether the gain of the learned start is
just more source training. Its results appear under the same names ("learned" = the continued root).

Early stopping on the 6 val datasets (e from their support episodes, accuracy on their test classes).
Test on the 8 test datasets with the same support episodes (N = 5, 10, 50) and the same 200 test
episodes as unseen_study.py: root, learned start, and both + fine-tuning with the root's settings
chosen in unseen_study (selected_start_ft.json, if present).
Results go to <study>/learned_init_<conditioning>_r<rank>[_<tag>]/. The summary also reports the best
validation gain, the value to compare training settings by (never the test).

--swap-test (needs a trained model; no training): for each test dataset (target) and each test dataset
(source), the learned start is built from the SOURCE's embedding (its own --swap-n support episodes),
then fine-tuned on the TARGET's support episodes with the root's settings and evaluated on the target's
test episodes. Only the embedding changes, so own source vs. the other sources shows whether matching
the embedding to the dataset produces the gain. Results go to <out>/swap_test_N<n>/.

Per-task ablation (standard few-shot protocol; the defaults above stay the main setting):
--train-embedding task: during training (and early stopping), e comes from the episode's OWN support set
  (25 images in 5-shot, 5 in 1-shot) instead of the mean of 5-50 other support sets. Folder gets "_taskemb".
--test-protocol task (no swap test): each of the 200 test episodes is handled on its own. e from its own
  support set -> learned start -> optional fine-tuning on those support images only -> its query images.
  Arms: root, learned, root+ft, learned+ft. Fine-tuning uses only the support set: prototypes from the
  support images, pseudo-queries from augmented copies (--task-ft-aug crop) or the images themselves (none).
  Its lr and steps are chosen for root+ft on the val datasets (--task-ft-lrs, --task-ft-steps) and reused for
  learned+ft. Works with a model trained either way. Files: *_task.csv / *_task.json in the same folder.
--task-tag <name>: a new per-task setting (e.g. a wider grid) without touching earlier results; files get
  _task_<name>. The root's grid is the same for every model of a study, so it is saved once in the study folder.
--task-ft-select each: the learned start also gets its own lr and steps chosen on val ("learned+ft own"),
  reported next to learned+ft with root+ft's settings.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F

from episodes import Album, stream
from learner import embedding, new_encoder
from run import paired_difference, save_json, save_state
from specialist_study import log, protonet_logits, protonet_step


class LowRankInit(nn.Module):
    def __init__(self, root, conv_names, rank, emb_dim, hidden, conditioning):
        super().__init__()
        self.names, self.rank, self.conditioning = conv_names, rank, conditioning
        self.shapes = [root[n].shape for n in conv_names]
        self.A = nn.ParameterList([nn.Parameter(torch.randn(root[n].shape[0], rank, device=root[n].device) / rank ** 0.5)
                                   for n in conv_names])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(rank, root[n][0].numel(), device=root[n].device))
                                   for n in conv_names])
        self.f = nn.Sequential(nn.LayerNorm(emb_dim), nn.Linear(emb_dim, hidden), nn.ReLU(),
                               nn.Linear(hidden, len(conv_names) * rank)).to(root[conv_names[0]].device)
        nn.init.zeros_(self.f[-1].weight)
        nn.init.zeros_(self.f[-1].bias)

    def codes(self, e):
        if self.conditioning == "none":
            e = torch.zeros_like(e)
        return 1 + self.f(e).view(len(self.names), self.rank)

    def deltas(self, e):
        c = self.codes(e)
        return {n: ((self.A[i] * c[i]) @ self.B[i]).view(self.shapes[i]) for i, n in enumerate(self.names)}


class ContinuedRoot(nn.Module):
    """Baseline: a copy of all root weights, trained further with plain ProtoNet on the same episodes."""

    def __init__(self, root):
        super().__init__()
        self.names = list(root)
        self.w = nn.ParameterList([nn.Parameter(root[n].detach().clone()) for n in self.names])

    def weights(self):
        return {n: self.w[i] for i, n in enumerate(self.names)}


def swap(args, out, study, test_keys, split, ft, root, support, dataset_input, adapted, finetune, accuracy, seed):
    """Embedding swap test: target's data and episodes fixed, only the embedding's source dataset changes."""
    n = args.swap_n
    if n not in ft:
        raise ValueError(f"No root fine-tuning settings for N={n} in {study / 'selected_start_ft.json'}")
    lr, passes = ft[n]["lr"], int(ft[n]["passes"])
    folder = out / f"swap_test_N{n}"
    folder.mkdir(exist_ok=True)
    episodes_csv = folder / "swap_episodes.csv"
    if episodes_csv.is_file():
        table = pd.read_csv(episodes_csv)
        log("Swap test: loaded")
    else:
        with torch.no_grad():
            starts = {src: {k: v.detach().clone() for k, v in adapted(dataset_input(src, n))[0].items()}
                      for src in test_keys}
        rows = []
        for target in test_keys:
            episodes = support(target, n)
            arms = {"root": root, "root+ft": finetune(root, episodes, lr, passes)}
            for src in test_keys:
                arms[f"start[{src}]"] = starts[src]
                arms[f"start[{src}]+ft"] = finetune(starts[src], episodes, lr, passes)
            acc = {a: accuracy(p, target, "test", args.test_episodes) for a, p in arms.items()}
            rows += [{"target": target, "episode": i, **{f"{a}_acc": acc[a][i] for a in arms}}
                     for i in range(args.test_episodes)]
            del arms
            log(f"Swap test: {target} done")
        table = pd.DataFrame(rows)
        table.to_csv(episodes_csv, index=False)

    report, matrix = [], {"alone": {}, "ft": {}}
    for target in test_keys:
        g = table[table.target == target]
        row = {"target": target, "type": split["type"][target], "root_pct": g["root_acc"].mean(),
               "root+ft_pct": g["root+ft_acc"].mean()}
        for kind, suffix in (("alone", ""), ("ft", "+ft")):
            own = g[f"start[{target}]{suffix}_acc"].values
            others = np.mean([g[f"start[{src}]{suffix}_acc"].values for src in test_keys if src != target], axis=0)
            means = {src: g[f"start[{src}]{suffix}_acc"].mean() for src in test_keys}
            matrix[kind][target] = means
            diff = paired_difference(own, others, stream(seed, "bootstrap swap", target, kind))
            row[f"own {kind}"] = own.mean()
            row[f"others mean {kind}"] = others.mean()
            row[f"own minus others {kind}"] = diff["mean_pp"]
            row[f"own minus others {kind} ci"] = [round(x, 2) for x in diff["ci95_pp"]]
            row[f"own rank {kind} (1 = best of {len(test_keys)})"] = int(
                1 + sum(v > means[target] for src, v in means.items() if src != target))
            row[f"best source {kind}"] = max(means, key=means.get)
        report.append(row)
    report = pd.DataFrame(report)
    report.round(3).to_csv(folder / "swap_report.csv", index=False)
    for kind in matrix:
        pd.DataFrame(matrix[kind]).T.round(2).to_csv(folder / f"swap_matrix_{kind}.csv")  # rows: target, cols: source
    summary = {
        "N": n, "fine_tuning": {"lr": lr, "passes": passes},
        **{f"mean own minus others {k} (pp)": round(float(report[f"own minus others {k}"].mean()), 3)
           for k in ("alone", "ft")},
        **{f"targets where own beats others mean {k}": int((report[f"own minus others {k}"] > 0).sum())
           for k in ("alone", "ft")},
        **{f"targets where own is best {k}": int((report[f"best source {k}"] == report["target"]).sum())
           for k in ("alone", "ft")},
        "near mean own minus others ft (pp)": round(float(report[report["type"] == "near"]["own minus others ft"].mean()), 3),
        "far mean own minus others ft (pp)": round(float(report[report["type"] == "far"]["own minus others ft"].mean()), 3),
    }
    save_json(folder / "swap_summary.json", summary)
    with pd.option_context("display.max_columns", None, "display.width", 250):
        print("\nSwap test (accuracy %, target fine-tuning data and test episodes fixed):")
        print(report.drop(columns=[c for c in report.columns if c.endswith(" ci")]).round(2).to_string(index=False))
        print("\nRows = target, columns = embedding source, with fine-tuning:")
        print(pd.DataFrame(matrix["ft"]).T.round(1).to_string())
    print("\nSwap summary:", json.dumps(summary, indent=2))
    log("Saved to", folder)


def crop(images, rng):
    """Random resized crop of every image (50-100% of the area, aspect 3/4-4/3), resized back to full size."""
    _, _, h, w = images.shape
    out = []
    for img in images:
        area = rng.uniform(0.5, 1.0) * h * w
        ratio = np.exp(rng.uniform(np.log(3 / 4), np.log(4 / 3)))
        ch, cw = min(h, int(round(np.sqrt(area / ratio)))), min(w, int(round(np.sqrt(area * ratio))))
        top, left = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
        out.append(F.interpolate(img[None, :, top:top + ch, left:left + cw], size=(h, w), mode="bilinear",
                                 align_corners=False)[0])
    return torch.stack(out)


def task_test(args, out, study, cfg, seed, album, device, val_keys, test_keys, root, adapted, task_input,
              episode_accuracy, tune_net, write_report):
    """Standard few-shot protocol: every test episode on its own, using only its own support set."""
    lrs = [float(x) for x in args.task_ft_lrs.split(",")]
    steps = sorted(int(x) for x in args.task_ft_steps.split(","))
    shot = cfg["shot"]
    tag = f"_{args.task_tag}" if args.task_tag else ""
    grid_settings = {k: getattr(args, k) for k in ("task_ft_lrs", "task_ft_steps", "task_ft_aug", "task_val_episodes")}
    test_settings = {**grid_settings, "test_episodes": args.test_episodes}
    if args.task_ft_select != "root":
        test_settings["task_ft_select"] = args.task_ft_select
    if tag:  # the root's grid is the same for every model of the study: computed once, shared
        root_grid_csv = study / f"val_grid_root_task{tag}.csv"
        save_json(study / f"settings_root_grid_task{tag}.json", grid_settings, match=True)
        save_json(out / f"settings_task{tag}.json", test_settings, match=True)
        selected_json = out / f"selected_task{tag}.json"
    else:  # first version: everything in the model's folder
        root_grid_csv = out / "val_grid_task_ft.csv"
        save_json(out / "settings_task_test.json", test_settings, match=True)
        selected_json = out / "selected_task_ft.json"
    labels = torch.arange(5, device=device).repeat_interleave(shot)

    def finetune(start, s, q, lr, checks, rng):
        """Adam on the support images only; returns query accuracy % after each step count in checks."""
        scores = {0: episode_accuracy(start, s, q)} if 0 in checks else {}
        if max(checks) == 0:
            return scores
        tune_net.load_state_dict(start)
        tune_net.train()
        optimizer = torch.optim.Adam(tune_net.parameters(), lr=lr)
        for step in range(1, max(checks) + 1):
            optimizer.zero_grad(set_to_none=True)
            if args.task_ft_aug == "crop":  # prototypes from the images, pseudo-queries from crops of them
                f = tune_net(torch.cat([s, crop(s, rng)]))
                support_f, pseudo_f = f[:len(s)], f[len(s):]
            else:
                support_f = pseudo_f = tune_net(s)
            prototypes = support_f.view(5, shot, -1).mean(1)
            F.cross_entropy(-(pseudo_f[:, None, :] - prototypes[None]).square().sum(-1), labels).backward()
            torch.nn.utils.clip_grad_norm_(tune_net.parameters(), 10)
            optimizer.step()
            if step in checks:
                scores[step] = episode_accuracy(tune_net.state_dict(), s, q)
        return scores

    @torch.no_grad()
    def learned_start(s):  # embedding of this episode's support set only
        return adapted(task_input(s))[0]

    def grid(start_of, csv, name):
        """Val accuracy of start + fine-tuning for every lr and step count (step 0 = the start itself)."""
        if csv.is_file():
            log(f"Task fine-tuning grid ({name}): loaded")
            return pd.read_csv(csv)
        rows = []
        for key in val_keys:
            rng = stream(seed, "task ft val", key)
            for i in range(args.task_val_episodes):
                s, q, _ = album.episode(key, "test", rng, device)
                start = start_of(s)
                for lr in lrs:
                    accs = finetune(start, s, q, lr, [0, *steps], stream(seed, "task ft aug val", key, i))
                    rows += [{"dataset": key, "episode": i, "lr": lr, "steps": k, "acc": v} for k, v in accs.items()]
            log(f"Task fine-tuning grid ({name}): {key} done")
        g = pd.DataFrame(rows)
        g.to_csv(csv, index=False)
        return g

    def choose(g, name):
        means = g.groupby(["lr", "steps", "dataset"])["acc"].mean().groupby(["lr", "steps"]).mean()
        base = float(means[means.index.get_level_values("steps") == 0].mean())
        lr, n = means[means.index.get_level_values("steps").isin(steps)].idxmax()
        best = float(means[(lr, n)])
        print(f"\nVal accuracy % of {name} per task (rows: lr, columns: steps; 0 = no fine-tuning):")
        print(means.unstack("steps").round(2).to_string())
        log(f"{name}: chosen lr {float(lr):g}, {int(n)} steps (val gain over its start {best - base:+.2f} pp)")
        return {"lr": float(lr), "steps": int(n), "val_start_pct": round(base, 3), "val_ft_pct": round(best, 3),
                "val_gain_pp": round(best - base, 3)}

    # Fine-tuning settings chosen on the val datasets' test classes: for root+ft (also used for learned+ft), and
    # with --task-ft-select each, separately for the learned start too ("learned+ft own").
    selected = {"aug": args.task_ft_aug, "root+ft": choose(grid(lambda s: root, root_grid_csv, "root"), "root+ft")}
    if args.task_ft_select == "each":
        selected["learned+ft own"] = choose(grid(learned_start, out / f"val_grid_learned_task{tag}.csv", "learned"),
                                            "learned+ft own")
    save_json(selected_json, selected)
    r, own = selected["root+ft"], selected.get("learned+ft own")

    test_csv = out / f"test_episodes_task{tag}.csv"
    if test_csv.is_file():
        test = pd.read_csv(test_csv)
        log("Task test: loaded")
    else:
        rows = []
        for key in test_keys:
            rng = stream(seed, "test", key)  # the same 200 test episodes as the dataset protocol
            for i in range(args.test_episodes):
                s, q, _ = album.episode(key, "test", rng, device)
                start = learned_start(s)
                aug = lambda: stream(seed, "task ft aug", key, i)
                row = {"dataset": key, "episode": i,
                       "root_acc": episode_accuracy(root, s, q),
                       "learned_acc": episode_accuracy(start, s, q),
                       "root+ft_acc": finetune(root, s, q, r["lr"], [r["steps"]], aug())[r["steps"]],
                       "learned+ft_acc": finetune(start, s, q, r["lr"], [r["steps"]], aug())[r["steps"]]}
                if own is not None:
                    same = (own["lr"], own["steps"]) == (r["lr"], r["steps"])
                    row["learned+ft own_acc"] = (row["learned+ft_acc"] if same else
                                                 finetune(start, s, q, own["lr"], [own["steps"]], aug())[own["steps"]])
                rows.append(row)
            log(f"Task test: {key} done")
        test = pd.DataFrame(rows)
        test.to_csv(test_csv, index=False)
    pairs = [("learned+ft", "root+ft")] + ([("learned+ft own", "root+ft")] if own is not None else [])
    write_report(test, pairs, f"_task{tag}",
                 {"protocol": "task", "task_tag": args.task_tag, "train_embedding": args.train_embedding,
                  "shot": shot, "fine_tuning": selected})

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--conditioning", choices=["embedding", "none", "continued"], default="embedding",
                        help="continued = baseline: the whole root trained further on the same episodes")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay; 0 = plain Adam")
    parser.add_argument("--tag", default="", help="Folder suffix, to keep runs with other training settings apart")
    parser.add_argument("--updates", type=int, default=20000)
    parser.add_argument("--episodes-per-update", type=int, default=4)
    parser.add_argument("--validate-every", type=int, default=500)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--context", default="5,10,50", help="Support sets per embedding during training (drawn)")
    parser.add_argument("--bank", type=int, default=300, help="Precomputed support embeddings per training dataset")
    parser.add_argument("--guide", type=float, default=0.1, help="Weight of the pull toward the specialist direction")
    parser.add_argument("--guide-min-val-gain", type=float, default=2.0)
    parser.add_argument("--val-context", type=int, default=10, help="Support episodes per val dataset embedding")
    parser.add_argument("--val-episodes", type=int, default=50, help="Per val dataset per check")
    parser.add_argument("--test-episodes", type=int, default=200)
    parser.add_argument("--swap-test", action="store_true", help="Run the embedding swap test on the trained model")
    parser.add_argument("--swap-n", type=int, default=10, help="Support episodes N in the swap test")
    parser.add_argument("--train-embedding", choices=["dataset", "task"], default="dataset",
                        help="dataset: mean of --context support sets (main); task: the episode's own support set")
    parser.add_argument("--test-protocol", choices=["dataset", "task"], default="dataset",
                        help="dataset: adapt with N support episodes (main); task: each test episode on its own")
    parser.add_argument("--task-ft-lrs", default="1e-4,3e-5,1e-5", help="Per-task fine-tuning lrs (chosen on val)")
    parser.add_argument("--task-ft-steps", default="10,25,50", help="Per-task fine-tuning steps (chosen on val)")
    parser.add_argument("--task-ft-aug", choices=["crop", "none"], default="crop",
                        help="Pseudo-queries for per-task fine-tuning: random crops of the support images, or the images")
    parser.add_argument("--task-val-episodes", type=int, default=50, help="Val episodes per val dataset for the choice")
    parser.add_argument("--task-ft-select", choices=["root", "each"], default="root",
                        help="root: learned+ft uses root+ft's settings; each: also report learned+ft with its own settings")
    parser.add_argument("--task-tag", default="",
                        help="Name for a new per-task setting (other grid); files get _task_<tag>, old results stay")
    args = parser.parse_args()
    contexts = [int(x) for x in args.context.split(",")]

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    seed, Ns = settings["seed"], [int(x) for x in settings["support_episodes"].split(",")]
    train_keys, val_keys, test_keys = split["train"], split["val"], split["test"]
    out = study / (f"learned_init_{args.conditioning}_r{args.rank}" + ("_taskemb" if args.train_embedding == "task" else "")
                   + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(exist_ok=True)
    test_only = ("swap_test", "swap_n", "test_protocol", "task_ft_lrs", "task_ft_steps", "task_ft_aug", "task_val_episodes",
                 "task_ft_select", "task_tag")
    run_settings = {k: v for k, v in vars(args).items()
                    if k not in ("config", "data", "study", "tag", "weight_decay", "train_embedding", *test_only)}
    if args.weight_decay:
        run_settings["weight_decay"] = args.weight_decay
    if args.train_embedding != "dataset":
        run_settings["train_embedding"] = args.train_embedding
    save_json(out / "settings.json", run_settings, match=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    keys = sorted(k for group in cfg["domains"].values() for k in group)
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]

    net = new_encoder(device)
    load = lambda p: torch.load(p, map_location=device, weights_only=True)
    root = load(study / "root.pt")["model"]
    for v in root.values():
        v.requires_grad_(False)
    net.load_state_dict(root)
    net.eval()
    conv_names = [n for n, p in net.named_parameters() if p.dim() == 4]
    targets = torch.arange(5, device=device).repeat_interleave(cfg["query"])

    # Specialist directions (conv layers) for the guide loss: only specialists that gained on their own val classes
    if args.conditioning == "continued" and (args.guide > 0 or args.swap_test):
        raise ValueError("The continued root has no guide loss and no swap test: use --guide 0, no --swap-test")
    guide_delta = {}
    if args.guide > 0:
        for k in train_keys:
            saved = load(study / "specialists" / f"{k}.pt")
            if saved["val_pct"] - saved["history"][0]["val_pct"] >= args.guide_min_val_gain:
                guide_delta[k] = {n: saved["model"][n] - root[n] for n in conv_names}
        log("Guide specialists:", sorted(guide_delta))

    def support(key, n):  # identical to unseen_study.py: the first n of the dataset's support episodes
        rng = stream(seed, "support", key)
        return [album.episode(key, "train", rng, device) for _ in range(n)]

    # Embeddings: training datasets get a bank of single support-set embeddings to draw from
    bank_path = out / "embedding_bank.npz"
    if bank_path.is_file():
        saved = np.load(bank_path, allow_pickle=False)
        bank = {k: saved[k] for k in train_keys}
    else:
        bank = {}
        for k in train_keys:
            rng = stream(seed, "learned bank", k)
            bank[k] = np.stack([embedding(net, album.episode(k, "train", rng, device)[0]) for _ in range(args.bank)])
        np.savez_compressed(bank_path, **bank)
    center = np.mean([bank[k].mean(0) for k in train_keys], axis=0)

    def as_input(vectors):
        return torch.tensor(np.mean(vectors, axis=0) - center, dtype=torch.float32, device=device)

    def dataset_input(key, n):
        return as_input([embedding(net, s) for s, _, _ in support(key, n)])

    def task_input(s):  # one episode's own support set
        return as_input([embedding(net, s)])

    if args.conditioning == "continued":
        model = ContinuedRoot(root)
        log(f"Continued root: all {sum(p.numel() for p in model.parameters()):,} weights trained further "
            f"with plain ProtoNet on the same episodes (no embedding)")
    else:
        model = LowRankInit(root, conv_names, args.rank, len(center), args.hidden, args.conditioning)
        log(f"Learned parameters: {sum(p.numel() for p in model.parameters()):,} "
            f"(code: {len(conv_names) * args.rank} numbers over {len(conv_names)} conv layers)")

    def adapted(e):
        if args.conditioning == "continued":  # the same weights for every dataset; e is ignored
            params = model.weights()
            return params, {n: params[n] - root[n] for n in conv_names}
        d = model.deltas(e)
        return {**root, **{n: root[n] + d[n] for n in conv_names}}, d

    @torch.no_grad()
    def episode_accuracy(params, s, q):
        logits = protonet_logits(functional_call(net, params, (torch.cat([s, q]),)), cfg)
        return (logits.argmax(1) == targets).float().mean().item() * 100

    @torch.no_grad()
    def accuracy(params, key, rng_name, episodes):  # params: weights, or a function support set -> weights
        rng = stream(seed, rng_name, key)
        acc = []
        for _ in range(episodes):
            s, q, _ = album.episode(key, "test", rng, device)
            acc.append(episode_accuracy(params(s) if callable(params) else params, s, q))
        return np.array(acc)

    val_inputs = {k: dataset_input(k, args.val_context) for k in val_keys}
    val_root = {k: accuracy(root, k, "learned val", args.val_episodes).mean() for k in val_keys}

    def validate():
        model.eval()
        with torch.no_grad():
            if args.train_embedding == "task":
                gains = [accuracy(lambda s: adapted(task_input(s))[0], k, "learned val", args.val_episodes).mean()
                         - val_root[k] for k in val_keys]
            else:
                gains = [accuracy(adapted(val_inputs[k])[0], k, "learned val", args.val_episodes).mean() - val_root[k]
                         for k in val_keys]
        model.train()
        return float(np.mean(gains))

    # ---------------- training ----------------
    model_path, progress = out / "model.pt", out / "model_progress.pt"
    if args.swap_test and not model_path.is_file():
        raise FileNotFoundError(f"The swap test needs a trained model: {model_path}")
    if model_path.is_file():
        saved = load(model_path)
        best_state, best, best_step = saved["model"], saved["val_gain_pp"], saved["best_step"]
        log(f"Learned model: loaded (best val gain {best:+.2f} pp at step {best_step})")
    else:
        optimizer = (torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                     if args.weight_decay else torch.optim.Adam(model.parameters(), lr=args.lr))
        start, best, best_step, waited, history = 0, validate(), 0, 0, []
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if progress.is_file():
            saved = load(progress)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            start, best, best_step, waited, history, best_state = (saved["step"], saved["best"], saved["best_step"],
                                                                   saved["waited"], saved["history"], saved["best_state"])
            log(f"Resuming at step {start}")
        else:
            log(f"step 0: val gain {best:+.2f} pp")
        model.train()
        losses, cosines = [], []
        for step in range(start + 1, args.updates + 1):
            rng = stream(seed, "learned train", step)
            optimizer.zero_grad(set_to_none=True)
            for _ in range(args.episodes_per_update):
                key = str(rng.choice(train_keys))
                if args.train_embedding == "task":
                    s, q, _ = album.episode(key, "test", rng, device)  # classes the root never trained on
                    e = task_input(s)
                else:
                    n = int(rng.choice(contexts))
                    e = as_input(bank[key][rng.choice(len(bank[key]), n, replace=False)])
                    s, q, _ = album.episode(key, "test", rng, device)  # classes the root never trained on
                params, d = adapted(e)
                loss = F.cross_entropy(protonet_logits(functional_call(net, params, (torch.cat([s, q]),)), cfg), targets)
                losses.append(loss.item())
                if key in guide_delta:
                    norm_d = torch.sqrt(sum(d[n].square().sum() for n in conv_names))
                    if norm_d.item() > 1e-6:  # the change starts at exactly zero; a cosine needs a direction
                        dot = sum((d[n] * guide_delta[key][n]).sum() for n in conv_names)
                        norm_g = torch.sqrt(sum(guide_delta[key][n].square().sum() for n in conv_names))
                        cos = dot / (norm_d * norm_g)
                        cosines.append(cos.item())
                        loss = loss + args.guide * (1 - cos)
                (loss / args.episodes_per_update).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            optimizer.step()
            if step % args.validate_every and step != args.updates:
                continue
            score = validate()
            history.append({"step": step, "val_gain_pp": score, "loss": float(np.mean(losses)),
                            "guide_cos": float(np.mean(cosines)) if cosines else None})
            losses, cosines = [], []
            if score > best:
                best, best_step, waited = score, step, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                waited += 1
            with torch.no_grad():
                size = float(np.sqrt(sum(v.square().sum().item() for v in adapted(val_inputs[val_keys[0]])[1].values())))
            log(f"step {step}/{args.updates} loss {history[-1]['loss']:.3f} guide cos {history[-1]['guide_cos']} "
                f"|delta| {size:.2f} val gain {score:+.2f} pp (best {best:+.2f} at {best_step})")
            if waited >= args.patience:
                log(f"Early stop after {args.patience} checks without improvement")
                break
            save_state(progress, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                                  "best": best, "best_step": best_step, "waited": waited, "history": history,
                                  "best_state": best_state})
        save_state(model_path, {"model": best_state, "best_step": best_step, "val_gain_pp": best, "history": history})
        progress.unlink(missing_ok=True)
    model.load_state_dict(best_state)
    model.eval()

    # ---------------- test ----------------
    ft = {}
    if (study / "selected_start_ft.json").is_file():
        chosen = json.loads((study / "selected_start_ft.json").read_text())
        ft = {n: chosen[f"root+ft N={n}"] for n in Ns if f"root+ft N={n}" in chosen}
    cfg_one = {**cfg, "episodes_per_update": 1}
    tune_net = new_encoder(device)

    def finetune(start, episodes, lr, passes):
        tune_net.load_state_dict(start)
        tune_net.train()
        optimizer = torch.optim.Adam(tune_net.parameters(), lr=lr)
        for _ in range(passes):
            for episode in episodes:
                protonet_step(tune_net, optimizer, [episode], cfg_one)
        return {k: v.detach().clone() for k, v in tune_net.state_dict().items()}

    if args.swap_test:
        swap(args, out, study, test_keys, split, ft, root, support, dataset_input, adapted, finetune, accuracy, seed)
        return

    def write_report(test, pairs, suffix, extra):
        arms = [c[:-4] for c in test.columns if c.endswith("_acc") and c != "root_acc"]
        report = []
        for key in test_keys:
            g = test[test.dataset == key]
            row = {"dataset": key, "type": split["type"][key], "distance_to_train": split["distance_to_train"][key],
                   "train_classes": len(classes[key]["train"]), "root_pct": g["root_acc"].mean()}
            for a in arms:
                diff = paired_difference(g[f"{a}_acc"].values, g["root_acc"].values, stream(seed, "bootstrap", key, a))
                row[f"{a} gain"], row[f"{a} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            for a, b in pairs:
                diff = paired_difference(g[f"{a}_acc"].values, g[f"{b}_acc"].values, stream(seed, "bootstrap pair", key, a))
                row[f"{a} minus {b}"], row[f"{a} minus {b} ci"] = diff["mean_pp"], [round(x, 2) for x in diff["ci95_pp"]]
            report.append(row)
        report = pd.DataFrame(report)
        report.round(3).to_csv(out / f"report_test{suffix}.csv", index=False)
        gains = [f"{a} gain" for a in arms]
        deltas = [f"{a} minus {b}" for a, b in pairs]
        summary = {"conditioning": args.conditioning, "rank": args.rank, "tag": args.tag, **extra,
                   "best_val_gain_pp": round(float(best), 3), "best_step": int(best_step),
                   "mean_gain_pp": report[gains].mean().round(3).to_dict(),
                   "mean_difference_pp": report[deltas].mean().round(3).to_dict(),
                   "near_mean_gain_pp": report[report["type"] == "near"][gains].mean().round(3).to_dict(),
                   "far_mean_gain_pp": report[report["type"] == "far"][gains].mean().round(3).to_dict()}
        save_json(out / f"summary{suffix}.json", summary)
        with pd.option_context("display.max_columns", None, "display.width", 250):
            print(report[["dataset", "type", "train_classes", *gains, *deltas]].round(2).to_string(index=False))
        print("\nSummary:", json.dumps(summary, indent=2))
        log("Saved to", out)

    if args.test_protocol == "task":
        task_test(args, out, study, cfg, seed, album, device, val_keys, test_keys, root, adapted, task_input,
                  episode_accuracy, tune_net, write_report)
        return

    test_csv = out / "test_episodes.csv"
    if test_csv.is_file():
        test = pd.read_csv(test_csv)
        log("Test: loaded")
    else:
        rows = []
        for key in test_keys:
            episodes = support(key, max(Ns))
            arms = {"root": root}
            with torch.no_grad():
                for n in Ns:
                    arms[f"learned N={n}"] = {k: v.detach().clone() for k, v in adapted(dataset_input(key, n))[0].items()}
            for n, c in ft.items():
                arms[f"root+ft N={n}"] = finetune(root, episodes[:n], c["lr"], int(c["passes"]))
                arms[f"learned+ft N={n}"] = finetune(arms[f"learned N={n}"], episodes[:n], c["lr"], int(c["passes"]))
            acc = {a: accuracy(p, key, "test", args.test_episodes) for a, p in arms.items()}  # unseen_study episodes
            rows += [{"dataset": key, "episode": i, **{f"{a}_acc": acc[a][i] for a in arms}}
                     for i in range(args.test_episodes)]
            log(f"Test: {key} done")
        test = pd.DataFrame(rows)
        test.to_csv(test_csv, index=False)
    write_report(test, [(f"learned+ft N={n}", f"root+ft N={n}") for n in ft], "", {})

if __name__ == "__main__":
    main()
