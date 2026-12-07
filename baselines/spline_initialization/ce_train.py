"""Ordinary supervised (cross-entropy) training from the study root: specialists, a pooled model, or all datasets.

Uses the root, split and class split of an unseen_study.py run (--study). The encoder starts from the root; a new linear
head covers every chosen class of the chosen datasets (one head, classes of different datasets are different labels).
Encoder and head are trained with Adam on mini-batches of images (no augmentation), plain cross-entropy:

    min_{theta, W}  E_{(x, y)} [ CE( W f_theta(x), y ) ]          W is discarded afterwards

  --datasets SPT                     a specialist (one training dataset)
  --datasets SPT,TEX_ALOT,RESISC     a pooled model on those datasets
  --datasets all                     all 16 training datasets of the split
Batches: each image comes from a dataset drawn uniformly, then a class drawn uniformly, then an image of that class
(the same weighting as episodic training, which draws a dataset and then 5 classes).

--classes: which classes of each dataset are trained on. train (default) = the classes the episodic specialists used;
test = the classes the continued root (learned_init.py --conditioning continued) was trained on; train,test = both.

Checkpoint choice, step 0 (the root) included, by ProtoNet accuracy on classes no model trained on:
  --select own      the chosen datasets' own val classes, as the episodic specialists (default; 100 episodes each)
  --select valsets  the 6 val datasets' test classes, the stream and episode count the continued root used
                    ("learned val", 50 each); for the model compared with the continued root
Early stopping: --patience checks without improvement, a check every --validate-every steps.

The checkpoint has the specialists' format ({"model", "step", "val_pct", "history"}), so transfer_table.py loads it
with --extra-starts. Resumable. Output: <study>/ce_models/<name>.pt (+ <name>_settings.json); name = the dataset for
one, pool_<datasets> for several, all for --datasets all, or --name.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from episodes import Album, stream
from learner import new_encoder
from run import save_json, save_state
from specialist_study import log, protonet_score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--datasets", required=True, help="One training dataset, several (comma-separated) or all")
    parser.add_argument("--name", default=None, help="Checkpoint name (default from --datasets)")
    parser.add_argument("--classes", choices=["train", "test", "train,test"], default="train")
    parser.add_argument("--select", choices=["own", "valsets"], default="own")
    parser.add_argument("--select-episodes", type=int, default=None, help="Per dataset; default 100 (own), 50 (valsets)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Encoder learning rate (Adam)")
    parser.add_argument("--head-lr", type=float, default=1e-3, help="Learning rate of the new linear head")
    parser.add_argument("--batch", type=int, default=128, help="Images per step")
    parser.add_argument("--steps", type=int, default=5000, help="Maximum steps (5000 x 128 = 640k images)")
    parser.add_argument("--validate-every", type=int, default=100)
    parser.add_argument("--patience", type=int, default=8)
    args = parser.parse_args()

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    class_split = json.loads((study / "class_split.json").read_text())
    seed, train_keys, val_keys = settings["seed"], split["train"], split["val"]
    keys = sorted(train_keys) if args.datasets == "all" else [k.strip() for k in args.datasets.split(",")]
    unknown = [k for k in keys if k not in train_keys]
    if unknown:
        raise ValueError(f"Not training datasets of this split: {unknown}; training datasets: {sorted(train_keys)}")
    name = args.name or ("all" if args.datasets == "all" else keys[0] if len(keys) == 1 else "pool_" + "_".join(keys))
    episodes = args.select_episodes or (100 if args.select == "own" else 50)
    out = study / "ce_models"
    out.mkdir(exist_ok=True)
    path, progress = out / f"{name}.pt", out / f"{name}_progress.pt"
    save_json(out / f"{name}_settings.json", {"datasets": keys, "classes": args.classes, "select": args.select,
                                              "select_episodes": episodes, "lr": args.lr, "head_lr": args.head_lr,
                                              "batch": args.batch, "steps": args.steps,
                                              "validate_every": args.validate_every, "patience": args.patience,
                                              "seed": seed, "shot": settings["shot"], "query": settings["query"]},
              match=True)
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        log(f"{name}: already trained (best step {saved['step']}, val {saved['val_pct']:.2f}%)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}")
    loaded = sorted(set(keys) | (set(val_keys) if args.select == "valsets" else set()))
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in loaded}}, {"source": [], "validation": loaded, "test": []})
    for k in loaded:
        album.classes[k] = class_split[k]

    # labels: every chosen class of every chosen dataset
    parts = args.classes.split(",")
    labels = [(k, c) for k in keys for p in parts for c in class_split[k][p]]
    of_dataset = [np.array([i for i, (k2, _) in enumerate(labels) if k2 == k]) for k in keys]
    log(f"{name}: {len(keys)} dataset(s), {len(labels)} classes ({args.classes}); select on {args.select} "
        f"({episodes} episodes per dataset); up to {args.steps} steps of {args.batch} images")

    def batch(step):
        rng = stream(seed, "ce batch", name, step)
        y = np.array([int(rng.choice(of_dataset[int(rng.integers(len(keys)))])) for _ in range(args.batch)])
        images = np.stack([album.images[labels[i][0]][rng.choice(album.indices[labels[i][0]][labels[i][1]])] for i in y])
        x = torch.from_numpy(images).permute(0, 3, 1, 2).to(device, torch.float32).div_(255)
        return x, torch.from_numpy(y).to(device)

    net = new_encoder(device)
    root = torch.load(study / "root.pt", map_location=device, weights_only=True)["model"]
    net.load_state_dict(root)
    with torch.no_grad():
        dim = net(torch.zeros(1, 3, 128, 128, device=device)).shape[1]
    torch.manual_seed(seed)
    head = nn.Linear(dim, len(labels)).to(device)
    optimizer = torch.optim.Adam([{"params": net.parameters(), "lr": args.lr},
                                  {"params": head.parameters(), "lr": args.head_lr}])

    @torch.no_grad()
    def validate():
        net.eval()
        params = dict(net.named_parameters())
        accs = []
        for k in (keys if args.select == "own" else val_keys):
            rng = stream(seed, "ce val" if args.select == "own" else "learned val", k)
            partition = "val" if args.select == "own" else "test"
            accs.append(np.mean([protonet_score(net, params, *album.episode(k, partition, rng, device)[:2], cfg)[1]
                                 for _ in range(episodes)]))
        net.train()
        return float(np.mean(accs))

    if progress.is_file():
        saved = torch.load(progress, map_location=device, weights_only=True)
        net.load_state_dict(saved["model"])
        head.load_state_dict(saved["head"])
        optimizer.load_state_dict(saved["optimizer"])
        start, best, best_step, waited, history, best_state = (saved["step"], saved["best"], saved["best_step"],
                                                               saved["waited"], saved["history"], saved["best_state"])
        log(f"{name}: resuming at step {start}")
    else:
        start, best_step, waited = 0, 0, 0
        best = validate()
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        history = [{"step": 0, "val_pct": best, "train_loss": float("nan"), "train_acc": float("nan")}]
        log(f"{name}: step 0 (root) val {best:.2f}%")

    net.train()
    losses, hits = [], []
    for step in range(start + 1, args.steps + 1):
        x, y = batch(step)
        logits = head(net(x))
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*net.parameters(), *head.parameters()], 10, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        hits.append((logits.detach().argmax(1) == y).float().mean().item() * 100)
        if step % args.validate_every and step != args.steps:
            continue
        score = validate()
        history.append({"step": step, "val_pct": score, "train_loss": float(np.mean(losses)),
                        "train_acc": float(np.mean(hits))})
        losses, hits = [], []
        if score > best:
            best, best_step, waited = score, step, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            waited += 1
        log(f"{name}: step {step}/{args.steps} loss {history[-1]['train_loss']:.3f} "
            f"train acc {history[-1]['train_acc']:.1f}% val {score:.2f}% (best {best:.2f}% at {best_step})")
        if waited >= args.patience:
            log(f"{name}: early stop after {args.patience} checks without improvement")
            break
        if step != args.steps:
            save_state(progress, {"model": net.state_dict(), "head": head.state_dict(),
                                  "optimizer": optimizer.state_dict(), "step": step, "best": best,
                                  "best_step": best_step, "waited": waited, "history": history,
                                  "best_state": best_state})
    save_state(path, {"model": best_state, "step": best_step, "val_pct": best, "history": history})
    progress.unlink(missing_ok=True)
    log(f"{name}: saved {path} (best step {best_step}, val {best:.2f}%, step 0 {history[0]['val_pct']:.2f}%)")


if __name__ == "__main__":
    main()
