"""Test 3, step 1: a Task2Vec (Fisher) vector for every point of the point bank (point_bank.py).

Same probe and estimator as task2vec_study.py: the study's root, frozen; ProtoNet predictive distribution on the
query images with prototypes from the support images; Monte Carlo diagonal Fisher (--mc-samples label draws
y ~ p(y|x) per episode), averaged over the weights of each conv filter (4,800 values for this ResNet-18).
Episodes are 5-way episodes of the point's fine-tuning classes (the classes its mini-specialist trained on),
drawn exactly like the bank's episodes but from their own random stream ("point task2vec"), so they are
independent of the episodes that made the gradient, the mini-specialist and its gain.

For every N in --episodes, the vector is the mean over the point's first N episodes (the largest N sets how many
are drawn). Output, aligned with the bank's shards, in <study>/point_bank_<bank-tag>/task2vec[_<tag>]/:
  task2vec_<shard>.npz   point [P], Ns, fisher [P, len(Ns), filters] (float32), accuracy [P, len(Ns)] (probe, %)
  layout.json            conv layer names, offsets and sizes of the filter axis
Resumable per shard. point_bank.py --phase check --task2vec [<tag>] then uses these vectors as an input.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path, help="Output folder of unseen_study.py")
    parser.add_argument("--bank-tag", default="v2", help="The bank folder point_bank_<tag>")
    parser.add_argument("--tag", default="", help="Suffix of the output folder")
    parser.add_argument("--episodes", default="5,10", help="Values of N saved (the largest = episodes per point)")
    parser.add_argument("--mc-samples", type=int, default=4, help="Label draws per episode")
    args = parser.parse_args()
    Ns = sorted(int(x) for x in args.episodes.split(","))
    if Ns[0] < 1 or args.mc_samples < 1:
        raise ValueError("--episodes and --mc-samples must be at least 1")

    study = args.study
    settings = json.loads((study / "settings.json").read_text())
    split = json.loads((study / "split.json").read_text())
    classes = json.loads((study / "class_split.json").read_text())
    bank = study / ("point_bank" + (f"_{args.bank_tag}" if args.bank_tag else ""))
    seed = json.loads((bank / "settings.json").read_text())["seed"]
    shards = sorted(p for p in bank.glob("points_*.json"))
    if not shards:
        raise FileNotFoundError(f"No bank shards in {bank}")
    out = bank / ("task2vec" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(exist_ok=True)
    save_json(out / "settings.json", {"root": "study root.pt", "episodes": Ns, "mc_samples": args.mc_samples,
                                      "seed": seed, "shot": settings["shot"], "query": settings["query"]}, match=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = json.loads(args.config.read_text())
    cfg["shot"] = settings["shot"]
    if cfg["query"] != settings["query"]:
        raise ValueError(f"--config has query {cfg['query']}, the study used {settings['query']}")
    shot, query = cfg["shot"], cfg["query"]
    keys = split["train"]
    album = Album(args.data, {**cfg, "domains": {k: [k] for k in keys}}, {"source": [], "validation": keys, "test": []})
    for k in keys:
        album.classes[k] = classes[k]

    net = new_encoder(device)
    net.load_state_dict(torch.load(study / "root.pt", map_location=device, weights_only=True)["model"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(p.dim() == 4)
    conv = [(n, p) for n, p in net.named_parameters() if p.dim() == 4]
    sizes = [p.shape[0] for _, p in conv]
    offsets = np.cumsum([0] + sizes[:-1]).tolist()
    save_json(out / "layout.json", {"layer_names": [n for n, _ in conv], "layer_offsets": offsets,
                                    "layer_sizes": sizes}, match=True)
    labels = torch.arange(5, device=device).repeat_interleave(query)
    tensor = lambda a: torch.from_numpy(np.concatenate(a)).permute(0, 3, 1, 2).to(device, torch.float32).div_(255)

    def episode(ft, rng):  # as point_bank.py's episode(), on (dataset, class) pairs
        picked = rng.choice(len(ft), 5, replace=False)
        draws = [album.images[ft[c][0]][rng.choice(album.indices[ft[c][0]][ft[c][1]], shot + query, replace=False)]
                 for c in picked]
        return tensor([d[:shot] for d in draws]), tensor([d[shot:] for d in draws])

    def fisher_of(s, q, gen):
        logits = protonet_logits(net(torch.cat([s, q])), cfg)
        log_p = F.log_softmax(logits, 1)
        probs = log_p.detach().exp()
        fisher = [torch.zeros(size, device=device) for size in sizes]
        for m in range(args.mc_samples):
            y = torch.multinomial(probs, 1, generator=gen)
            grads = torch.autograd.grad(log_p.gather(1, y).sum(), [p for _, p in conv],
                                        retain_graph=m < args.mc_samples - 1)
            for f, g in zip(fisher, grads):
                f += g.square().mean(dim=(1, 2, 3))
        accuracy = (logits.detach().argmax(1) == labels).float().mean().item() * 100
        return torch.cat(fisher).div_(args.mc_samples * len(q)).cpu().numpy(), accuracy

    for k, meta_file in enumerate(shards):
        path = out / meta_file.with_suffix(".npz").name.replace("points_", "task2vec_")
        if path.is_file():
            continue
        metas = json.loads(meta_file.read_text())
        point = np.array([m["point"] for m in metas])
        fisher = np.zeros((len(metas), len(Ns), sum(sizes)), np.float32)
        accuracy = np.zeros((len(metas), len(Ns)), np.float32)
        for r, m in enumerate(metas):
            ft = [tuple(c.split("/", 1)) for c in m["ft_classes"]]
            rng = stream(seed, "point task2vec", m["point"])
            gen = torch.Generator(device=device)
            gen.manual_seed(int(stream(seed, "point task2vec labels", m["point"]).integers(2 ** 62)))
            total, acc = np.zeros(sum(sizes)), []
            for e in range(1, Ns[-1] + 1):
                f, a = fisher_of(*episode(ft, rng), gen)
                total += f
                acc.append(a)
                if e in Ns:
                    fisher[r, Ns.index(e)] = total / e
                    accuracy[r, Ns.index(e)] = np.mean(acc)
        temp = path.with_name(path.stem + ".tmp.npz")
        np.savez(temp, point=point, Ns=np.array(Ns), fisher=fisher, accuracy=accuracy)
        os.replace(temp, path)
        log(f"Shard {k + 1}/{len(shards)}: points {point[0]}-{point[-1]}, probe accuracy {accuracy[:, -1].mean():.1f}%")
    log("Saved to", out)


if __name__ == "__main__":
    main()
