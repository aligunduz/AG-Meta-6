"""Domain folds and paired five-way episodes for the packed Meta-Album images."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch


def fold_roles(config, fold):
    order = config["fold_order"]
    groups = config["domains"]
    datasets = [key for group in groups.values() for key in group]
    if (len(order) != 10 or len(set(order)) != 10 or set(order) != set(groups)
            or not all(groups.values()) or len(datasets) != len(set(datasets))):
        raise ValueError("Expected 10 distinct domains with disjoint dataset lists.")
    if fold not in range(5):
        raise ValueError("fold must be between 0 and 4")
    rotated = order[2 * fold:] + order[:2 * fold]
    return {"source": rotated[3:], "validation": rotated[2:3], "test": rotated[:2]}


def stream(seed, *keys):
    token = json.dumps([seed, *keys]).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "big"))


class Album:
    def __init__(self, folder, config, roles, include_test=False):
        self.groups = config["domains"]
        self.shot, self.query = config["shot"], config["query"]
        # Variable episodes (val/test): ways and shots drawn per episode from these inclusive ranges.
        self.way_range = tuple(config.get("eval_way", (5, 5)))
        self.shot_range = tuple(config.get("eval_shot", (self.shot, self.shot)))
        if self.way_range[0] < 2 or self.way_range[0] > self.way_range[1]:
            raise ValueError(f"eval_way must be [low, high] with 2 <= low <= high, got {self.way_range}")
        if self.shot_range[0] < 1 or self.shot_range[0] > self.shot_range[1]:
            raise ValueError(f"eval_shot must be [low, high] with 1 <= low <= high, got {self.shot_range}")
        # A class needs enough images for the largest shot plus the queries. The floor of 5 shots keeps the
        # original rule (1-shot and 5-shot share the same eligible classes) unchanged for older configs.
        self.max_shot = max(5, self.shot, self.shot_range[1])
        self.images, self.indices, self.classes = {}, {}, {}
        active = roles["source"] + roles["validation"]
        if include_test:
            active = roles["test"]
        files = [key for domain in active for key in self.groups[domain]]
        missing = [key for key in files if not (Path(folder) / (key + ".pickle")).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing Meta-Album pickles in {folder}: {missing}")
        for domain in active:
            for key in self.groups[domain]:
                with (Path(folder) / (key + ".pickle")).open("rb") as handle:
                    pack = pickle.load(handle)
                images = np.asarray(pack["data"])
                labels = np.asarray(pack["labels"]).astype(str)
                if (images.dtype != np.uint8 or images.shape[1:] != (128, 128, 3)
                        or labels.shape != (len(images),)):
                    raise ValueError(f"{key}: expected 128x128 RGB uint8 images and one class label per image")
                self.images[key] = images
                classes, counts = np.unique(labels, return_counts=True)
                eligible = classes[counts >= self.max_shot + self.query].tolist()
                self.indices[key] = {c: np.flatnonzero(labels == c) for c in eligible}
                if domain in roles["source"]:
                    stream(config["class_split_seed"], key).shuffle(eligible)
                    held = max(5, round(len(eligible) * config["holdout_fraction"]))
                    pools = {"diagnostic": sorted(eligible[:held]), "train": sorted(eligible[held:])}
                else:
                    pools = {"outer": eligible}
                if any(len(pool) < 5 for pool in pools.values()):
                    raise ValueError(f"{key}: too few eligible classes for five-way episodes in {pools.keys()}")
                self.classes[key] = pools

    def episode(self, domain, partition, rng, device, variable=False):
        """A class-major episode: support [way * shot] and query [way * query] images.

        variable=False: 5-way with the config's shot (training; the original protocol, same random draws as before).
        variable=True: way drawn from eval_way (capped by the classes in the pool) and shot from eval_shot, then
        the classes and images, all from rng.
        """
        key = str(rng.choice(self.groups[domain]))
        pool = self.classes[key][partition]
        if variable:
            high = min(self.way_range[1], len(pool))
            if high < self.way_range[0]:
                raise ValueError(f"{key}/{partition}: {len(pool)} classes, fewer than the minimum way {self.way_range[0]}")
            way = int(rng.integers(self.way_range[0], high + 1))
            shot = int(rng.integers(self.shot_range[0], self.shot_range[1] + 1))
        else:
            way, shot = 5, self.shot
        classes = rng.choice(pool, size=way, replace=False).tolist()
        draws = np.stack([rng.choice(self.indices[key][c], shot + self.query, replace=False)
                          for c in classes])
        support, query = draws[:, :shot], draws[:, shot:]

        def tensor(indices):
            batch = self.images[key][indices.reshape(-1)]
            return torch.from_numpy(batch).permute(0, 3, 1, 2).to(device, dtype=torch.float32).div_(255)

        metadata = {"dataset": key, "way": way, "shot": shot, "classes": classes, "support": support.tolist(),
                    "query": query.tolist()}
        return tensor(support), tensor(query), metadata
