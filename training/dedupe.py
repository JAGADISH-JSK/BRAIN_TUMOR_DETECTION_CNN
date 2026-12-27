"""Group similar images without removing files. Also compare horizontal mirrors."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from backend.config import CLASS_NAMES


def images(root):
    paths = sorted(p for p in root.glob("*/*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                   and p.relative_to(root).parts[0] in {"Training", "Testing"})
    if not paths:
        raise ValueError(f"No scans under {root}")
    return paths


def thumbnail(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("L").resize((48, 48)))


def groups_for(thumbnails, cutoff=0.995):
    n = len(thumbnails)
    parents = np.arange(n)

    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    x = thumbnails.astype(np.float32).reshape(n, -1)
    x -= x.mean(axis=1, keepdims=True)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("Constant images in dataset. Inspect before training.")
    x /= lengths
    mirror = x.reshape(thumbnails.shape)[:, :, ::-1].reshape(n, -1)
    with threadpool_limits(limits=4):
        for start in range(0, n, 256):
            block = x[start:start+256]
            sims = np.maximum(block @ x[:start+256].T, block @ mirror[:start+256].T)
            for i, j in zip(*np.where(sims >= cutoff)):
                if j < start + i:
                    parents[find(start+i)] = find(j)
    return np.array([find(i) for i in range(n)])


def partition(paths, groups, seed=42):
    labels = np.array([CLASS_NAMES.index(p.split("/")[1]) for p in paths])
    test = np.array([p.startswith("Testing/") for p in paths])
    available = ~test & ~np.isin(groups, groups[test])
    # One representative per group. Exclude conflicting training annotations.
    by_group = {}
    for i in np.flatnonzero(available):
        by_group.setdefault(groups[i], []).append(i)
    reps = [ids[0] for ids in by_group.values() if len(set(labels[ids])) == 1]
    fit, val = train_test_split(reps, test_size=.15, random_state=seed, stratify=labels[reps])
    return dict(labels=labels, train=np.array(fit), validation=np.array(val),
                test=np.flatnonzero(test), overlap=np.flatnonzero(~test & ~available))


def audit(root, output):
    paths = images(root)
    names = np.array([p.relative_to(root).as_posix() for p in paths])
    groups = groups_for(np.stack([thumbnail(p) for p in paths]))
    split = partition(names, groups)
    output.mkdir(exist_ok=True, parents=True)
    np.savez(output / "split.npz", paths=names, groups=groups, **split)
    print({k: len(v) for k, v in split.items()})
    print("Distinct test groups", len(np.unique(groups[split["test"]])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("weights/research"))
    args = parser.parse_args()
    audit(args.data_dir, args.output)
