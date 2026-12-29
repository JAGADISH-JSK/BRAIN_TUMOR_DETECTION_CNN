"""Fixed split definitions and manifest checks shared by training and evaluation."""
import itertools
import json

import numpy as np

from training.grouped_pilot import FOLDS
from training.phase5_data import CACHE, SEED
from training.prepare import file_digest
from training.region_sources import ROOT, OUT

BACKBONES = ("densenet121", "efficientnet_v2_b0", "convnext_tiny")
CONTROL = "dense_without_masks"
SPLITS = [(k,) for k in range(FOLDS)] + list(itertools.combinations(range(FOLDS), 2))
PLAN = dict(seed=SEED, members=list(BACKBONES), epochs=16, batch=128, views=2,
            hidden=128, lr=.0015, mask_weight=.35, class_weight_power=-.35,
            inner="all four other folds", weight_penalty=.01,
            prior_share=.75, primary="prior_plus_weighted")


def split_id(held):
    if held not in SPLITS:
        raise ValueError("Unexpected holdout")
    return "-".join(map(str, held))


def partition(fold, groups, held):
    split_id(held)
    mask = np.isin(fold, held)
    train, test = np.flatnonzero(~mask), np.flatnonzero(mask)
    if not len(test) or not len(train) or np.intersect1d(groups[train], groups[test]).size:
        raise ValueError("Invalid group partition")
    return train, test


def targets(info, n):
    meta = json.loads((OUT / "masks.json").read_text())
    path = ROOT / "targets.npz"
    if meta["manifest"] != info["manifest"] or meta["sha256"] != file_digest(path):
        raise ValueError("Mask provenance mismatch")
    with np.load(path) as data:
        masks, centers = data["masks"], data["centers"]
    if (masks.shape != (n, 7, 7) or centers.shape != masks.shape or
            not np.isfinite(masks).all() or masks.min() < 0 or masks.max() > 1.0001 or
            sum(masks.sum(axis=(1, 2)) > 0) != meta["masks"]):
        raise ValueError("Invalid masks")
    return meta, masks, centers


def cache_for(name):
    if name not in BACKBONES:
        raise ValueError("Unexpected backbone")
    return CACHE if name == BACKBONES[0] else CACHE / name


def recipe(info, meta):
    return dict(PLAN, manifest=info["manifest"], targets=meta["sha256"],
                cache={name: file_digest(cache_for(name) / "ready.json") for name in BACKBONES})
