"""Index, actor-independent split and array loading for the extracted .npz clips."""
import csv, json
from pathlib import Path
import numpy as np

CLASSES = ["neutral", "happy", "sad", "angry", "fear", "disgust"]


def load_index(root):
    recs = []
    for corpus in ("ravdess", "cremad"):
        d = Path(root) / corpus
        idx = d / "index.csv"
        if not idx.exists():
            continue
        with open(idx, newline="") as f:
            for r in csv.DictReader(f):
                recs.append(dict(path=str(d / r["file"]), corpus=r["corpus"],
                                 actor=int(r["actor"]), label=int(r["label"])))
    return recs


def actor_split(recs, seed=0, frac=0.15):
    """Per corpus: ~70/15/15 of ACTORS into train/val/test (no actor in two splits).
    The split depends only on `seed` (fixed at 0), never on the training seed."""
    rs = np.random.RandomState(seed)
    split_actors = {"train": [], "val": [], "test": []}
    for corpus in sorted({r["corpus"] for r in recs}):
        actors = sorted({r["actor"] for r in recs if r["corpus"] == corpus})
        rs.shuffle(actors)
        n = len(actors); k = int(round(frac * n))
        for a in actors[:k]:
            split_actors["test"].append((corpus, a))
        for a in actors[k:2 * k]:
            split_actors["val"].append((corpus, a))
        for a in actors[2 * k:]:
            split_actors["train"].append((corpus, a))
    where = {key: s for s, lst in split_actors.items() for key in lst}
    out = {"train": [], "val": [], "test": []}
    for r in recs:
        out[where[(r["corpus"], r["actor"])]].append(r)
    return out, {s: [[c, int(a)] for c, a in lst] for s, lst in split_actors.items()}


def load_arrays(recs, load_frames=True):
    n = len(recs)
    mfcc = np.zeros((n, 40, 125), np.float32)
    frames = np.zeros((n, 8, 112, 112, 3), np.uint8) if load_frames else None
    y = np.zeros(n, np.int64)
    corpus = np.array([r["corpus"] for r in recs])
    for i, r in enumerate(recs):
        d = np.load(r["path"])
        mfcc[i] = d["mfcc"]
        if load_frames:
            frames[i] = d["frames"]
        y[i] = r["label"]
    return mfcc, frames, y, corpus
