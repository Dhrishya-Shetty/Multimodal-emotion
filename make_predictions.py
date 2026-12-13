"""Re-create per-clip test predictions from the 12 saved checkpoints (4 models x 3 seeds).

Run from the project root (the folder that contains train_fusion.py):
    python make_predictions.py

It does NOT retrain anything. It rebuilds the same actor-independent test split,
applies the same training-set MFCC normalisation, runs each checkpoint on the test
clips with the same evaluate() function used in train_fusion.py, and checks that
the accuracy matches what was saved in results/<mode>_seed<k>.json.

Output: results/test_predictions.npz
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data_utils import load_index, actor_split, load_arrays, CLASSES
from fusion_model import FusionModel
from train_fusion import evaluate

DATA = "data/processed"
OUT = Path("results")
MODES = ["audio", "visual", "concat", "fusion"]
SEEDS = [0, 1, 2]

recs = load_index(DATA)
split, split_actors = actor_split(recs)
print("clips per split:", {k: len(v) for k, v in split.items()})

# 1) is the rebuilt split the one used for the experiments?
saved_path = OUT / "split_actors.json"
if saved_path.exists():
    saved = json.load(open(saved_path))
    same = saved == split_actors
    print("split matches results/split_actors.json:", same)
    if not same:
        sys.exit("STOP: the rebuilt split differs from the saved one. Send me this message.")

# 2) normalisation statistics from TRAINING clips only (as in train_fusion.py)
tr_mfcc, _, _, _ = load_arrays(split["train"], load_frames=False)
mu = tr_mfcc.mean(axis=(0, 2), keepdims=True)
sd = tr_mfcc.std(axis=(0, 2), keepdims=True) + 1e-6
del tr_mfcc

# 3) test arrays
t_mfcc, t_frames, y, corpus = load_arrays(split["test"], load_frames=True)
t_mfcc = (t_mfcc - mu) / sd
actor = np.array([r["actor"] for r in split["test"]])
print("test clips:", len(y))

store = {"y_true": y, "corpus": corpus, "actor": actor}
all_ok = True
for mode in MODES:
    for seed in SEEDS:
        ckpt = OUT / f"{mode}_seed{seed}.pth"
        model = FusionModel(mode=mode)
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        frames = None if mode == "audio" else t_frames
        pred, _ = evaluate(torch, model, t_mfcc, frames, y)
        acc = 100 * float((pred == y).mean())
        store[f"{mode}_seed{seed}"] = pred.astype(np.int64)
        js = OUT / f"{mode}_seed{seed}.json"
        note = ""
        if js.exists():
            saved_acc = json.load(open(js))["test"]["acc"]
            ok = abs(acc - saved_acc) < 0.01
            all_ok &= ok
            note = f"(saved {saved_acc:.2f}%)  {'OK' if ok else 'MISMATCH'}"
        print(f"{mode:7s} seed{seed}: test acc {acc:6.2f}%  {note}")

np.savez_compressed(OUT / "test_predictions.npz", **store)
print("\nSaved results/test_predictions.npz")
print("ALL MATCH the saved results" if all_ok else "SOME RESULTS DO NOT MATCH - send me this output")