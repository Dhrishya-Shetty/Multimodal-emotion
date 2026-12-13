"""Extract MFCC (40x125) + 8 face frames (112x112) from CREMA-D .flv clips.

Usage (put next to preprocess_ravdess.py):
    python preprocess_cremad.py --root data\\raw\\CREMA-D\\VideoFLV --out data\\processed\\cremad

File names look like 1001_DFA_ANG_XX.flv  (actor_sentence_emotion_level).
"""
import argparse, csv, sys
from pathlib import Path
import numpy as np
from preprocess_ravdess import load_audio, mfcc_125, face_frames, NAMES

LABELS = {"NEU": 0, "HAP": 1, "SAD": 2, "ANG": 3, "FEA": 4, "DIS": 5}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, fb_total, failed = [], 0, 0
    by_stem = {}
    for p in sorted(Path(a.root).rglob("*")):          # accept .flv and .mp4, one file per clip
        if p.suffix.lower() in (".flv", ".mp4"):
            by_stem.setdefault(p.stem, p)
    files = [by_stem[k] for k in sorted(by_stem)]
    print(f"Found {len(files)} unique clips")
    for n, p in enumerate(files, 1):
        parts = p.stem.split("_")
        if len(parts) != 4 or parts[2] not in LABELS:
            continue
        actor, label = int(parts[0]), LABELS[parts[2]]
        dst = out / f"{p.stem}.npz"
        if not dst.exists():
            try:
                mfcc = mfcc_125(load_audio(p))
                frames, fb = face_frames(p)
            except Exception as e:
                failed += 1
                print("FAILED", p.name, e, file=sys.stderr); continue
            fb_total += fb
            np.savez(dst, mfcc=mfcc, frames=frames, label=label, actor=actor)
        rows.append([dst.name, "cremad", actor, label, NAMES[label]])
        if len(rows) % 200 == 0:
            print(f"{len(rows)} clips done ({n}/{len(files)} scanned)", flush=True)
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "corpus", "actor", "label", "name"]); w.writerows(rows)
    print(f"Done: {len(rows)} clips (expected about 7442), failed: {failed}, "
          f"face-fallback frames: {fb_total}")


if __name__ == "__main__":
    main()
