"""How much of each clip's speech is kept by the 125-frame (1.25 s) MFCC window?

Re-applies EXACTLY the audio steps of preprocess_ravdess.py (16 kHz mono, amplitude
normalisation, 30 dB trim of leading/trailing silence, 25 ms window / 10 ms hop) to the raw
videos, but only counts frames instead of building features.

Run from the project root:
    python audio_length_stats.py
(optional)  --ravdess <folder>  --cremad <folder>
Takes a few minutes (it decodes the audio of every clip, using all CPU cores).
Output: results/audio_length_stats.csv (one row per clip) and a summary printed below.
"""
import argparse, csv, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

SR, HOP, N_FRAMES = 16000, 160, 125
R_LABELS = {"01", "03", "04", "05", "06", "07"}
C_LABELS = {"NEU", "HAP", "SAD", "ANG", "FEA", "DIS"}


def load_audio(path):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-ac", "1",
           "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, dtype=np.float32)


def measure(item):
    corpus, path = item
    try:
        import librosa
        y = load_audio(path)
        raw_s = len(y) / SR
        y = y / (np.abs(y).max() + 1e-8)
        y, _ = librosa.effects.trim(y, top_db=30)
        n = 1 + len(y) // HOP                      # MFCC frames (librosa centre=True)
        return corpus, Path(path).stem, round(raw_s, 3), n
    except Exception as e:
        return corpus, Path(path).stem, None, str(e)


def collect(ravdess_root, cremad_root):
    items = []
    for p in sorted(Path(ravdess_root).rglob("*.mp4")):
        s = p.stem.split("-")
        if len(s) == 7 and s[0] == "01" and s[2] in R_LABELS:
            items.append(("ravdess", str(p)))
    by_stem = {}
    for p in sorted(Path(cremad_root).rglob("*")):
        if p.suffix.lower() in (".flv", ".mp4"):
            by_stem.setdefault(p.stem, p)
    for k in sorted(by_stem):
        s = k.split("_")
        if len(s) == 4 and s[2] in C_LABELS:
            items.append(("cremad", str(by_stem[k])))
    return items


def summarise(rows):
    print(f"\n{'corpus':8s} {'clips':>6s} {'raw s (median)':>15s} {'speech frames: median':>22s} "
          f"{'longer than 125':>16s} {'padded (<125)':>14s} {'avg. share of speech kept':>26s}")
    for corpus in ("ravdess", "cremad", "both"):
        r = [x for x in rows if corpus == "both" or x[0] == corpus]
        if not r:
            continue
        n = np.array([x[3] for x in r]); raw = np.array([x[2] for x in r])
        kept = np.minimum(n, N_FRAMES) / n
        print(f"{corpus:8s} {len(r):6d} {np.median(raw):15.2f} {np.median(n):22.0f} "
              f"{100*(n > N_FRAMES).mean():15.1f}% {100*(n < N_FRAMES).mean():13.1f}% {100*kept.mean():25.1f}%")
        q = np.percentile(n, [10, 25, 50, 75, 90])
        print(f"{'':8s} speech frames after trimming, percentiles 10/25/50/75/90: {np.round(q).astype(int).tolist()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess", default=r"data\raw\RAVDESS\Video_Speech_Actors_01-24")
    ap.add_argument("--cremad", default=r"data\raw\CREMA-D\VideoFLV")
    ap.add_argument("--out", default="results/audio_length_stats.csv")
    a = ap.parse_args()
    items = collect(a.ravdess, a.cremad)
    print(f"{len(items)} clips found (expected 1056 RAVDESS + about 7441 CREMA-D)")
    if not items:
        sys.exit("No clips found - check the folder paths (use --ravdess and --cremad).")
    with Pool() as pool:
        res = []
        for i, r in enumerate(pool.imap(measure, items, chunksize=8), 1):
            res.append(r)
            if i % 500 == 0:
                print(f"  {i}/{len(items)}", flush=True)
    bad = [r for r in res if r[2] is None]
    good = [r for r in res if r[2] is not None]
    if bad:
        print(f"{len(bad)} clips failed, e.g. {bad[0]}")
    Path(a.out).parent.mkdir(exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["corpus", "clip", "raw_seconds", "speech_frames_after_trim"]); w.writerows(good)
    summarise(good)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()