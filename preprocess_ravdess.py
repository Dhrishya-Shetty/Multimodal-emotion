"""Extract MFCC (40x125) and 8 face frames (112x112) from RAVDESS audio-visual clips.

Usage (from the repo folder):
    pip install opencv-python librosa imageio-ffmpeg numpy
    python preprocess_ravdess.py --root data\\raw\\RAVDESS\\Video_Speech_Actors_01-24 --out data\\processed\\ravdess

Only modality 01 (audio-visual) files are used; modality 02 files are video-only (no sound)
and are skipped. Emotions: 01 neutral, 03 happy, 04 sad, 05 angry, 06 fear, 07 disgust.
Calm (02) and surprised (08) are excluded -> 44 clips per actor, 1,056 in total.
"""
import argparse, csv, subprocess, sys
from pathlib import Path
import numpy as np
import cv2

LABELS = {"01": 0, "03": 1, "04": 2, "05": 3, "06": 4, "07": 5}   # neutral..disgust
NAMES = ["neutral", "happy", "sad", "angry", "fear", "disgust"]
SR, N_MFCC, N_FRAMES, N_VIS = 16000, 40, 125, 8
if hasattr(cv2, "CascadeClassifier"):
    FACE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
else:
    FACE = None
    print("WARNING: this OpenCV has no face detector; run: pip install \"opencv-python<5\"")


def load_audio(path):
    import imageio_ffmpeg
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(path), "-vn", "-ac", "1",
           "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def mfcc_125(y):
    import librosa
    y = y / (np.abs(y).max() + 1e-8)                          # amplitude normalisation
    y, _ = librosa.effects.trim(y, top_db=30)                 # drop leading/trailing silence
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC, n_fft=400, hop_length=160)  # 25 ms / 10 ms
    if m.shape[1] < N_FRAMES:
        m = np.pad(m, ((0, 0), (0, N_FRAMES - m.shape[1])))
    return m[:, :N_FRAMES].astype(np.float32)


def face_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    if not frames:
        raise RuntimeError("no video frames")
    idx = np.linspace(0, len(frames) - 1, N_VIS).round().astype(int)   # 8 uniformly spaced
    out, last, fallback = [], None, 0
    for i in idx:
        f = frames[i]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        det = FACE.detectMultiScale(g, 1.1, 5, minSize=(80, 80)) if FACE is not None else []
        if len(det):
            x, y, w, h = max(det, key=lambda b: b[2] * b[3])
            m = int(0.15 * max(w, h))
            last = (max(x - m, 0), max(y - m, 0), x + w + m, y + h + m)
        elif last is None:                                   # no face yet: centre square
            H, W = g.shape
            s = min(H, W)
            last = ((W - s) // 2, (H - s) // 2, (W + s) // 2, (H + s) // 2)
            fallback += 1
        else:
            fallback += 1
        x0, y0, x1, y1 = last
        crop = f[y0:y1, x0:x1]
        crop = cv2.resize(crop, (112, 112))
        out.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    return np.stack(out).astype(np.uint8), fallback          # [8,112,112,3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, fb_total = [], 0
    files = sorted(Path(a.root).rglob("*.mp4"))
    for n, p in enumerate(files, 1):
        parts = p.stem.split("-")
        if len(parts) != 7 or parts[0] != "01" or parts[2] not in LABELS:
            continue
        actor = int(parts[6]); label = LABELS[parts[2]]
        dst = out / f"{p.stem}.npz"
        if not dst.exists():
            try:
                mfcc = mfcc_125(load_audio(p))
                frames, fb = face_frames(p)
            except Exception as e:
                print("FAILED", p.name, e, file=sys.stderr); continue
            fb_total += fb
            np.savez(dst, mfcc=mfcc, frames=frames, label=label, actor=actor)
        rows.append([dst.name, "ravdess", actor, label, NAMES[label]])
        if len(rows) % 50 == 0:
            print(f"{len(rows)} clips done ({n}/{len(files)} files scanned)", flush=True)
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "corpus", "actor", "label", "name"]); w.writerows(rows)
    print(f"Done: {len(rows)} clips (expected 1056). Frames using face fallback: {fb_total}")


if __name__ == "__main__":
    main()
