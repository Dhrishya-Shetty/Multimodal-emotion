# Run from the folder that contains data\processed :  python make_fig4.py
import glob, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
CLASSES = ["neutral","happy","sad","angry","fear","disgust"]
root = "data/processed"
fig, axes = plt.subplots(2, 6, figsize=(7.2, 2.6))
for r, corpus in enumerate(["ravdess", "cremad"]):
    files = sorted(glob.glob(os.path.join(root, corpus, "*.npz")) or glob.glob(os.path.join(root, "**", corpus + "*", "*.npz"), recursive=True))
    print(corpus, len(files), "files")
    found = {}
    for f in files:
        z = np.load(f, allow_pickle=True)
        lab = z["label"].item() if z["label"].ndim == 0 else z["label"]
        lab = CLASSES[int(lab)] if not isinstance(lab, str) else lab
        if lab in CLASSES and lab not in found:
            found[lab] = z["frames"][4]          # middle frame, 112x112x3 uint8
        if len(found) == 6: break
    for c, name in enumerate(CLASSES):
        ax = axes[r, c]; ax.axis("off")
        if name in found: ax.imshow(found[name])
plt.subplots_adjust(wspace=0.03, hspace=0.03, left=0, right=1, top=1, bottom=0)
plt.savefig("Figure4_samples.png", dpi=300); print("saved Figure4_samples.png")