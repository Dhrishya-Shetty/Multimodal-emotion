"""Class-wise clip counts per corpus and split (same actor split as the experiments).
Run from the project root:  python class_counts.py
"""
import csv
from collections import Counter
from data_utils import load_index, actor_split, CLASSES

recs = load_index("data/processed")
split, split_actors = actor_split(recs)

lines = []
def out(s=""):
    print(s); lines.append(s)

header = f"{'corpus':8s} {'split':6s} {'actors':>6s} " + " ".join(f"{c:>8s}" for c in CLASSES) + f" {'total':>6s}"
out(header); out("-" * len(header))
rows = [["corpus", "split", "actors"] + CLASSES + ["total"]]
for corpus in ("ravdess", "cremad"):
    tot = Counter()
    for s in ("train", "val", "test"):
        rs = [r for r in split[s] if r["corpus"] == corpus]
        cnt = Counter(r["label"] for r in rs)
        n_act = len({r["actor"] for r in rs})
        vals = [cnt.get(i, 0) for i in range(6)]
        tot.update(cnt)
        out(f"{corpus:8s} {s:6s} {n_act:6d} " + " ".join(f"{v:8d}" for v in vals) + f" {sum(vals):6d}")
        rows.append([corpus, s, n_act] + vals + [sum(vals)])
    vals = [tot.get(i, 0) for i in range(6)]
    out(f"{corpus:8s} {'ALL':6s} {'':6s} " + " ".join(f"{v:8d}" for v in vals) + f" {sum(vals):6d}")
    rows.append([corpus, "all", ""] + vals + [sum(vals)])
    out()
allc = Counter(r["label"] for r in recs)
out(f"{'both':8s} {'ALL':6s} {'':6s} " + " ".join(f"{allc.get(i,0):8d}" for i in range(6)) + f" {len(recs):6d}")
rows.append(["both", "all", ""] + [allc.get(i, 0) for i in range(6)] + [len(recs)])
with open("results/class_counts.csv", "w", newline="") as f:
    csv.writer(f).writerows(rows)
print("\nSaved results/class_counts.csv")