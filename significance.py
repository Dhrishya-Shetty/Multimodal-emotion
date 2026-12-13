"""Significance analysis from results/test_predictions.npz (4 models x 3 seeds, 1,318 test clips).
Usage: python significance.py [path/to/test_predictions.npz]
"""
import sys, json
import numpy as np
from scipy.stats import binomtest

path = sys.argv[1] if len(sys.argv) > 1 else "test_predictions.npz"
d = np.load(path, allow_pickle=True)
y, corpus, actor = d["y_true"], d["corpus"], d["actor"]
MODELS = ["audio", "visual", "concat", "fusion"]
SEEDS = [0, 1, 2]
NAMES = {"audio": "Audio-only", "visual": "Visual-only", "concat": "Concatenation", "fusion": "Transformer"}
K = 6
B = 10000
rng = np.random.default_rng(12345)

pred = {m: np.stack([d[f"{m}_seed{s}"] for s in SEEDS]) for m in MODELS}      # [3, N]

# actors are identified by (corpus, actor id)
keys = sorted({(c, int(a)) for c, a in zip(corpus, actor)})
aidx = np.array([keys.index((c, int(a))) for c, a in zip(corpus, actor)])
A = len(keys)
a_corpus = np.array([k[0] for k in keys])

# per-actor confusion matrices: conf[m][actor, seed, true, pred]
conf = {}
for m in MODELS:
    cm = np.zeros((A, len(SEEDS), K, K), np.int64)
    for s in range(len(SEEDS)):
        np.add.at(cm, (aidx, s, y, pred[m][s]), 1)
    conf[m] = cm


def metrics_from_conf(cm):
    """cm [..., K, K] summed over actors -> (acc, macroF1) averaged over the seed axis (axis -3)."""
    tp = np.einsum("...ii->...i", cm).astype(float)
    acc = tp.sum(-1) / cm.sum((-1, -2))
    prec = tp / np.maximum(cm.sum(-2), 1)
    rec = tp / np.maximum(cm.sum(-1), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return acc, f1.mean(-1)


# actor-level bootstrap, stratified by corpus (resample actors within each corpus)
groups = [np.where(a_corpus == c)[0] for c in sorted(set(a_corpus))]
boot_idx = np.concatenate([g[rng.integers(0, len(g), (B, len(g)))] for g in groups], axis=1)  # [B, A]


def boot_metric(m):
    # sum confusion over resampled actors: [B, seeds, K, K]
    cm = conf[m][boot_idx].sum(axis=1)
    acc, f1 = metrics_from_conf(cm)                     # [B, seeds]
    return acc.mean(1) * 100, f1.mean(1)


def point(m):
    cm = conf[m].sum(0)                                  # [seeds, K, K]
    acc, f1 = metrics_from_conf(cm)
    return acc.mean() * 100, f1.mean(), acc * 100


def ci(x):
    return np.percentile(x, [2.5, 97.5])


out = {}
print("=== Per-model results (mean over 3 seeds), 95% actor-level bootstrap CI ===")
bm = {}
for m in MODELS:
    acc, f1, per_seed = point(m)
    ba, bf = boot_metric(m)
    bm[m] = (ba, bf)
    la, ua = ci(ba); lf, uf = ci(bf)
    print(f"{NAMES[m]:14s} acc {acc:5.1f}% [{la:4.1f}, {ua:4.1f}]   macro-F1 {f1:.3f} [{lf:.3f}, {uf:.3f}]   seeds {np.round(per_seed,1)}")
    out[m] = dict(acc=acc, acc_ci=[la, ua], f1=f1, f1_ci=[lf, uf], per_seed=per_seed.tolist())

print("\n=== Paired differences (accuracy, percentage points; macro-F1) ===")
pairs = [("concat", "audio"), ("concat", "fusion"), ("audio", "fusion"), ("concat", "visual")]
# per-clip correctness for McNemar and per-actor accuracy
for p, q in pairs:
    da = bm[p][0] - bm[q][0]; df = bm[p][1] - bm[q][1]
    pa, pf = point(p), point(q)
    dacc = pa[0] - pf[0]; dF = pa[1] - pf[1]
    la, ua = ci(da); lf, uf = ci(df)
    # share of bootstrap resamples where the difference is <= 0
    pb = 2 * min((da <= 0).mean(), (da >= 0).mean())
    print(f"{NAMES[p]} - {NAMES[q]}: acc diff {dacc:+.1f} pp [{la:+.1f}, {ua:+.1f}] (bootstrap two-sided p~{max(pb,1/B):.4f});"
          f"  macro-F1 diff {dF:+.3f} [{lf:+.3f}, {uf:+.3f}]")
    # McNemar per matched seed (clip level)
    rows = []
    for s in SEEDS:
        cp = pred[p][s] == y; cq = pred[q][s] == y
        b = int((cp & ~cq).sum()); c = int((~cp & cq).sum())
        pv = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
        rows.append((s, b, c, pv, 100 * (cp.mean() - cq.mean())))
        print(f"    seed {s}: {NAMES[p]} right/{NAMES[q]} wrong = {b}, reverse = {c}, McNemar exact p = {pv:.2g}, diff {rows[-1][4]:+.1f} pp")
    # actor-level consistency: mean accuracy per actor over seeds
    apa = np.array([[(pred[p][:, aidx == i] == y[aidx == i]).mean() for i in range(A)]])[0]
    apq = np.array([[(pred[q][:, aidx == i] == y[aidx == i]).mean() for i in range(A)]])[0]
    wins = int((apa > apq).sum()); loss = int((apa < apq).sum()); ties = A - wins - loss
    sp = binomtest(wins, wins + loss, 0.5).pvalue if wins + loss else 1.0
    print(f"    actors where {NAMES[p]} > {NAMES[q]}: {wins}/{A} (lower {loss}, tied {ties}); sign test p = {sp:.3g}")
    out[f"{p}-{q}"] = dict(acc_diff=dacc, acc_diff_ci=[la, ua], f1_diff=dF, f1_diff_ci=[lf, uf],
                           mcnemar=[dict(seed=r[0], b=r[1], c=r[2], p=r[3]) for r in rows],
                           actor_wins=[wins, loss, ties], sign_p=sp)

print("\n=== Per-corpus accuracy (mean of seeds) ===")
for m in MODELS:
    for cc in sorted(set(corpus)):
        msk = corpus == cc
        print(f"{NAMES[m]:14s} {cc:8s} n={msk.sum():4d} acc {100*np.mean([(pred[m][s][msk]==y[msk]).mean() for s in SEEDS]):.1f}%")

json.dump(out, open("significance_results.json", "w"), indent=1, default=float)
print("\nSaved significance_results.json")