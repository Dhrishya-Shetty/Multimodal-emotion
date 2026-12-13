"""Train/evaluate FusionModel (modes: fusion | audio | visual | concat) with actor-independent splits.

Smoke test (2-3 min):  python train_fusion.py --mode fusion --epochs 1 --limit 256
Full run:              python train_fusion.py --mode fusion --seed 0
Summary table:         python train_fusion.py --aggregate
"""
import argparse, glob, json, os, time
from pathlib import Path
import numpy as np
from data_utils import load_index, actor_split, load_arrays, CLASSES


def batches(n, bs, shuffle, rs):
    idx = rs.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def make_inputs(torch, mfcc, frames, idx):
    a = torch.from_numpy(mfcc[idx])
    f = None
    if frames is not None:
        f = torch.from_numpy(frames[idx]).permute(0, 1, 4, 2, 3).float().div_(255.0)
    return a, f


def evaluate(torch, model, mfcc, frames, y, bs=64):
    model.eval()
    preds, loss_sum = [], 0.0
    ce = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for idx in batches(len(y), bs, False, None):
            a, f = make_inputs(torch, mfcc, frames, idx)
            out = model(a, f)
            loss_sum += ce(out, torch.from_numpy(y[idx])).item()
            preds.append(out.argmax(1).numpy())
    p = np.concatenate(preds)
    return p, loss_sum / len(y)


def run(args):
    import torch
    from sklearn.metrics import classification_report, confusion_matrix
    from fusion_model import FusionModel
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rs = np.random.RandomState(args.seed)
    out_dir = Path(args.out); out_dir.mkdir(exist_ok=True)

    recs = load_index(args.data)
    split, split_actors = actor_split(recs)
    json.dump(split_actors, open(out_dir / "split_actors.json", "w"), indent=1)
    if args.limit:
        sub = np.random.RandomState(0)
        split = {k: [v[i] for i in sub.permutation(len(v))[:max(args.limit // (1 if k == "train" else 3), 16)]]
                 for k, v in split.items()}
    use_frames = args.mode != "audio"
    data = {k: load_arrays(v, use_frames) for k, v in split.items()}
    print({k: len(v) for k, v in split.items()}, flush=True)

    mu = data["train"][0].mean(axis=(0, 2), keepdims=True)           # per-coefficient, train only
    sd = data["train"][0].std(axis=(0, 2), keepdims=True) + 1e-6
    for k in data:
        m, fr, y, c = data[k]
        data[k] = ((m - mu) / sd, fr, y, c)

    model = FusionModel(mode=args.mode)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ce = torch.nn.CrossEntropyLoss()
    tm, tf, ty, _ = data["train"]
    vm, vf, vy, _ = data["val"]
    hist, best, ep_times = [], -1.0, []
    ckpt = out_dir / f"{args.mode}_seed{args.seed}.pth"
    for ep in range(1, args.epochs + 1):
        t0 = time.time(); model.train(); correct = 0; loss_sum = 0.0
        for idx in batches(len(ty), args.batch, True, rs):
            a, f = make_inputs(torch, tm, tf, idx)
            yb = torch.from_numpy(ty[idx])
            out = model(a, f); loss = ce(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (out.argmax(1) == yb).sum().item(); loss_sum += loss.item() * len(idx)
        vp, vl = evaluate(torch, model, vm, vf, vy)
        row = dict(epoch=ep, train_loss=loss_sum / len(ty), train_acc=100 * correct / len(ty),
                   val_loss=vl, val_acc=100 * float((vp == vy).mean()))
        ep_times.append(time.time() - t0); hist.append(row)
        print(f"Epoch {ep}: Train={row['train_acc']:.1f}% Val={row['val_acc']:.1f}% "
              f"(loss {row['train_loss']:.3f}/{row['val_loss']:.3f}) {ep_times[-1]:.0f}s", flush=True)
        if row["val_acc"] > best:
            best = row["val_acc"]; torch.save(model.state_dict(), ckpt)

    model.load_state_dict(torch.load(ckpt)); res = dict(mode=args.mode, seed=args.seed,
        params=n_params, best_val_acc=best, sec_per_epoch=float(np.mean(ep_times)), history=hist,
        sizes={k: len(v[2]) for k, v in data.items()})
    for name in ("val", "test"):
        m, fr, y, c = data[name]
        p, _ = evaluate(torch, model, m, fr, y)
        rep = classification_report(y, p, labels=list(range(6)), target_names=CLASSES,
                                    output_dict=True, zero_division=0)
        res[name] = dict(acc=100 * float((p == y).mean()), macro_f1=rep["macro avg"]["f1-score"],
                         report=rep, confusion=confusion_matrix(y, p, labels=list(range(6))).tolist(),
                         per_corpus={cc: dict(n=int((c == cc).sum()),
                                              acc=100 * float((p[c == cc] == y[c == cc]).mean()))
                                     for cc in sorted(set(c)) if (c == cc).any()})
    # CPU inference time, batch size 1
    m, fr, y, _ = data["test"]; model.eval(); ts = []
    with torch.no_grad():
        for i in range(min(40, len(y))):
            a, f = make_inputs(torch, m, fr, np.array([i]))
            t0 = time.perf_counter(); model(a, f); ts.append(time.perf_counter() - t0)
    res["infer_ms_per_clip"] = 1000 * float(np.median(ts[5:] or ts))
    json.dump(res, open(out_dir / f"{args.mode}_seed{args.seed}.json", "w"), indent=1)
    print(f"TEST acc {res['test']['acc']:.2f}%  macro-F1 {res['test']['macro_f1']:.3f}  "
          f"per-corpus {res['test']['per_corpus']}  params {n_params:,}")


def aggregate(out):
    rows = {}
    for f in sorted(glob.glob(str(Path(out) / "*_seed*.json"))):
        r = json.load(open(f)); rows.setdefault(r["mode"], []).append(r)
    lines = ["mode,seeds,params,val_acc_mean,val_acc_sd,test_acc_mean,test_acc_sd,test_macroF1_mean,"
             "test_macroF1_sd,ravdess_test_acc_mean,cremad_test_acc_mean,sec_per_epoch,infer_ms"]
    for mode, rs_ in rows.items():
        g = lambda fn: np.array([fn(r) for r in rs_], float)
        sdv = lambda a: a.std(ddof=1) if len(a) > 1 else float("nan")
        va, te, f1 = g(lambda r: r["val"]["acc"]), g(lambda r: r["test"]["acc"]), g(lambda r: r["test"]["macro_f1"])
        rv = g(lambda r: r["test"]["per_corpus"].get("ravdess", {}).get("acc", np.nan))
        cr = g(lambda r: r["test"]["per_corpus"].get("cremad", {}).get("acc", np.nan))
        lines.append(f"{mode},{len(rs_)},{rs_[0]['params']},{va.mean():.2f},{sdv(va):.2f},{te.mean():.2f},"
                     f"{sdv(te):.2f},{f1.mean():.3f},{sdv(f1):.3f},{np.nanmean(rv):.2f},{np.nanmean(cr):.2f},"
                     f"{g(lambda r: r['sec_per_epoch']).mean():.0f},{g(lambda r: r['infer_ms_per_clip']).mean():.1f}")
    open(Path(out) / "summary.csv", "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fusion", choices=["fusion", "audio", "visual", "concat"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="results")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only N training clips")
    ap.add_argument("--aggregate", action="store_true")
    a = ap.parse_args()
    aggregate(a.out) if a.aggregate else run(a)
