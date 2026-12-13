"""CPU latency and memory benchmark for the four models (batch size 1, model forward pass only).

Run from the project root (next to train_fusion.py):
    python benchmark_latency.py

For each model it loads the seed-0 checkpoint, runs 20 warm-up passes and then 200 timed
passes (one test clip each, batch size 1, torch.no_grad, eval mode) and reports median, mean,
SD and 95th percentile in ms. Each model runs in its own process so peak memory is separate.
Input arrays are already pre-processed (MFCC + 8 face frames): audio feature extraction,
face detection and cropping are NOT included in these timings.
"""
import argparse, json, os, platform, subprocess, sys, time
import numpy as np

WARMUP, TIMED = 20, 200
MODES = ["audio", "visual", "concat", "fusion"]


def peak_working_set_mb():
    """Peak resident memory of this process in MB (Windows and Linux)."""
    if sys.platform.startswith("win"):
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        c = PMC(); c.cb = ctypes.sizeof(PMC)
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
        return c.PeakWorkingSetSize / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def worker(mode, data_root, ckpt_dir):
    import torch
    from data_utils import load_index, actor_split, load_arrays
    from fusion_model import FusionModel
    base_mb = peak_working_set_mb()
    recs = load_index(data_root)
    split, _ = actor_split(recs)
    test = split["test"][:TIMED]
    mfcc, frames, _, _ = load_arrays(test, load_frames=(mode != "audio"))
    model = FusionModel(mode=mode)
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, f"{mode}_seed0.pth"), map_location="cpu"))
    model.eval()
    a_all = [torch.from_numpy(mfcc[i:i + 1]) for i in range(len(test))]
    f_all = [None] * len(test) if frames is None else \
        [torch.from_numpy(frames[i:i + 1]).permute(0, 1, 4, 2, 3).float().div_(255.0) for i in range(len(test))]
    before_run_mb = peak_working_set_mb()
    ts = []
    with torch.no_grad():
        for _ in range(WARMUP):
            model(a_all[0], f_all[0])
        for i in range(len(test)):
            t0 = time.perf_counter(); model(a_all[i], f_all[i]); ts.append(time.perf_counter() - t0)
    ms = 1000 * np.array(ts)
    print(json.dumps(dict(mode=mode, n=len(ms), median=float(np.median(ms)), mean=float(ms.mean()),
                          sd=float(ms.std(ddof=1)), p95=float(np.percentile(ms, 95)),
                          peak_mb=peak_working_set_mb(), before_run_mb=before_run_mb,
                          threads=torch.get_num_threads())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode"); ap.add_argument("--data", default="data/processed"); ap.add_argument("--ckpt", default="results")
    a = ap.parse_args()
    if a.mode:
        worker(a.mode, a.data, a.ckpt); return
    import torch
    print(f"Python {platform.python_version()} | torch {torch.__version__} | numpy {np.__version__} | "
          f"threads {torch.get_num_threads()} | {platform.processor()}")
    print(f"Protocol: batch size 1, {WARMUP} warm-up passes, then {TIMED} timed passes (one clip each), model forward only\n")
    rows = []
    for m in MODES:
        out = subprocess.run([sys.executable, __file__, "--mode", m, "--data", a.data, "--ckpt", a.ckpt],
                             capture_output=True, text=True)
        if out.returncode != 0:
            print(out.stderr[-1500:]); sys.exit(f"{m} failed")
        rows.append(json.loads(out.stdout.strip().splitlines()[-1]))
    print(f"{'model':8s} {'n':>4s} {'median':>8s} {'mean':>8s} {'sd':>7s} {'p95':>8s} {'peak MB':>9s}")
    for r in rows:
        print(f"{r['mode']:8s} {r['n']:4d} {r['median']:8.1f} {r['mean']:8.1f} {r['sd']:7.1f} {r['p95']:8.1f} {r['peak_mb']:9.0f}")
    json.dump(rows, open(os.path.join(a.ckpt, "latency_benchmark.json"), "w"), indent=1)
    print("\nSaved results/latency_benchmark.json  (ms per clip; peak MB = whole-process peak memory)")


if __name__ == "__main__":
    main()