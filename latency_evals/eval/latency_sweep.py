"""
Latency sweep: 4 models × 7 batch sizes × {CPU, GPU}, 10,000 timed calls each, with 95% CIs.

    models       dit_cfm_20M, dit_cfm_7M (teachers), swi_dit_4_256 (4_256 SWI_DiT base, alpha 0.5),
                 gru3_1L_256 (GRU3 base, alpha 0.5)
    batch sizes  1 2 4 8 16 32 64 windows per call
    one call     euler_sample for the whole batch: 1 future per window (--n_samples), 20 Euler
                 steps, fp32, the batch in one model call (no chunking)

Timing is eval/latency.py's method:
- Test windows are moved to the device beforehand, and each batch is gathered before its clock
  starts, so only sampling is timed.
- On CUDA every call is synchronized.
- --n_warmup untimed calls come first.
- On CPU, torch uses --threads intra-op threads (default: all cores the job has) and 1
  inter-op thread.

Subcommands (run from the repo root):
    python latency_evals/eval/latency_sweep.py run --device cuda                       # all models, all batch sizes
    python latency_evals/eval/latency_sweep.py run --device cpu --models dit_cfm_7M --threads 32
    python latency_evals/eval/latency_sweep.py collect                                 # tables + plot
    python latency_evals/eval/latency_sweep.py run --device cpu --random_weights --synthetic \
        --n_calls 200 --batch_sizes 1 4                                                # local smoke test

Outputs, in latency_evals/results/:
- <cpu|gpu>/<model>_b<B>.json holds the summary, settings and hardware.
- <cpu|gpu>/<model>_b<B>.npy holds the raw per-call times in ms.
- collect writes summary.md, summary.json and latency.png.

Resume:
- Timings are saved every --save_every calls to <model>_b<B>.partial.npy.
- A rerun with the same settings carries on from there. It skips finished (model, batch)
  pairs and restarts a pair whose partial timings came from different hardware or settings.
- So a Slurm job cut off by its time limit just needs the same command again; submit.sh
  chains those links for you.

Confidence intervals (95%), per (device, model, batch size):
- mean ms/call: batch means. The 10,000 calls are cut into 50 consecutive blocks, and a
  t-interval is taken on the 50 block means. This holds up under the autocorrelation that
  consecutive calls have (clock boost, cache and thermal state), where an iid
  1.96·std/√n would be too narrow. lag1_autocorr is reported so you can see how much it
  matters.
- p50 / p90 / p99: distribution-free order-statistic intervals (binomial ranks).
- ms/window and windows/s: the mean's interval divided by B, and inverted.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parents[1]          # latency_evals/
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from evaluate import load_model, pick_device          # noqa: E402
from latency import real_windows, synthetic_windows   # noqa: E402
from models.cfm import euler_sample                   # noqa: E402
from models.registry import build_model               # noqa: E402

# name → (run folder, architecture config used only with --random_weights)
MODELS = {
    "dit_cfm_20M":   ("finished_ckpt/1_teacher/dit_cfm_20M",     "configs/teacher_dit_cfm_20M.json"),
    "dit_cfm_7M":    ("finished_ckpt/1_teacher/dit_cfm_7M",      "configs/teacher_dit_cfm_7M.json"),
    "swi_dit_4_256": ("finished_ckpt/alpha/distill_4_256_a0.5",  "configs/students/swi_dit_4L_256.json"),
    "gru3_1L_256":   ("finished_ckpt/3_gru/gru3_1L_256_a0.5",    "configs/students/gru3_1L_256.json"),
}
BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64)
RESULTS = HERE / "results"
SYNTHETIC_POOL_BATCHES = 16


# ── hardware ──────────────────────────────────────────────────────────────────
def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def hardware(device, threads):
    hw = {"host": platform.node(), "cpu": cpu_name(), "torch": torch.__version__,
          "slurm_job": os.environ.get("SLURM_JOB_ID")}
    if device.type == "cuda":
        hw["gpu"] = torch.cuda.get_device_name(device)
        hw["cuda"] = torch.version.cuda
    else:
        hw["threads"] = threads
    return hw


def hw_key(hw):
    """What must match for timings to be pooled: the processor that does the work."""
    return hw.get("gpu") or f"{hw['cpu']} ×{hw['threads']} threads"


# ── statistics ────────────────────────────────────────────────────────────────
def t975(df):
    try:
        from scipy.stats import t
        return float(t.ppf(0.975, df))
    except ImportError:
        return 1.96 + 2.4 / df          # within 0.002 of the t quantile for df >= 20


def batch_means_ci(x, n_blocks=50):
    n_blocks = max(2, min(n_blocks, len(x) // 2))      # short smoke runs: fewer, but at least 2, blocks
    n = len(x) // n_blocks * n_blocks
    blocks = x[:n].reshape(n_blocks, -1).mean(1)
    half = t975(n_blocks - 1) * blocks.std(ddof=1) / math.sqrt(n_blocks)
    return float(x.mean() - half), float(x.mean() + half)


def quantile_ci(x, q):
    """Distribution-free 95% CI for the q-quantile from order statistics (normal approx. to the binomial)."""
    s, n = np.sort(x), len(x)
    h = 1.96 * math.sqrt(n * q * (1 - q))
    lo, hi = max(0, math.floor(n * q - h) - 1), min(n - 1, math.ceil(n * q + h))
    return float(s[lo]), float(s[hi])


def summarize(times, batch_size, n_blocks=50):
    mean = float(times.mean())
    lo, hi = batch_means_ci(times, n_blocks)
    d = times - mean
    out = {"calls": int(len(times)), "mean_ms": mean, "mean_ci95": [lo, hi],
           "iid_ci95_halfwidth": float(1.96 * times.std(ddof=1) / math.sqrt(len(times))),
           "std_ms": float(times.std(ddof=1)), "min_ms": float(times.min()), "max_ms": float(times.max()),
           "lag1_autocorr": float((d[1:] * d[:-1]).mean() / d.var()) if d.var() > 0 else 0.0,
           "ms_per_window": mean / batch_size, "ms_per_window_ci95": [lo / batch_size, hi / batch_size],
           "windows_per_s": 1000 * batch_size / mean, "windows_per_s_ci95": [1000 * batch_size / hi,
                                                                             1000 * batch_size / lo]}
    for q in (0.5, 0.9, 0.99):
        k = f"p{round(q * 100)}"
        out[f"{k}_ms"] = float(np.percentile(times, q * 100))
        out[f"{k}_ci95"] = list(quantile_ci(times, q))
    return out


# ── timing ────────────────────────────────────────────────────────────────────
def save_npy(path, arr):
    with open(path, "wb") as f:      # a file handle, so np.save doesn't append another .npy to the tmp name
        np.save(f, arr)


def atomic_write(path, write):
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    tmp.replace(path)


def time_pair(model, obs, t_rel, device, B, args, partial_path, meta_path, meta):
    """Per-call times (ms) for batch size B, resuming from partial_path when its meta matches."""
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    ctx = (lambda: torch.autocast(device_type=device.type,
                                  dtype=torch.float16 if device.type == "cuda" else torch.bfloat16)) \
        if args.amp else torch.no_grad
    pool = obs.shape[0]
    offsets = torch.arange(B, device=device)

    def batch(i):
        idx = (i * B + offsets) % pool
        return obs.index_select(0, idx), t_rel.index_select(0, idx)

    def run(o, tr):
        with ctx():
            euler_sample(model, o, tr, n_samples=args.n_samples, n_steps=args.n_steps,
                         device=str(device), chunk=args.n_samples * B)
        sync()

    done = np.empty(0)
    if partial_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == meta:
            done = np.load(partial_path)
            print(f"  resuming at call {len(done):,}/{args.n_calls:,}")
        else:
            print("  partial timings were made with other settings/hardware; starting this batch size over")
    atomic_write(meta_path, lambda p: p.write_text(json.dumps(meta, indent=2)))

    start_i = len(done)
    for i in range(args.n_warmup):
        run(*batch(start_i + i))
    times = np.concatenate([done, np.empty(args.n_calls - start_i)])
    t_last = time.time()
    for i in range(start_i, args.n_calls):
        o, tr = batch(i)
        sync()
        t0 = time.perf_counter()
        run(o, tr)
        times[i] = (time.perf_counter() - t0) * 1000
        if (i + 1) % args.save_every == 0 or i + 1 == args.n_calls:
            atomic_write(partial_path, lambda p: save_npy(p, times[:i + 1]))
        if time.time() - t_last > 60 or i + 1 == args.n_calls:
            t_last = time.time()
            print(f"  {i + 1:,}/{args.n_calls:,} calls | running mean {times[:i + 1].mean():.2f} ms", flush=True)
    return times


def cmd_run(args):
    device = pick_device(args.device)
    if device.type == "cpu":
        if not args.threads:
            args.threads = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        torch.set_num_threads(args.threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    else:
        args.threads = None
        torch.backends.cudnn.benchmark = False
    hw = hardware(device, args.threads)
    out_dir = RESULTS / ("gpu" if device.type == "cuda" else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in ("n_calls", "n_warmup", "n_samples", "n_steps", "amp",
                                              "synthetic", "random_weights", "ckpt", "n_blocks")}
    print(f"Device: {hw_key(hw)} | host {hw['host']} | torch {hw['torch']} | settings {settings}", flush=True)

    pools = {}
    for name in args.models:
        folder, cfg_path = MODELS[name]
        todo = []
        for B in args.batch_sizes:
            res = out_dir / f"{name}_b{B}.json"
            if res.exists():
                prev = json.loads(res.read_text())
                if prev["settings"] == settings and hw_key(prev["hardware"]) == hw_key(hw):
                    print(f"{name} b{B}: done ({res.name}), skipping")
                    continue
                print(f"{name} b{B}: {res.name} has other settings/hardware; redoing")
            todo.append(B)
        if not todo:
            continue

        print(f"\n=== {name} ({folder}) ===", flush=True)
        if args.random_weights:
            model = build_model(json.loads((ROOT / cfg_path).read_text())).to(device).eval()
            seed, ckpt_steps = 42, None
        else:
            model, seed, ckpt_steps = load_model(ROOT / folder, args.ckpt, device)
        if ckpt_steps and ckpt_steps != args.n_steps:
            sys.exit(f"{name} is a progressive student ({ckpt_steps} steps); this sweep is for base models")
        params = sum(p.numel() for p in model.parameters())
        pool_key = "synthetic" if args.synthetic else seed
        if pool_key not in pools:
            nmax = max(args.batch_sizes)
            pools[pool_key] = synthetic_windows(SYNTHETIC_POOL_BATCHES * nmax, device) if args.synthetic \
                else real_windows(args.nc_path, seed, args.n_calls * nmax, device)
        obs, t_rel = pools[pool_key]

        for B in todo:
            print(f"--- {name} | batch {B} | {args.n_calls:,} calls ---", flush=True)
            meta = {"settings": settings, "hw": hw_key(hw), "model": name, "batch_size": B}
            partial = out_dir / f"{name}_b{B}.partial.npy"
            meta_path = out_dir / f"{name}_b{B}.partial.json"
            torch.manual_seed(0)
            t_start = time.time()
            times = time_pair(model, obs, t_rel, device, B, args, partial, meta_path, meta)
            summ = summarize(times, B, args.n_blocks)
            res = {"model": name, "folder": folder, "device": device.type, "batch_size": B, "params": params,
                   "settings": settings, "hardware": hw, "wall_s_last_link": round(time.time() - t_start, 1),
                   **summ}
            atomic_write(out_dir / f"{name}_b{B}.npy", lambda p: save_npy(p, times.astype(np.float32)))
            atomic_write(out_dir / f"{name}_b{B}.json", lambda p: p.write_text(json.dumps(res, indent=2)))
            partial.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            print(f"  mean {summ['mean_ms']:.3f} ms [{summ['mean_ci95'][0]:.3f}, {summ['mean_ci95'][1]:.3f}] | "
                  f"p50 {summ['p50_ms']:.3f} | p99 {summ['p99_ms']:.3f} | {summ['ms_per_window']:.4f} ms/window | "
                  f"{summ['windows_per_s']:,.0f} windows/s | lag-1 r {summ['lag1_autocorr']:.2f}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


# ── collect ───────────────────────────────────────────────────────────────────
def cmd_collect(args):
    rows = [json.loads(p.read_text()) for d in ("cpu", "gpu") for p in sorted((RESULTS / d).glob("*_b*.json"))
            if not p.name.endswith(".partial.json")]
    if not rows:
        sys.exit(f"No results in {RESULTS}/cpu or /gpu yet")
    for r in rows:                     # result files say "cuda"; the summary groups by cpu / gpu
        r["device"] = "gpu" if r["device"].startswith("cuda") else r["device"]
    order = {m: i for i, m in enumerate(MODELS)}
    rows.sort(key=lambda r: (r["device"], order.get(r["model"], 99), r["batch_size"]))
    lines = ["# Latency sweep", ""]
    for dev in ("cpu", "gpu"):
        rs = [r for r in rows if r["device"] == dev]
        if not rs:
            continue
        hws = sorted({hw_key(r["hardware"]) for r in rs})
        lines += [f"## {dev.upper()}: {', '.join(hws)}", ""]
        if len(hws) > 1:
            lines += ["**Warning: these results come from more than one kind of hardware, so they don't compare directly.**", ""]
        s = rs[0]["settings"]
        lines += [f"{s['n_calls']:,} calls per cell, {s['n_warmup']} warmup, {s['n_samples']} future/window, "
                  f"{s['n_steps']} Euler steps, {'amp' if s['amp'] else 'fp32'}, "
                  f"{'synthetic' if s['synthetic'] else 'test'} windows. "
                  "Mean ms per call [95% CI, batch means]; p50 and p99 in brackets.", ""]
        bs = sorted({r["batch_size"] for r in rs})
        models = list(dict.fromkeys(r["model"] for r in rs))
        cell = {(r["model"], r["batch_size"]): r for r in rs}
        for title, fmt in (
                ("ms per call", lambda r: f"{r['mean_ms']:.2f} [{r['mean_ci95'][0]:.2f}, {r['mean_ci95'][1]:.2f}]"
                                          f"<br>p50 {r['p50_ms']:.2f}, p99 {r['p99_ms']:.2f}"),
                ("ms per window", lambda r: f"{r['ms_per_window']:.3f} [{r['ms_per_window_ci95'][0]:.3f}, "
                                            f"{r['ms_per_window_ci95'][1]:.3f}]"),
                ("windows per s", lambda r: f"{r['windows_per_s']:,.0f} [{r['windows_per_s_ci95'][0]:,.0f}, "
                                            f"{r['windows_per_s_ci95'][1]:,.0f}]")):
            lines += [f"### {title}", "", "| model | params | " + " | ".join(f"B={b}" for b in bs) + " |",
                      "|---|---:|" + "---:|" * len(bs)]
            for m in models:
                p = next(r["params"] for r in rs if r["model"] == m)
                lines.append(f"| {m} | {p / 1e6:.2f}M | " + " | ".join(
                    fmt(cell[(m, b)]) if (m, b) in cell else "–" for b in bs) + " |")
            lines.append("")
        worst = max(rs, key=lambda r: r["lag1_autocorr"])
        lines += [f"Largest lag-1 autocorrelation of call times: {worst['lag1_autocorr']:.2f} "
                  f"({worst['model']}, B={worst['batch_size']}).", ""]
    (RESULTS / "summary.md").write_text("\n".join(lines))
    (RESULTS / "summary.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"matplotlib not installed: wrote {RESULTS}/summary.md and summary.json, skipped latency.png")
        return
    devs = [d for d in ("cpu", "gpu") if any(r["device"] == d for r in rows)]
    fig, axes = plt.subplots(2, len(devs), figsize=(6 * len(devs), 8), squeeze=False)
    for j, dev in enumerate(devs):
        for m in MODELS:
            rs = [r for r in rows if r["device"] == dev and r["model"] == m]
            if not rs:
                continue
            b = np.array([r["batch_size"] for r in rs])
            for i, (k, ck) in enumerate((("mean_ms", "mean_ci95"), ("ms_per_window", "ms_per_window_ci95"))):
                y = np.array([r[k] for r in rs])
                ci = np.array([r[ck] for r in rs])
                axes[i, j].errorbar(b, y, yerr=[y - ci[:, 0], ci[:, 1] - y], marker="o", capsize=3, label=m)
        for i, lab in enumerate(("ms per call (mean, 95% CI)", "ms per window")):
            ax = axes[i, j]
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xlabel("batch size"); ax.set_ylabel(lab); ax.grid(True, which="both", alpha=0.3)
            ax.set_title(f"{dev.upper()}: {hw_key(next(r for r in rows if r['device'] == dev)['hardware'])}",
                         fontsize=9)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "latency.png", dpi=150)
    print(f"\n→ {RESULTS / 'summary.md'}, summary.json, latency.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="time models (resumable)")
    r.add_argument("--device", default="auto", help="cpu, cuda, or auto")
    r.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    r.add_argument("--batch_sizes", nargs="+", type=int, default=list(BATCH_SIZES))
    r.add_argument("--n_calls", type=int, default=10000, help="timed calls (batches) per (model, batch size)")
    r.add_argument("--n_warmup", type=int, default=50)
    r.add_argument("--n_samples", type=int, default=1, help="futures per window")
    r.add_argument("--n_steps", type=int, default=20, help="Euler steps")
    r.add_argument("--amp", action="store_true", help="fp16 (CUDA) / bf16 (CPU) autocast; default fp32")
    r.add_argument("--threads", type=int, default=None, help="CPU intra-op threads (default: all the job's cores)")
    r.add_argument("--n_blocks", type=int, default=50, help="blocks for the batch-means CI")
    r.add_argument("--save_every", type=int, default=250, help="calls between partial saves")
    r.add_argument("--synthetic", action="store_true", help="random windows instead of test windows")
    r.add_argument("--random_weights", action="store_true", help="build from config, no checkpoint (smoke tests)")
    r.add_argument("--ckpt", default="best.pt")
    r.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    r.add_argument("--num_workers", type=int, default=0, help="unused")
    sub.add_parser("collect", help="summary.md / summary.json / latency.png from finished results")
    args = p.parse_args()
    cmd_run(args) if args.cmd == "run" else cmd_collect(args)


if __name__ == "__main__":
    main()
