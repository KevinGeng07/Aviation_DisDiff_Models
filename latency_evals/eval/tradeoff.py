"""
Accuracy vs latency across Euler step counts {1, 2, 4, 8, 16, 20} for the SWI_DiT 4_256 and
GRU3 students, at batch size 32.

Points (per model):
    1, 2, 4, 8, 16 steps   progressive-distillation rounds (20 epochs per round, the _e20 runs):
                           finished_ckpt/5_stepwise_distillation/progressive_<model>_e20/model/steps_NN
    20 steps               the alpha 0.5 base that progressive distillation started from:
                           finished_ckpt/alpha/distill_4_256_a0.5, finished_ckpt/3_gru/gru3_1L_256_a0.5

Subcommands (from the repo root):
    python latency_evals/eval/tradeoff.py time                     # latency now: GPU, batch 32 × K 20, 10,000 calls/point
    python latency_evals/eval/tradeoff.py plot                     # compile accuracy + latency → table + plot
    python latency_evals/eval/tradeoff.py plot --x minFDE          # same plot with minFDE on the x axis
    python latency_evals/eval/tradeoff.py time --device cpu --random_weights --synthetic --n_calls 100   # smoke test

`time`:
- Uses the timing method and confidence intervals of latency_sweep.py: test windows already
  on the device, synchronized calls, 50 warmup calls, a batch-means 95% CI on the mean, and
  order-statistic CIs on p50/p99.
- One call = euler_sample for 32 windows × K futures (--n_samples, default 20 = the K the accuracy
  is scored at), at the point's step count, the whole batch in one model call.
- --batch_size (default 32) and --compile_mode: eager (default; the model as trained), default or
  reduce-overhead (attention / GRU rewritten as nn.Linear like quant_tradeoff.py, checked equal to the
  original, torch.compile'd; reduce-overhead = CUDA graphs). Deployment setting: --batch_size 1 --n_samples 20
  --compile_mode reduce-overhead, the same as quant_tradeoff.py's headline deployment point.
- Writes latency_evals/results/tradeoff/latency/<model>_s<NN>_b<B>[_k<K>][_c|_ro][_fp16].{json,npy}; plot files
  get the same suffix except for batch 32, K 20, eager (steps.md, steps.json, steps_tradeoff.png).
- --precision fp32 (default) or fp16 (weights in fp16 + autocast, the Euler update in fp32: the same fp16
  model quant_tradeoff.py times); fp16 files get a further _fp16 suffix. Accuracy is always the fp32 eval.
- Resumable: partial timings are saved every 250 calls, and finished points are skipped.

`plot` compiles accuracy from existing results (test split, K = 20 futures, metres):
    progressive 1–16 steps  results/eval/stage_5_stepwise/stage5_std_e20.json (written by
                            latency_evals/savio/tradeoff.sh with eval/evaluate.py; has std).
                            If a point is missing there, it falls back to the means in
                            stage5_<model>_e20.json, with no std and a flag in the table.
    4_256, 20 steps         results/eval/stage_2_architecture/full_alpha.json  (distill_4_256_a0.5)
    GRU3, 20 steps          results/eval/seeds/gru3_s42.json                    (gru3_1L_256_a0.5)
Writes latency_evals/results/tradeoff/steps.json, steps.md and steps_tradeoff[_<x>].png:
- x axis: avgFDE (default) with its 95% CI (1.96·std/√n);
- y axis: ms per call (log scale) with its 95% CI;
- colour: step count (an ordinal blue ramp, light = few steps); marker: model.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import latency_sweep as ls                                     # noqa: E402  (also puts ROOT, eval/ on sys.path)
import quant_models as qm                                      # noqa: E402
from evaluate import load_model, pick_device                    # noqa: E402
from latency import real_windows, synthetic_windows             # noqa: E402
from models.registry import build_model                         # noqa: E402

ROOT = ls.ROOT
OUT = ls.RESULTS / "tradeoff"
STEPS = (1, 2, 4, 8, 16, 20)
BATCH = 32
EVAL = ROOT / "results" / "eval"
STD_FILE = EVAL / "stage_5_stepwise" / "stage5_std_e20.json"

MODELS = {
    "swi_dit_4_256": {
        "label": "SWI_DiT 4_256",
        "progressive": "finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model",
        "base": "finished_ckpt/alpha/distill_4_256_a0.5",
        "config": "configs/students/swi_dit_4L_256.json",
        "prog_name": "progressive_4_256_a0.5_e20",
        "stage5_file": "stage5_4_256_a0.5_e20.json",
        "base_source": ("stage_2_architecture/full_alpha.json", "distill_4_256_a0.5"),
    },
    "gru3_1L_256": {
        "label": "GRU3 1L_256",
        "progressive": "finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model",
        "base": "finished_ckpt/3_gru/gru3_1L_256_a0.5",
        "config": "configs/students/gru3_1L_256.json",
        "prog_name": "progressive_gru3_1L_256_a0.5_e20",
        "stage5_file": "stage5_gru3_1L_256_a0.5_e20.json",
        "base_source": ("seeds/gru3_s42.json", "gru3_1L_256_a0.5"),
    },
}
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE")
# ordinal one-hue ramp (light → dark = 1 → 20 steps), OKLab-even steps; passes the dataviz
# validator's ordinal checks (monotone L, adjacent ΔL ≥ 0.06, light end ≥ 2:1 on white)
STEP_COLORS = dict(zip(STEPS, ("#84b9f3", "#579fee", "#2b83e6", "#1f6ac6", "#1452a4", "#0e3d7e")))
MARKERS = {"swi_dit_4_256": "o", "gru3_1L_256": "^"}
INK, INK_MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"


# --compile_mode → file-name suffix. eager = the model as trained (nn.MultiheadAttention / cuDNN GRU);
# default / reduce-overhead = the same rewrite quant_tradeoff.py times (attention / GRU as nn.Linear,
# checked equal to the original), torch.compile'd; reduce-overhead adds CUDA graphs.
MODE_TAGS = {"eager": "", "default": "_c", "reduce-overhead": "_ro"}


def tag(args):
    """b<batch>, plus _k<K> unless K = 1 (the earliest files keep their names), plus the compile-mode tag."""
    return (f"b{args.batch_size}" + ("" if args.n_samples == 1 else f"_k{args.n_samples}") + MODE_TAGS[args.compile_mode]
            + ("" if args.precision == "fp32" else f"_{args.precision}"))


def out_suffix(args):
    """steps.md / .json / _tradeoff.png keep their names for batch 32, K 20, eager; other settings get their own."""
    return "" if tag(args) == "b32_k20" else f"_{tag(args)}"


def strict_fp32():
    """True fp32 (no TF32 in cuDNN's GRU or matmuls on the A40), as in quant_tradeoff.py."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def folder_for(m, steps):
    return MODELS[m]["base"] if steps == 20 else f"{MODELS[m]['progressive']}/steps_{steps:02d}"


# ── time ────────────────────────────────────────────────────────────────────
def cmd_time(args):
    device = pick_device(args.device)
    if device.type == "cpu":
        import os
        args.threads = args.threads or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                                         else os.cpu_count())
        torch.set_num_threads(args.threads)
    else:
        args.threads = None
        torch.backends.cudnn.benchmark = False
    hw = ls.hardware(device, args.threads)
    out_dir = OUT / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in ("n_calls", "n_warmup", "batch_size", "synthetic",
                                              "random_weights", "ckpt", "n_blocks")}
    settings.update(n_samples=args.n_samples, amp=False)
    if args.precision != "fp32":                    # key left out for fp32, so earlier files still match
        settings["precision"] = args.precision
    if args.compile_mode != "eager":                # key left out for eager, so earlier files still match
        settings.update(compile_mode=args.compile_mode, strict_fp32=True)
        strict_fp32()
        torch._dynamo.config.cache_size_limit = 64
    print(f"Device: {ls.hw_key(hw)} | settings {settings}", flush=True)

    pools = {}
    for m in args.models:
        for steps in args.steps:
            name = f"{m}_s{steps:02d}_{tag(args)}"
            res_path = out_dir / f"{name}.json"
            if res_path.exists():
                prev = json.loads(res_path.read_text())
                if prev["settings"] == settings and ls.hw_key(prev["hardware"]) == ls.hw_key(hw):
                    print(f"{name}: done, skipping")
                    continue
                print(f"{name}: other settings/hardware; redoing")
            folder = folder_for(m, steps)
            print(f"\n=== {m} | {steps} steps | {folder} ===", flush=True)
            if args.random_weights:
                model = build_model(json.loads((ROOT / MODELS[m]["config"]).read_text())).to(device).eval()
                seed = 42
            else:
                model, seed, ckpt_steps = load_model(ROOT / folder, args.ckpt, device)
                if (ckpt_steps or 20) != steps:
                    sys.exit(f"{folder} holds a {ckpt_steps}-step model, expected {steps}")
            key = "synthetic" if args.synthetic else seed
            if key not in pools:
                pools[key] = synthetic_windows(16 * args.batch_size, device) if args.synthetic \
                    else real_windows(args.nc_path, seed, args.n_calls * args.batch_size, device)
            obs, t_rel = pools[key]
            targs = SimpleNamespace(n_samples=args.n_samples, n_steps=steps, amp=False, n_warmup=args.n_warmup,
                                    n_calls=args.n_calls, save_every=args.save_every)
            info, runner = {"compile_mode": args.compile_mode, "precision": args.precision}, model
            if args.compile_mode != "eager":
                from torch._dynamo.utils import counters
                runner = qm.rewrite(model)[0]
                eq = qm.max_abs_diff(model, runner, obs[:256], t_rel[:256], steps)
                if eq["sample_max_abs"] > 1e-3:
                    sys.exit(f"{name}: rewrite differs from the original by {eq['sample_max_abs']:.2e}")
            if args.precision != "fp32":
                runner, pinfo = qm.make_precision(runner, args.precision, None)
                info["backend"] = pinfo["backend"]
            if args.compile_mode != "eager":
                skips0, breaks0 = counters["inductor"].get("cudagraph_skips", 0), sum(counters["graph_break"].values())
                runner = torch.compile(runner, **({} if args.compile_mode == "default" else {"mode": args.compile_mode}))
                info["rewrite_max_abs"] = eq["sample_max_abs"]
            meta = {"settings": settings, "hw": ls.hw_key(hw), "point": name}
            torch.manual_seed(0)
            t0 = time.time()
            times = ls.time_pair(runner, obs, t_rel, device, args.batch_size, targs,
                                 out_dir / f"{name}.partial.npy", out_dir / f"{name}.partial.json", meta)
            summ = ls.summarize(times, args.batch_size, args.n_blocks)
            if args.compile_mode != "eager":
                info["graph_breaks"] = sum(counters["graph_break"].values()) - breaks0
                # > 0 under reduce-overhead: part of the model ran without CUDA graphs (not a fair point)
                info["cudagraph_skips"] = counters["inductor"].get("cudagraph_skips", 0) - skips0
            res = {"model": m, "info": info, "steps": steps, "folder": folder, "batch_size": args.batch_size, "n_samples": args.n_samples,
                   "params": sum(p.numel() for p in model.parameters()), "settings": settings,
                   "hardware": hw, "wall_s_last_link": round(time.time() - t0, 1), **summ}
            ls.atomic_write(out_dir / f"{name}.npy", lambda p: ls.save_npy(p, times.astype(np.float32)))
            ls.atomic_write(res_path, lambda p: p.write_text(json.dumps(res, indent=2)))
            (out_dir / f"{name}.partial.npy").unlink(missing_ok=True)
            (out_dir / f"{name}.partial.json").unlink(missing_ok=True)
            print(f"  {args.compile_mode} (graph breaks {info.get('graph_breaks', '-')}, cudagraph skips "
                  f"{info.get('cudagraph_skips', '-')}) | mean {summ['mean_ms']:.3f} ms [{summ['mean_ci95'][0]:.3f}, {summ['mean_ci95'][1]:.3f}] | "
                  f"p50 {summ['p50_ms']:.3f} | p99 {summ['p99_ms']:.3f} | lag-1 r {summ['lag1_autocorr']:.2f}",
                  flush=True)
            del model, runner
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ── accuracy ────────────────────────────────────────────────────────────────
def accuracy(m, steps):
    """(metrics dict with mean/std/n/ci95 per metric, source string)."""
    spec = MODELS[m]
    if steps == 20:
        rel, key = spec["base_source"]
        d = json.loads((EVAL / rel).read_text())
        if "results_m" in d:                                    # evaluate.py's format
            acc, n = d["results_m"][key], d["n_windows"]
        else:
            acc, n = d["results"][key]["accuracy"], d["n_windows"]
        return pack(acc, n), f"results/eval/{rel} [{key}]"
    name = f"{spec['prog_name']}_{steps}step"
    if STD_FILE.exists():
        d = json.loads(STD_FILE.read_text())
        if name in d.get("results_m", {}):
            return pack(d["results_m"][name], d["n_windows"]), f"results/eval/stage_5_stepwise/{STD_FILE.name}"
    d = json.loads((EVAL / "stage_5_stepwise" / spec["stage5_file"]).read_text())
    return pack(d["results"][name], d["n_windows"]), \
        f"results/eval/stage_5_stepwise/{spec['stage5_file']} (means only, no std)"


def pack(acc, n):
    out = {}
    for k in METRICS:
        std = acc.get(f"{k}_std")
        half = 1.96 * std / math.sqrt(n) if std is not None and n else None
        out[k] = {"mean": float(acc[k]), "std": None if std is None else float(std), "n": n,
                  "ci95": None if half is None else [acc[k] - half, acc[k] + half]}
    return out


# ── plot ────────────────────────────────────────────────────────────────────
def cmd_plot(args):
    lat_dir = OUT / "latency"
    rows = []
    for m in MODELS:
        for steps in STEPS:
            lp = lat_dir / f"{m}_s{steps:02d}_{tag(args)}.json"
            lat = json.loads(lp.read_text()) if lp.exists() else None
            acc, src = accuracy(m, steps)
            rows.append({"model": m, "label": MODELS[m]["label"], "steps": steps, "folder": folder_for(m, steps),
                         "accuracy": acc, "accuracy_source": src,
                         "latency": None if lat is None else
                         {k: lat[k] for k in ("mean_ms", "mean_ci95", "std_ms", "p50_ms", "p50_ci95", "p99_ms",
                                              "p99_ci95", "ms_per_window", "windows_per_s", "lag1_autocorr",
                                              "calls")},
                         "hardware": None if lat is None else ls.hw_key(lat["hardware"])})
    missing = [f"{r['model']} {r['steps']} steps" for r in rows if r["latency"] is None]
    if missing:
        print("No latency yet for: " + ", ".join(missing) + " (run `tradeoff.py time`); plotting the rest")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"steps{out_suffix(args)}.json").write_text(json.dumps(rows, indent=2))

    # table
    hws = sorted({r["hardware"] for r in rows if r["hardware"]})
    fmt = lambda a: f"{a['mean']:.1f} ± {a['std']:.1f}" if a["std"] is not None else f"{a['mean']:.1f} (no std)"
    lines = [f"# Accuracy vs latency across step counts (batch {args.batch_size}, K = {args.n_samples}, {args.compile_mode}, {args.precision})", "",
             f"Latency hardware: {', '.join(hws) or 'not timed yet'}. Accuracy: test split, K = 20, metres, "
             f"mean ± std over windows. Latency: ms per call of {args.batch_size} windows × {args.n_samples} futures in {args.precision}, mean [95% CI] (accuracy: fp32).", "",
             "| model | steps | minADE | minFDE | avgADE | avgFDE | ms/call [95% CI] | p50 | p99 | ms/window |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        a, l = r["accuracy"], r["latency"]
        lat = "–" if l is None else (f"{l['mean_ms']:.2f} [{l['mean_ci95'][0]:.2f}, {l['mean_ci95'][1]:.2f}] | "
                                     f"{l['p50_ms']:.2f} | {l['p99_ms']:.2f} | {l['ms_per_window']:.3f}")
        lines.append(f"| {r['label']} | {r['steps']} | " + " | ".join(fmt(a[k]) for k in METRICS) +
                     f" | {lat if l else '– | – | – | –'} |")
    lines += ["", "Sources:"] + [f"- {r['label']} {r['steps']} steps: {r['accuracy_source']}" for r in rows]
    if len(hws) > 1:
        lines += ["", "**Warning: latency points come from more than one kind of hardware.**"]
    (OUT / f"steps{out_suffix(args)}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len(rows) + 2]))

    # plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    fig, ax = plt.subplots(figsize=(8, 5.5))
    pts = [r for r in rows if r["latency"]]
    for m in MODELS:
        rs = sorted([r for r in pts if r["model"] == m], key=lambda r: r["steps"])
        if not rs:
            continue
        x = [r["accuracy"][args.x]["mean"] for r in rs]
        y = [r["latency"]["mean_ms"] for r in rs]
        ax.plot(x, y, color=INK_MUTED, lw=1.2, ls="-" if m == "swi_dit_4_256" else "--", zorder=1)
        for r, xi, yi in zip(rs, x, y):
            a, l = r["accuracy"][args.x], r["latency"]
            xerr = None if a["ci95"] is None else [[xi - a["ci95"][0]], [a["ci95"][1] - xi]]
            yerr = [[yi - l["mean_ci95"][0]], [l["mean_ci95"][1] - yi]]
            ax.errorbar(xi, yi, xerr=xerr, yerr=yerr, fmt="none", ecolor=INK_MUTED, elinewidth=1, capsize=3,
                        zorder=2)
            ax.scatter(xi, yi, s=90, marker=MARKERS[m], color=STEP_COLORS[r["steps"]], edgecolors="white",
                       linewidths=1.5, zorder=3)
            ax.annotate(str(r["steps"]), (xi, yi), textcoords="offset points", xytext=(7, 5), fontsize=8,
                        color=INK_MUTED)
    ax.set_yscale("log")
    ax.set_xlabel(f"{args.x} (m, test split, K = 20; bars: 95% CI)")
    ax.set_ylabel(f"latency per call, {args.batch_size} windows × {args.n_samples} futures, {args.precision} (ms, log; bars: 95% CI)")
    ax.set_title(f"Accuracy vs latency across Euler step counts — {', '.join(hws) or 'latency not timed'}",
                 fontsize=10, loc="left")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    model_handles = [Line2D([], [], color=INK_MUTED, ls="-" if m == "swi_dit_4_256" else "--", marker=MARKERS[m],
                            markerfacecolor="#9a9a9a", markeredgecolor="white", markersize=9, label=MODELS[m]["label"])
                     for m in MODELS]
    step_handles = [Line2D([], [], ls="", marker="s", markersize=9, color=c, label=f"{s} step" + ("" if s == 1 else "s"))
                    for s, c in STEP_COLORS.items()]
    leg1 = ax.legend(handles=model_handles, title="model", loc="upper right", frameon=False, fontsize=9)
    ax.add_artist(leg1)
    ax.legend(handles=step_handles, title="Euler steps", loc="upper right", bbox_to_anchor=(1.0, 0.78),
              frameon=False, fontsize=9)
    ax.text(0.01, 0.01, "lower-left = better", transform=ax.transAxes, fontsize=8, color=INK_MUTED)
    nostd = [r for r in pts if r["accuracy"][args.x]["std"] is None]
    if nostd:
        ax.text(0.01, 0.05, f"{len(nostd)} point(s) without std: no x error bar", transform=ax.transAxes,
                fontsize=8, color=INK_MUTED)
    fig.tight_layout()
    sfx = out_suffix(args)
    png = OUT / (f"steps_tradeoff{sfx}.png" if args.x == "avgFDE" else f"steps_tradeoff_{args.x}{sfx}.png")
    fig.savefig(png, dpi=200)
    print(f"\n→ {OUT / f'steps{sfx}.md'}, steps{sfx}.json, {png.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("time")
    t.add_argument("--device", default="cuda")
    t.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    t.add_argument("--steps", nargs="+", type=int, default=list(STEPS))
    t.add_argument("--batch_size", type=int, default=BATCH)
    t.add_argument("--compile_mode", choices=list(MODE_TAGS), default="eager",
                   help="eager (as trained) | default | reduce-overhead (CUDA graphs; deployment setting with batch 1)")
    t.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    t.add_argument("--n_samples", type=int, default=20, help="futures per window (K) in each timed call")
    t.add_argument("--n_calls", type=int, default=10000)
    t.add_argument("--n_warmup", type=int, default=50)
    t.add_argument("--n_blocks", type=int, default=50)
    t.add_argument("--save_every", type=int, default=250)
    t.add_argument("--threads", type=int, default=None)
    t.add_argument("--synthetic", action="store_true")
    t.add_argument("--random_weights", action="store_true")
    t.add_argument("--ckpt", default="best.pt")
    t.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    pl = sub.add_parser("plot")
    pl.add_argument("--x", default="avgFDE", choices=METRICS)
    pl.add_argument("--precision", choices=("fp32", "fp16"), default="fp32")
    pl.add_argument("--n_samples", type=int, default=20, help="K of the latency files to plot")
    pl.add_argument("--batch_size", type=int, default=BATCH, help="batch of the latency files to plot")
    pl.add_argument("--compile_mode", choices=list(MODE_TAGS), default="eager")
    args = p.parse_args()
    cmd_time(args) if args.cmd == "time" else cmd_plot(args)


if __name__ == "__main__":
    main()
