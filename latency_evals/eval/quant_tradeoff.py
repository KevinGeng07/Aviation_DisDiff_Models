"""
Accuracy vs latency at 6 precisions (fp32, fp16, bf16, fp8, int8, int4) for the 4-step
SWI_DiT 4_256 and GRU3 students: PTQ only, no QAT.

Models: finished_ckpt/5_stepwise_distillation/progressive_<4_256_a0.5|gru3_1L_256_a0.5>_e20/model/steps_04

    accuracy  from the stage 6 PTQ eval of the ORIGINAL model (eval/precision_eval.py, test split,
              K = 20): results/eval/stage_6_precision/runs/progressive_*_e20_4step.json
              fp16 / bf16 run for real; fp8 / int8 / int4 are weight-only post-training quantization,
              simulated (weights rounded to the grid, compute in fp32)
    latency   from REAL low-precision kernels (latency_evals/eval/quant_models.py): the model is
              rewritten so attention and GRU weights are nn.Linear (checked equal to the original),
              then PTQ-quantized with torchao (int8 / int4 weight-only) or cast (fp16 / bf16),
              torch.compile'd, and timed like latency_sweep.py: batch 32 × 1 future, 4 Euler steps,
              10,000 calls, batch-means 95% CI
    crosscheck  real quantized model vs simulated PTQ model on the same 2,048 test windows with the
              same sampling noise (paired): if they disagree, that precision's accuracy in the plot
              doesn't describe the timed model, and the table says so

Subcommands (repo root):
    python latency_evals/eval/quant_tradeoff.py check        # rewrite == original?  → quant/equivalence.json
    python latency_evals/eval/quant_tradeoff.py time         # latency (GPU)         → quant/latency/*.json
    python latency_evals/eval/quant_tradeoff.py crosscheck   # real vs simulated     → quant/crosscheck.json
    python latency_evals/eval/quant_tradeoff.py plot         # → quant/precision.md, precision.json, precision_tradeoff.png
Outputs are in latency_evals/results/quant/. time and crosscheck skip finished items (resume).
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
import latency_sweep as ls                                     # noqa: E402  (puts ROOT, eval/ on sys.path)
import quant_models as qm                                      # noqa: E402
from evaluate import load_model, pick_device                   # noqa: E402
from latency import real_windows, synthetic_windows            # noqa: E402
from models.registry import build_model                        # noqa: E402

ROOT = ls.ROOT
OUT = ls.RESULTS / "quant"
PRECS = ("fp32", "fp16", "bf16", "fp8", "int8", "int4")
SIMULATED = {"fp8", "int8", "int4"}
MODELS = {
    "swi_dit_4_256": {"label": "SWI_DiT 4_256 (4 steps)",
                      "folder": "finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_04",
                      "config": "configs/students/swi_dit_4L_256.json",
                      "acc": "results/eval/stage_6_precision/runs/progressive_4_256_a0.5_e20_4step.json"},
    "gru3_1L_256": {"label": "GRU3 1L_256 (4 steps)",
                    "folder": "finished_ckpt/5_stepwise_distillation/progressive_gru3_1L_256_a0.5_e20/model/steps_04",
                    "config": "configs/students/gru3_1L_256.json",
                    "acc": "results/eval/stage_6_precision/runs/progressive_gru3_1L_256_a0.5_e20_4step.json"},
}
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE")
# categorical slots (dataviz reference palette); 6 hues can't all separate in a scatter, so every
# point also gets its own marker shape and a text label
COLORS = {"fp32": "#257de0", "fp16": "#00b894", "bf16": "#008a17", "fp8": "#f2a600", "int8": "#ee7fac",
          "int4": "#ec4647"}
SHAPES = {"fp32": "o", "fp16": "s", "bf16": "D", "fp8": "v", "int8": "^", "int4": "P"}
INK, INK_MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e4e4e4"


def load(name, device, random_weights):
    spec = MODELS[name]
    if random_weights:
        return build_model(json.loads((ROOT / spec["config"]).read_text())).to(device).eval(), 42, 4
    model, seed, steps = load_model(ROOT / spec["folder"], "best.pt", device)
    if steps != 4:
        sys.exit(f"{spec['folder']}: expected a 4-step progressive round, got {steps}")
    return model, seed, steps


def probe_inputs(obs, t_rel, n=4):
    x = torch.randn(n, 43, 6, device=obs.device)
    return obs[:n], x, torch.full((n,), 0.5, device=obs.device), t_rel[:n]


def windows(args, device, seed, n):
    return synthetic_windows(n, device) if args.synthetic else real_windows(args.nc_path, seed, n, device)


# ── check ───────────────────────────────────────────────────────────────────
def cmd_check(args):
    device = pick_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    for name in args.models:
        model, seed, steps = load(name, device, args.random_weights)
        rw, counts = qm.rewrite(model)
        obs, t_rel = windows(args, device, seed, 256)
        d = qm.max_abs_diff(model, rw, obs, t_rel, steps)
        d["replaced"] = counts
        d["ok"] = d["sample_max_abs"] <= args.tol
        res[name] = d
        print(f"{name}: replaced {counts} | velocity max |Δ| {d['velocity_max_abs']:.2e} | "
              f"{steps}-step sample max |Δ| {d['sample_max_abs']:.2e} (scale {d['sample_scale']:.2f}) "
              f"→ {'OK' if d['ok'] else 'MISMATCH'}")
    (OUT / "equivalence.json").write_text(json.dumps({"device": str(device), "tol": args.tol, "results": res}, indent=2))
    if not all(r["ok"] for r in res.values()):
        sys.exit("Rewrite does not match the original; not safe to time")


# ── time ────────────────────────────────────────────────────────────────────

def strict_fp32():
    """True fp32 everywhere: on Ampere (A40) cuDNN's GRU and matmuls otherwise default to TF32,
    which alone moves the original GRU3 by ~2e-3 and fails the rewrite check."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def tf32_flags():
    return {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32,
            "precision": torch.get_float32_matmul_precision()}

def cmd_time(args):
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    hw = ls.hardware(device, None if device.type == "cuda" else torch.get_num_threads())
    out_dir = OUT / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in ("n_calls", "n_warmup", "batch_size", "synthetic", "random_weights",
                                              "compile", "n_blocks", "group_size")}
    settings.update(n_samples=1, n_steps=4)
    print(f"Device: {ls.hw_key(hw)} | settings {settings}", flush=True)
    torch._dynamo.config.cache_size_limit = 64

    for name in args.models:
        todo = []
        for prec in args.precisions + ["fp32_original"]:
            p = out_dir / f"{name}_{prec}_b{args.batch_size}.json"
            if p.exists():
                prev = json.loads(p.read_text())
                if prev["settings"] == settings and ls.hw_key(prev["hardware"]) == ls.hw_key(hw):
                    print(f"{name} {prec}: done, skipping")
                    continue
            todo.append(prec)
        if not todo:
            continue
        model, seed, steps = load(name, device, args.random_weights)
        obs, t_rel = windows(args, device, seed, 16 * args.batch_size if args.synthetic else args.n_calls * args.batch_size)
        rw, counts = qm.rewrite(model)
        strict_fp32()   # timing the previous model (torchao / compile) can switch TF32 back on
        eq = qm.max_abs_diff(model, rw, obs[:256], t_rel[:256], steps)
        if eq["sample_max_abs"] > args.tol:
            sys.exit(f"{name}: rewrite differs from the original by {eq['sample_max_abs']:.2e} "
                     f"(TF32 flags: {tf32_flags()}); run `check`")
        probe = probe_inputs(obs, t_rel)
        for prec in todo:
            print(f"\n=== {name} | {prec} ===", flush=True)
            strict_fp32()   # every precision timed from the same fp32 settings
            if prec == "fp32_original":
                runner, info = model, {"precision": "fp32", "backend": "original model (nn.MultiheadAttention / "
                                                                    "cuDNN GRU), eager", "quantized_fraction": 0.0}
                compiled = False
            else:
                runner, info = qm.make_precision(rw, prec, probe, args.group_size)
                compiled = args.compile
            path = out_dir / f"{name}_{prec}_b{args.batch_size}.json"
            if runner is None:
                print(f"  no kernel: {info.get('error')}", flush=True)
                for e in info.get("failed_configs", []):
                    print(f"    {e}")
                path.write_text(json.dumps({"model": name, "precision": prec, "settings": settings, "hardware": hw,
                                            "available": False, "info": info}, indent=2))
                continue
            if compiled:
                try:
                    runner = torch.compile(runner)
                    with torch.no_grad():
                        runner(*probe)
                except Exception as e:                              # noqa: BLE001
                    print(f"  torch.compile failed ({type(e).__name__}: {str(e)[:150]}); timing eager", flush=True)
                    runner, compiled = runner._orig_mod if hasattr(runner, "_orig_mod") else runner, False
            info["compiled"] = compiled
            targs = SimpleNamespace(n_samples=1, n_steps=steps, amp=False, n_warmup=args.n_warmup,
                                    n_calls=args.n_calls, save_every=args.save_every)
            meta = {"settings": settings, "hw": ls.hw_key(hw), "point": path.stem, "backend": info.get("backend")}
            torch.manual_seed(0)
            t0 = time.time()
            times = ls.time_pair(runner, obs, t_rel, device, args.batch_size, targs,
                                 out_dir / f"{path.stem}.partial.npy", out_dir / f"{path.stem}.partial.json", meta)
            summ = ls.summarize(times, args.batch_size, args.n_blocks)
            res = {"model": name, "precision": prec, "available": True, "settings": settings, "hardware": hw,
                   "info": info, "rewrite_check": eq, "wall_s": round(time.time() - t0, 1), **summ}
            ls.atomic_write(out_dir / f"{path.stem}.npy", lambda p: ls.save_npy(p, times.astype(np.float32)))
            ls.atomic_write(path, lambda p: p.write_text(json.dumps(res, indent=2)))
            (out_dir / f"{path.stem}.partial.npy").unlink(missing_ok=True)
            (out_dir / f"{path.stem}.partial.json").unlink(missing_ok=True)
            print(f"  {info.get('backend')} | compiled {compiled} | quantized {info.get('quantized_fraction', 0):.1%} | "
                  f"mean {summ['mean_ms']:.3f} ms [{summ['mean_ci95'][0]:.3f}, {summ['mean_ci95'][1]:.3f}] | "
                  f"p99 {summ['p99_ms']:.3f}", flush=True)
            del runner
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ── crosscheck ──────────────────────────────────────────────────────────────
def cmd_crosscheck(args):
    from DataLoaders.ADSBdataset import get_dataloaders
    from extraneous import val_metrics as vm
    from precision_eval import build_variant
    device = pick_device(args.device)
    path = OUT / "crosscheck.json"
    OUT.mkdir(parents=True, exist_ok=True)
    done = json.loads(path.read_text()) if path.exists() else {"settings": None, "results": {}}
    settings = {"n_windows": args.n_windows, "subset_seed": 1234, "k": 20, "seed": 0, "group_size": args.group_size}
    if done["settings"] not in (None, settings):
        done = {"settings": None, "results": {}}
    done["settings"] = settings
    for name in args.models:
        model, seed, steps = load(name, device, False)
        _, _, test_loader = get_dataloaders(args.nc_path, batch_size=256, seed=seed, num_workers=0)
        ds = test_loader.dataset
        idx = vm.load_or_make_subset(ds, args.n_windows, 1234, OUT / f"test_subset_{args.n_windows}.json")
        loader = vm.subset_loader(ds, idx)
        fm, fs = ds.stats["feature_mean"], ds.stats["feature_std"]
        rw, _ = qm.rewrite(model)
        obs0 = next(iter(loader))
        probe = probe_inputs(obs0["obs"].to(device), obs0["t_rel"].to(device))
        for prec in args.precisions:
            key = f"{name}/{prec}"
            if key in done["results"]:
                print(f"{key}: done"); continue
            sim, _ = build_variant(model, prec, args.group_size)            # what the accuracy numbers used
            real, info = qm.make_precision(rw, prec, probe, args.group_size)   # what gets timed
            if real is None:
                done["results"][key] = {"available": False, "info": info}
                print(f"{key}: no kernel ({info.get('error')})"); continue
            a = vm.per_window(sim, loader, device, fm, fs, k=20, n_steps=steps, seed=0)
            b = vm.per_window(real, loader, device, fm, fs, k=20, n_steps=steps, seed=0)
            r = {"available": True, "backend": info.get("backend"), "n": int(len(a["avgFDE"]))}
            for m in METRICS:
                d = b[m] - a[m]
                half = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
                r[m] = {"simulated": float(a[m].mean()), "real": float(b[m].mean()), "diff": float(d.mean()),
                        "diff_ci95": [float(d.mean() - half), float(d.mean() + half)],
                        "rel_diff": float(d.mean() / a[m].mean())}
            # "consistent": the real model's avgFDE / minFDE within 1% of the simulated one
            r["consistent"] = all(abs(r[m]["rel_diff"]) < 0.01 for m in ("avgFDE", "minFDE"))
            done["results"][key] = r
            ls.atomic_write(path, lambda p: p.write_text(json.dumps(done, indent=2)))
            print(f"{key}: avgFDE sim {r['avgFDE']['simulated']:.1f} real {r['avgFDE']['real']:.1f} "
                  f"(Δ {r['avgFDE']['diff']:+.1f} [{r['avgFDE']['diff_ci95'][0]:+.1f}, {r['avgFDE']['diff_ci95'][1]:+.1f}]) | "
                  f"minFDE Δ {r['minFDE']['diff']:+.1f} → {'consistent' if r['consistent'] else 'DIFFERENT'}", flush=True)
    ls.atomic_write(path, lambda p: p.write_text(json.dumps(done, indent=2)))


# ── plot ────────────────────────────────────────────────────────────────────
def cmd_plot(args):
    lat_dir = OUT / "latency"
    cross = json.loads((OUT / "crosscheck.json").read_text())["results"] if (OUT / "crosscheck.json").exists() else {}
    rows = []
    for name, spec in MODELS.items():
        accf = ROOT / spec["acc"]
        if not accf.exists():
            print(f"{accf} missing (run the stage 6 PTQ eval of the e20 model first); skipping {name}")
            continue
        acc = json.loads(accf.read_text())
        n = acc["n_windows"]
        base = lat_dir / f"{name}_fp32_original_b{args.batch_size}.json"
        for prec in PRECS:
            a = acc["results"][prec]["accuracy"]
            lp = lat_dir / f"{name}_{prec}_b{args.batch_size}.json"
            lat = json.loads(lp.read_text()) if lp.exists() else None
            rows.append({
                "model": name, "label": spec["label"], "precision": prec,
                "accuracy_simulated": prec in SIMULATED, "size_mb": acc["results"][prec].get("size_mb"),
                "accuracy": {m: {"mean": a[m], "std": a.get(f"{m}_std"), "n": n,
                                 "ci95": None if a.get(f"{m}_std") is None else
                                 [a[m] - 1.96 * a[f"{m}_std"] / math.sqrt(n), a[m] + 1.96 * a[f"{m}_std"] / math.sqrt(n)]}
                             for m in METRICS},
                "latency_status": "not timed" if lat is None else ("ok" if lat.get("available") else "no kernel"),
                "latency": None if not (lat and lat.get("available")) else
                {k: lat[k] for k in ("mean_ms", "mean_ci95", "p50_ms", "p99_ms", "ms_per_window", "lag1_autocorr")},
                "backend": None if not lat else lat["info"].get("backend") or lat["info"].get("error"),
                "quantized_fraction_real": None if not lat else lat["info"].get("quantized_fraction"),
                "hardware": None if not lat else ls.hw_key(lat["hardware"]),
                "crosscheck": cross.get(f"{name}/{prec}"),
                "fp32_original_ms": json.loads(base.read_text())["mean_ms"] if base.exists() else None})
    if not rows:
        sys.exit("Nothing to plot")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precision.json").write_text(json.dumps(rows, indent=2))

    hws = sorted({r["hardware"] for r in rows if r["hardware"]})
    lines = ["# Accuracy vs latency across precisions (4-step students, PTQ)", "",
             f"Latency: {', '.join(hws) or 'not timed yet'}, batch {args.batch_size} × 1 future, 4 Euler steps, "
             "mean ms per call [95% CI]. Accuracy: test split, K = 20, mean ± std (fp8/int8/int4 = simulated "
             "weight-only PTQ). Cross-check: real quantized model − simulated, same 2,048 test windows.", "",
             "| model | precision | minADE | minFDE | avgADE | avgFDE | size MB | ms/call [95% CI] | backend | "
             "quantized | cross-check Δ avgFDE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in rows:
        a, l, c = r["accuracy"], r["latency"], r["crosscheck"]
        lat = r["latency_status"] if l is None else f"{l['mean_ms']:.3f} [{l['mean_ci95'][0]:.3f}, {l['mean_ci95'][1]:.3f}]"
        cc = "–" if not c or not c.get("available") else \
            f"{c['avgFDE']['diff']:+.1f} m ({c['avgFDE']['rel_diff']:+.2%}){'' if c['consistent'] else ' **differs**'}"
        qf = "" if r["quantized_fraction_real"] is None else f"{r['quantized_fraction_real']:.1%}"
        lines.append(f"| {r['label']} | {r['precision']}{'*' if r['accuracy_simulated'] else ''} | " +
                     " | ".join(f"{a[m]['mean']:.1f} ± {a[m]['std']:.0f}" for m in METRICS) +
                     f" | {r['size_mb'] or 0:.2f} | {lat} | {r['backend'] or '–'} | {qf} | {cc} |")
    lines += ["", "\\* accuracy of simulated weight-only PTQ (eval/precision_eval.py); latency of the real kernel."]
    for name in MODELS:
        o = next((r["fp32_original_ms"] for r in rows if r["model"] == name and r["fp32_original_ms"]), None)
        if o:
            lines.append(f"- {MODELS[name]['label']}: original model (nn.MultiheadAttention / cuDNN GRU, eager) "
                         f"fp32 {o:.3f} ms/call; the plotted fp32 is the rewritten, compiled model.")
    (OUT / "precision.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_MUTED, "axes.labelcolor": INK,
                         "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "text.color": INK})
    names = [m for m in MODELS if any(r["model"] == m for r in rows)]
    fig, axes = plt.subplots(1, len(names), figsize=(6.5 * len(names), 5.2), sharex=True, sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        rs = [r for r in rows if r["model"] == name]
        fp32 = next((r for r in rs if r["precision"] == "fp32" and r["latency"]), None)
        for r in rs:
            a = r["accuracy"][args.x]
            if r["latency"]:
                y, ci, hollow = r["latency"]["mean_ms"], r["latency"]["mean_ci95"], False
            elif fp32 and r["latency_status"] == "no kernel":   # drawn hollow at the fp32 latency
                y, ci, hollow = fp32["latency"]["mean_ms"], None, True
            else:
                continue
            xerr = None if a["ci95"] is None else [[a["mean"] - a["ci95"][0]], [a["ci95"][1] - a["mean"]]]
            yerr = None if ci is None else [[y - ci[0]], [ci[1] - y]]
            ax.errorbar(a["mean"], y, xerr=xerr, yerr=yerr, fmt="none", ecolor=INK_MUTED, elinewidth=1, capsize=3, zorder=2)
            c = COLORS[r["precision"]]
            ax.scatter(a["mean"], y, s=95, marker=SHAPES[r["precision"]], zorder=3,
                       facecolors="white" if hollow else c, edgecolors=c if hollow else "white",
                       linewidths=1.8 if hollow else 1.5)
            label = r["precision"] + (" (no kernel)" if hollow else "")
            cc = r["crosscheck"]
            if cc and cc.get("available") and not cc["consistent"]:
                label += " †"
            ax.annotate(label, (a["mean"], y), textcoords="offset points", xytext=(8, 5), fontsize=8, color=INK_MUTED)
        ax.set_title(MODELS[name]["label"], fontsize=10, loc="left")
        ax.set_xlabel(f"{args.x} (m, test split, K = 20; bars: 95% CI)")
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.grid(True, which="minor", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ys = [r["latency"]["mean_ms"] for r in rows if r["latency"]]
    log = bool(ys) and max(ys) / min(ys) >= 4        # log axis only when latencies span >= 4x
    if log:
        for ax in axes[0]:
            ax.set_yscale("log")
    axes[0][0].set_ylabel(f"latency per call, batch {args.batch_size} (ms{', log' if log else ''}; bars: 95% CI)")
    handles = [Line2D([], [], ls="", marker=SHAPES[p], markersize=9, markerfacecolor=COLORS[p],
                      markeredgecolor="white", label=p + ("*" if p in SIMULATED else "")) for p in PRECS]
    axes[0][-1].legend(handles=handles, title="precision (PTQ)", loc="upper right", frameon=False, fontsize=9)
    fig.suptitle(f"Accuracy vs latency across precisions — {', '.join(hws) or 'latency not timed'}", x=0.01,
                 ha="left", fontsize=10)
    fig.text(0.01, 0.01, "* accuracy = simulated weight-only PTQ; latency = real kernel.   hollow = no kernel on this "
             "GPU (plotted at fp32 latency).\n† the real kernel's accuracy differs by > 1% (see precision.md).   "
             "lower-left = better", fontsize=7.5, color=INK_MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    png = OUT / ("precision_tradeoff.png" if args.x == "avgFDE" else f"precision_tradeoff_{args.x}.png")
    fig.savefig(png, dpi=200)
    print(f"\n→ {OUT / 'precision.md'}, precision.json, {png.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="cuda")
    common.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    common.add_argument("--precisions", nargs="+", default=list(PRECS), choices=list(PRECS))
    common.add_argument("--group_size", type=int, default=64)
    common.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    common.add_argument("--synthetic", action="store_true")
    common.add_argument("--random_weights", action="store_true", help="smoke tests only")
    c = sub.add_parser("check", parents=[common]); c.add_argument("--tol", type=float, default=1e-3)
    t = sub.add_parser("time", parents=[common])
    t.add_argument("--batch_size", type=int, default=32)
    t.add_argument("--n_calls", type=int, default=10000)
    t.add_argument("--n_warmup", type=int, default=50)
    t.add_argument("--n_blocks", type=int, default=50)
    t.add_argument("--save_every", type=int, default=500)
    t.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--tol", type=float, default=1e-3)
    x = sub.add_parser("crosscheck", parents=[common]); x.add_argument("--n_windows", type=int, default=2048)
    pl = sub.add_parser("plot")
    pl.add_argument("--x", default="avgFDE", choices=METRICS)
    pl.add_argument("--batch_size", type=int, default=32)
    args = p.parse_args()
    # true fp32 everywhere: on Ampere (A40) cuDNN's GRU and matmuls otherwise default to TF32, which
    # alone moves the original GRU3 by ~2e-3 and made the rewrite check fail on the first A40 run
    strict_fp32()
    {"check": cmd_check, "time": cmd_time, "crosscheck": cmd_crosscheck, "plot": cmd_plot}[args.cmd](args)


if __name__ == "__main__":
    main()
