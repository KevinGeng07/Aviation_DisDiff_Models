"""
Latency of the stage 1-3 architectures (2 teachers, 7 stage 2 students, 3 GRU students) at the standard
setting shared with tradeoff.py and quant_tradeoff.py: fp32, 1 aircraft x K = 20 futures per call, 20 Euler steps.

Each model is timed twice, in one job on one GPU:
    compiled   attention / GRU rewritten as nn.Linear (quant_models.rewrite, checked equal to the original
               first), torch.compile mode reduce-overhead (CUDA graphs)          = tradeoff.py's default
    eager      the original model (nn.MultiheadAttention / cuDNN GRU), no torch.compile
Both in strict fp32 (no TF32). Timing, warm-up and CIs are latency_sweep.py's: synchronized calls on test windows
already on the GPU, 50 warm-up calls, 10,000 timed calls, batch-means 95% CI. One call = the full Euler sampling loop.

    python latency_evals/eval/arch_latency.py time      # -> results/arch/latency/<model>_<mode>_b1_k20.{json,npy}
    python latency_evals/eval/arch_latency.py table     # -> results/arch/arch_b1_k20.{md,json} (+ accuracy)
(results/ = latency_evals/results/; on Savio: sbatch latency_evals/savio/arch_latency.sh.) Finished points are
skipped and partial timings resume. Accuracy is read from the existing evals (test split, K = 20, fp32).
"""
import argparse
import json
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
OUT = ls.RESULTS / "arch"
STEPS = 20
MODES = ("compiled", "eager")
S2, S3 = "results/eval/stage_2_architecture/base_distilled_eval.json", "results/eval/stage_3_gru/full_eval_b64.json"
MODELS = {                       # name -> (folder, config (smoke tests), accuracy file)
    "dit_cfm_20M": ("finished_ckpt/1_teacher/dit_cfm_20M", "configs/teacher_dit_cfm_20M.json", S2),
    "dit_cfm_7M":  ("finished_ckpt/1_teacher/dit_cfm_7M", "configs/teacher_dit_cfm_7M.json", S2),
    **{f"distill_{l}_{w}": (f"finished_ckpt/2_architecture/distill_{l}_{w}/model",
                            f"configs/students/swi_dit_{l}L_{w}.json", S2)
       for l, w in ((2, 128), (2, 256), (2, 384), (4, 128), (4, 256), (4, 384), (6, 128))},
    **{g: (f"finished_ckpt/3_gru/{g}/model", f"configs/students/{g}.json", S3)
       for g in ("gru1_2L_256", "gru2_2L_256", "gru3_1L_256")},
}
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE")


def tag(args):
    return f"b{args.batch_size}_k{args.n_samples}"


def strict_fp32():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def cmd_time(args):
    from torch._dynamo.utils import counters
    device = pick_device(args.device)
    torch.backends.cudnn.benchmark = False
    torch._dynamo.config.cache_size_limit = 64
    hw = ls.hardware(device, None if device.type == "cuda" else torch.get_num_threads())
    settings = {k: getattr(args, k) for k in ("n_calls", "n_warmup", "batch_size", "n_samples", "n_blocks",
                                              "synthetic", "random_weights")}
    settings.update(precision="fp32", strict_fp32=True, n_steps=args.n_steps)
    print(f"Device: {ls.hw_key(hw)} | settings {settings}", flush=True)
    out_dir = OUT / "latency"
    out_dir.mkdir(parents=True, exist_ok=True)
    pools = {}
    for name in args.models:
        folder, cfg, _ = MODELS[name]
        todo = []
        for mode in args.modes:
            path = out_dir / f"{name}_{mode}_{tag(args)}.json"
            if path.exists():
                prev = json.loads(path.read_text())
                if prev["settings"] == settings and ls.hw_key(prev["hardware"]) == ls.hw_key(hw):
                    print(f"{name} {mode}: done, skipping")
                    continue
                print(f"{name} {mode}: other settings/hardware; redoing")
            todo.append((mode, path))
        if not todo:
            continue
        print(f"\n=== {name} | {folder} ===", flush=True)
        if args.random_weights:
            model, seed = build_model(json.loads((ROOT / cfg).read_text())).to(device).eval(), 42
        else:
            model, seed, ckpt_steps = load_model(ROOT / folder, "best.pt", device)
            if (ckpt_steps or STEPS) != args.n_steps:
                sys.exit(f"{folder} holds a {ckpt_steps}-step model, expected {args.n_steps}")
        key = "synthetic" if args.synthetic else seed
        if key not in pools:
            pools[key] = synthetic_windows(16 * args.batch_size, device) if args.synthetic else \
                real_windows(args.nc_path, seed, args.n_calls * args.batch_size, device)
        obs, t_rel = pools[key]
        for mode, path in todo:
            strict_fp32()
            runner, info = model, {"mode": mode}
            skips0, breaks0 = counters["inductor"].get("cudagraph_skips", 0), sum(counters["graph_break"].values())
            if mode == "compiled":
                runner, info["replaced"] = qm.rewrite(model)
                eq = qm.max_abs_diff(model, runner, obs[:256], t_rel[:256], args.n_steps)
                info["rewrite_check"] = eq
                if not eq["sample_max_abs"] <= args.tol:
                    sys.exit(f"{name}: rewrite differs from the original by {eq['sample_max_abs']:.2e}; not timed")
                runner = torch.compile(runner, mode="reduce-overhead")
            targs = SimpleNamespace(n_samples=args.n_samples, n_steps=args.n_steps, amp=False, n_warmup=args.n_warmup,
                                    n_calls=args.n_calls, save_every=500)
            meta = {"settings": settings, "hw": ls.hw_key(hw), "point": path.stem}
            part, part_meta = out_dir / f"{path.stem}.partial.npy", out_dir / f"{path.stem}.partial.json"
            torch.manual_seed(0)
            t0 = time.time()
            times = ls.time_pair(runner, obs, t_rel, device, args.batch_size, targs, part, part_meta, meta)
            summ = ls.summarize(times, args.batch_size, args.n_blocks)
            if mode == "compiled":     # > 0: part of the model ran uncompiled, so the point isn't comparable
                info["graph_breaks"] = sum(counters["graph_break"].values()) - breaks0
                info["cudagraph_skips"] = counters["inductor"].get("cudagraph_skips", 0) - skips0
            res = {"model": name, "mode": mode, "folder": folder, "params": sum(p.numel() for p in model.parameters()),
                   "settings": settings, "hardware": hw, "info": info, "wall_s": round(time.time() - t0, 1), **summ}
            ls.atomic_write(path.with_suffix(".npy"), lambda p: ls.save_npy(p, times.astype(np.float32)))
            ls.atomic_write(path, lambda p: p.write_text(json.dumps(res, indent=2)))
            part.unlink(missing_ok=True)
            part_meta.unlink(missing_ok=True)
            print(f"  {mode} | graph breaks {info.get('graph_breaks', '-')}, cudagraph skips "
                  f"{info.get('cudagraph_skips', '-')} | mean {summ['mean_ms']:.3f} ms [{summ['mean_ci95'][0]:.3f}, "
                  f"{summ['mean_ci95'][1]:.3f}] | p50 {summ['p50_ms']:.3f} | p99 {summ['p99_ms']:.3f}", flush=True)
            del runner
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def cmd_table(args):
    rows, hws, bad = [], set(), []
    for name, (_, _, accf) in MODELS.items():
        acc = json.loads((ROOT / accf).read_text())["results"][name]["accuracy"]
        row = {"model": name, "accuracy_file": accf, "accuracy": {m: acc[m] for m in METRICS}, "latency": {}}
        for mode in MODES:
            p = OUT / "latency" / f"{name}_{mode}_{tag(args)}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text())
            hws.add(ls.hw_key(d["hardware"]))
            row["params"], row["settings"] = d["params"], d["settings"]
            row["latency"][mode] = {k: d[k] for k in ("mean_ms", "mean_ci95", "p50_ms", "p99_ms")}
            if d["info"].get("graph_breaks") or d["info"].get("cudagraph_skips"):
                bad.append(name)
        rows.append(row)
    done = [r["settings"] for r in rows if r["latency"]]
    if not done:
        sys.exit("No timings yet; run `time` first")
    if len(hws) > 1 or any(s != done[0] for s in done):
        sys.exit(f"Timings come from different hardware or settings ({sorted(hws)}); not tabulating them together")
    s = done[0]
    cell = lambda l, k: "–" if l is None else (f"{l['mean_ms']:.2f} [{l['mean_ci95'][0]:.2f}, {l['mean_ci95'][1]:.2f}]"
                                               if k == "mean" else f"{l[k]:.2f}")
    lines = [f"# Architecture latency (stages 1-3): {next(iter(hws))}, fp32", "",
             f"{s['batch_size']} aircraft × {s['n_samples']} futures per call, {s['n_steps']} Euler steps, {s['n_calls']:,} calls, "
             "mean ms per call [95% CI]. Compiled = attention / GRU as nn.Linear + torch.compile reduce-overhead; "
             "uncompiled = original model (cuDNN GRU). Accuracy: test split, K = 20, metres.", "",
             "| model | params | " + " | ".join(METRICS) + " | compiled ms | p99 | uncompiled ms | p99 |",
             "|---|---:|" + "---:|" * (len(METRICS) + 4)]
    for r in rows:
        c, e = r["latency"].get("compiled"), r["latency"].get("eager")
        params = f"{r['params'] / 1e6:.2f}M" if r["latency"] else "–"
        lines.append(f"| {r['model']} | {params} | " + " | ".join(f"{r['accuracy'][m]:.1f}" for m in METRICS) +
                     f" | {cell(c, 'mean')} | {cell(c, 'p99_ms')} | {cell(e, 'mean')} | {cell(e, 'p99_ms')} |")
    if bad:
        lines += ["", f"**Not fully compiled (graph breaks / CUDA-graph skips), not comparable: {', '.join(bad)}**"]
    (OUT / f"arch_{tag(args)}.md").write_text("\n".join(lines) + "\n")
    (OUT / f"arch_{tag(args)}.json").write_text(json.dumps(rows, indent=2))
    print("\n".join(lines) + f"\n\n-> {OUT / f'arch_{tag(args)}.md'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--batch_size", type=int, default=1)
    common.add_argument("--n_samples", type=int, default=20, help="futures per aircraft (K)")
    t = sub.add_parser("time", parents=[common])
    t.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    t.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    t.add_argument("--device", default="cuda")
    t.add_argument("--n_calls", type=int, default=10000)
    t.add_argument("--n_warmup", type=int, default=50)
    t.add_argument("--n_blocks", type=int, default=50)
    t.add_argument("--n_steps", type=int, default=STEPS)
    t.add_argument("--tol", type=float, default=1e-3, help="largest allowed rewrite-vs-original sample difference")
    t.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    t.add_argument("--synthetic", action="store_true")
    t.add_argument("--random_weights", action="store_true", help="smoke tests only")
    sub.add_parser("table", parents=[common])
    args = p.parse_args()
    cmd_time(args) if args.cmd == "time" else cmd_table(args)


if __name__ == "__main__":
    main()
