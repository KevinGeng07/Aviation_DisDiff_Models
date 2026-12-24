"""
Accuracy and latency vs. the number of sampled futures K, for the deployment models and their references.

Models (label → folder; steps are read from the checkpoint, 20 if it stores none):
    dit_cfm_7M              finished_ckpt/1_teacher/dit_cfm_7M                                 teacher, 20 steps
    4_256_full              finished_ckpt/alpha/distill_4_256_a0.5/model                       20-step student
    gru3_full               finished_ckpt/3_gru/gru3_1L_256_a0.5/model                         20-step student
    4_256_int8ptq_lora      7_lora/split/4_256/ptq/lora_fp16_ptq_int8_…                        4 steps
    4_256_int4qat_shmoe     7_moelora/shared/4_256/OLD_qat/sharedmoelora_n12_k6_r16_fp16_qat_int4_… 4 steps
    gru3_int8ptq_lora       same, gru3
    gru3_int4qat_shmoe      same, gru3

How K is varied: each test window is sampled ONCE with K_max = max(--ks) futures (torch.manual_seed(0)
before the first batch, the same for every model), and the metrics at each K use the first K of those
futures. So the curves are nested (K=5 ⊂ K=10 ⊂ …) and differ only by K, not by noise draws.

Metrics at every K (test split, ground truth, metres), as in eval/evaluate.py:
    minADE, minFDE, avgADE, avgFDE              means over the 63,016 test windows
    minFDE_turn, avgFDE_turn                    over the windows turning >= --turn_deg
    <metric>_std                                std over windows
    <metric>_p1 / _p99                          1st / 99th percentile over windows (every metric)
    <metric>_ci95                               95% bootstrap CI of the mean (--n_boot resamples of windows)
plus, unless --no_latency, latency per K: --lat_n_calls timed calls, each sampling K futures for --lat_batch_size test windows
(whole batch in one model call, as eval/latency.py), → ms per call, ms per window, windows/s.

Output, per model (rewritten after each part, so a job cut off by its time limit resumes):
    results/eval/k_curve/<label>.json     metrics + latency per K
    results/eval/k_curve/<label>.npz      per-window arrays <metric>_k<K> (+ "turning" mask), for paired tests
and with --collect (no GPU): results/eval/k_curve/summary.json + tables, including, per K and metric, the
paired difference of every model vs. --ref (default dit_cfm_7M) with a 95% bootstrap CI over the same
windows (the test loader is unshuffled and every model uses split seed 42, so window i is the same aircraft).

Usage (from the repo root; on Savio use savio/k_curve.sh):
    python eval/k_curve.py                                  # all 7 models
    python eval/k_curve.py --models gru3_full dit_cfm_7M
    python eval/k_curve.py --models gru3_int4qat_shmoe --max_batches 2 --lat_n_calls 5 --device cpu   # quick check
    python eval/k_curve.py --collect
"""
import argparse
import json
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from DataLoaders.ADSBdataset import get_dataloaders
from evaluate import load_model, pick_device, sample
from latency import real_windows, time_model, summarize
from training.loss_weighting import turn_angle

MODELS = {
    "dit_cfm_7M":          "finished_ckpt/1_teacher/dit_cfm_7M",
    "4_256_full":          "finished_ckpt/alpha/distill_4_256_a0.5/model",
    "gru3_full":           "finished_ckpt/3_gru/gru3_1L_256_a0.5/model",
    "4_256_int8ptq_lora":  "finished_ckpt/7_lora/split/4_256/ptq/lora_fp16_ptq_int8_4_256_steps04_a0.5/model",
    "4_256_int4qat_shmoe": "finished_ckpt/7_moelora/shared/4_256/OLD_qat/"
                           "sharedmoelora_n12_k6_r16_fp16_qat_int4_4_256_steps04_a0.5/model",
    "gru3_int8ptq_lora":   "finished_ckpt/7_lora/split/gru3/ptq/lora_fp16_ptq_int8_gru3_steps04_a0.5/model",
    "gru3_int4qat_shmoe":  "finished_ckpt/7_moelora/shared/gru3/OLD_qat/"
                           "sharedmoelora_n12_k6_r16_fp16_qat_int4_gru3_steps04_a0.5/model",
}
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE", "minFDE_turn", "avgFDE_turn")
OUT_DIR = ROOT / "results" / "eval" / "k_curve"


def bootstrap_ci(x, n_boot, rng, paired_with=None):
    """95% CI of mean(x) (or of mean(x - paired_with)) by resampling windows."""
    d = x - paired_with if paired_with is not None else x
    means = np.concatenate([d[rng.integers(0, len(d), size=(min(50, n_boot - i), len(d)))].mean(axis=1)
                            for i in range(0, n_boot, 50)])         # 50 resamples at a time: bounded memory
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def stats(x, n_boot, rng):
    x = x.astype(np.float64)
    p1, p99 = np.percentile(x, [1, 99])
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "p1": float(p1), "p99": float(p99), "ci95": bootstrap_ci(x, n_boot, rng)}


def accuracy(model, loader, feat_std, feat_mean, device, ks, n_steps, args):
    """Per-window arrays {metric_k<K>: (N,) float32} + turning mask, from one K_max sampling pass."""
    std_t = torch.tensor(feat_std, device=device, dtype=torch.float32)
    mean_t = torch.tensor(feat_mean, device=device, dtype=torch.float32)
    k_max, chunk = max(ks), args.chunk
    per = {f"{m}_k{k}": [] for k in ks for m in ("minADE", "minFDE", "avgADE", "avgFDE")}
    turning_all = []
    torch.manual_seed(0)
    with torch.no_grad():
        for b, batch in enumerate(loader):
            if args.max_batches is not None and b >= args.max_batches:
                break
            obs, fut, t_rel = (batch[k].to(device) for k in ("obs", "fut", "t_rel"))
            preds, chunk = sample(model, obs, t_rel, k_max, n_steps, device, chunk)    # (K_max, B, 43, 6)
            err = torch.norm((preds[..., :2] - fut[None, ..., :2]) * std_t[:2], dim=-1)  # (K_max, B, 43) m
            ade, fde = err.mean(-1), err[..., -1]                                      # (K_max, B)
            for k in ks:
                per[f"minADE_k{k}"].append(ade[:k].min(0).values.cpu())
                per[f"minFDE_k{k}"].append(fde[:k].min(0).values.cpu())
                per[f"avgADE_k{k}"].append(ade[:k].mean(0).cpu())
                per[f"avgFDE_k{k}"].append(fde[:k].mean(0).cpu())
            turning_all.append((turn_angle(obs, fut, mean_t, std_t) >= args.turn_deg).cpu())
            print(f"  batch {b + 1}/{len(loader)}", end="\r", flush=True)
    print()
    arrays = {k: torch.cat(v).numpy().astype(np.float32) for k, v in per.items()}
    arrays["turning"] = torch.cat(turning_all).numpy()
    return arrays


def metrics_from_arrays(arrays, ks, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    turn = arrays["turning"]
    out = {}
    for k in ks:
        row = {}
        for m in METRICS:
            base = m.replace("_turn", "")
            x = arrays[f"{base}_k{k}"]
            x = x[turn] if m.endswith("_turn") else x
            s = stats(x, n_boot, rng)
            row[m] = s["mean"]
            row.update({f"{m}_{q}": s[q] for q in ("std", "p1", "p99", "ci95")})
        out[str(k)] = row
    return out


def run(args):
    labels = args.models or list(MODELS)
    bad = [l for l in labels if l not in MODELS]
    if bad:
        sys.exit(f"Unknown model(s) {bad}; choose from {list(MODELS)}")
    ks = sorted(set(args.ks))
    device = pick_device(args.device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    ds = nc.Dataset(args.nc_path, "r")
    feat_mean, feat_std = np.array(ds.feature_mean), np.array(ds.feature_std)
    ds.close()
    settings = {"nc_path": args.nc_path, "device": gpu, "ckpt": args.ckpt, "ks": ks, "noise_seed": 0,
                "max_batches": args.max_batches, "turn_deg": args.turn_deg, "n_boot": args.n_boot}
    lat_settings = {"n_calls": args.lat_n_calls, "batch_size": args.lat_batch_size, "n_warmup": args.lat_n_warmup}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    loaders, pools = {}, {}

    for label in labels:
        folder = ROOT / MODELS[label]
        if not folder.is_dir():
            print(f"!! {label}: {folder} not found, skipped")
            continue
        out, npz = out_dir / f"{label}.json", out_dir / f"{label}.npz"
        print(f"\n=== {label}: {MODELS[label]} ===")
        model, seed, ckpt_steps = load_model(folder, args.ckpt, device)
        n_steps = ckpt_steps or args.n_steps
        state = {"model": label, "folder": MODELS[label], "steps": n_steps, "split_seed": seed,
                 "params": sum(p.numel() for p in model.parameters()), "settings": settings,
                 "n_windows": None, "n_turning": None, "accuracy": None, "latency_settings": None, "latency": {}}
        if out.exists() and not args.redo:
            prev = json.loads(out.read_text())
            if prev.get("settings") != settings or prev.get("steps") != n_steps:
                sys.exit(f"{out} was made with other settings; delete it, pass --redo, or use --out_dir")
            state = prev

        def save():
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_text(json.dumps(state, indent=2))
            tmp.replace(out)

        if state["accuracy"] is None or not npz.exists():
            if seed not in loaders:
                _, _, loaders[seed] = get_dataloaders(args.nc_path, batch_size=args.batch_size, seed=seed,
                                                      num_workers=args.num_workers)
            print(f"accuracy: {n_steps} steps, K_max={max(ks)}, K in {ks}")
            arrays = accuracy(model, loaders[seed], feat_std, feat_mean, device, ks, n_steps, args)
            np.savez_compressed(npz, **arrays)
            state["n_windows"], state["n_turning"] = int(arrays["turning"].size), int(arrays["turning"].sum())
            state["accuracy"] = metrics_from_arrays(arrays, ks, args.n_boot)
            save()
        for k in ks:
            r = state["accuracy"][str(k)]
            print(f"  K={k:<3} " + " | ".join(f"{m} {r[m]:.1f}" for m in METRICS))

        if not args.no_latency:
            if state.get("latency_settings") not in (None, lat_settings):     # latency is resumable separately
                print(f"latency was measured with {state['latency_settings']}; re-measuring with {lat_settings}")
                state["latency"] = {}
            state["latency_settings"] = lat_settings
            for k in ks:
                if str(k) in state["latency"]:
                    continue
                if seed not in pools:
                    pools[seed] = real_windows(args.nc_path, seed, args.lat_n_calls * args.lat_batch_size, device)
                print(f"latency K={k}")
                torch.manual_seed(0)
                times = time_model(model, *pools[seed], device, args.lat_batch_size, args.lat_n_calls, k,
                                   n_steps, args.lat_n_warmup, False)
                state["latency"][str(k)] = {q: float(v) for q, v in summarize(times, args.lat_batch_size).items()}
                save()
                print(f"  {state['latency'][str(k)]['ms_per_window']:.3f} ms/window")
        print(f"Saved {out}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def collect(args):
    out_dir = Path(args.out_dir)
    found = {l: json.loads((out_dir / f"{l}.json").read_text()) for l in MODELS if (out_dir / f"{l}.json").exists()}
    if not found:
        sys.exit(f"No results in {out_dir}")
    ks = sorted({int(k) for r in found.values() for k in (r.get("accuracy") or {})})
    arrays = {l: np.load(out_dir / f"{l}.npz") for l in found if (out_dir / f"{l}.npz").exists()}
    ref = args.ref if args.ref in arrays else None
    rng = np.random.default_rng(0)
    summary = {"ref": ref, "ks": ks, "models": {}, "paired_vs_ref": {}}
    for l, r in found.items():
        summary["models"][l] = {"folder": r["folder"], "steps": r["steps"], "params": r["params"],
                                "n_windows": r["n_windows"], "accuracy": r["accuracy"], "latency": r["latency"]}
    if ref:
        for l in arrays:
            if l == ref:
                continue
            a, b = arrays[l], arrays[ref]
            if a["turning"].shape != b["turning"].shape or (a["turning"] != b["turning"]).any():
                print(f"!! {l}: test windows differ from {ref}; no paired comparison")
                continue
            d = {}
            for k in ks:
                row = {}
                for m in METRICS:
                    base, turn = m.replace("_turn", ""), a["turning"] if m.endswith("_turn") else slice(None)
                    x, y = a[f"{base}_k{k}"][turn].astype(np.float64), b[f"{base}_k{k}"][turn].astype(np.float64)
                    row[m] = {"diff": float((x - y).mean()), "ci95": bootstrap_ci(x, args.n_boot, rng, y),
                              "rel": float(x.mean() / y.mean() - 1)}
                d[str(k)] = row
            summary["paired_vs_ref"][l] = d
    f = out_dir / "summary.json"
    f.write_text(json.dumps(summary, indent=2) + "\n")

    for k in ks:
        print(f"\n== K={k}  (metres; ± = 95% bootstrap CI half-width; ms/window if latency was measured)")
        print(f"  {'model':22} {'steps':>5} " + " ".join(f"{m:>18}" for m in METRICS) + f" {'ms/win':>8}")
        for l, r in found.items():
            a = (r.get("accuracy") or {}).get(str(k))
            if not a:
                continue
            cells = " ".join(f"{a[m]:9.1f} ±{(a[m + '_ci95'][1] - a[m + '_ci95'][0]) / 2:6.1f}" for m in METRICS)
            lat = r["latency"].get(str(k), {}).get("ms_per_window")
            print(f"  {l:22} {r['steps']:>5} {cells} {lat if lat is None else round(lat, 3)!s:>8}")
        if ref:
            print(f"  paired Δ vs {ref} (CI excluding 0 = significant):")
            for l, d in summary["paired_vs_ref"].items():
                cells = []
                for m in METRICS:
                    c = d[str(k)][m]
                    cells.append(f"{c['diff']:+.1f} [{c['ci95'][0]:+.0f},{c['ci95'][1]:+.0f}]".rjust(18))
                print(f"  {l:22}       " + " ".join(cells))
    print(f"\nSaved {f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=None, help=f"labels (default all): {', '.join(MODELS)}")
    p.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10, 20, 50])
    p.add_argument("--collect", action="store_true", help="only summarize existing results (no GPU)")
    p.add_argument("--ref", default="dit_cfm_7M", help="--collect: reference for the paired differences")
    p.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--n_steps", type=int, default=20, help="Euler steps if the checkpoint stores none")
    p.add_argument("--device", default="auto")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--chunk", type=int, default=256, help="trajectories per model call (halves on OOM)")
    p.add_argument("--max_batches", type=int, default=None, help="limit for a quick check")
    p.add_argument("--turn_deg", type=float, default=45.0)
    p.add_argument("--n_boot", type=int, default=1000, help="bootstrap resamples for the CIs")
    p.add_argument("--no_latency", action="store_true", help="metrics only (latency can be added later: "
                   "re-running without it keeps the metrics and only times)")
    p.add_argument("--lat_n_calls", type=int, default=200)
    p.add_argument("--lat_batch_size", type=int, default=64)
    p.add_argument("--lat_n_warmup", type=int, default=20)
    p.add_argument("--redo", action="store_true", help="ignore existing results for the chosen models")
    p.add_argument("--out_dir", default=str(OUT_DIR))
    a = p.parse_args()
    collect(a) if a.collect else run(a)
