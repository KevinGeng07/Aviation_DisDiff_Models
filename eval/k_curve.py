"""
Accuracy and latency vs. the number of sampled futures K, for the deployment models and their references.

Models (label → folder; steps are read from the checkpoint, 20 if it stores none):
    dit_cfm_7M         "Flow Small": 1_teacher/dit_cfm_7M                        20 steps, scored fp32, timed fp32
    4_256_full         SWDiT 4-256: alpha/distill_4_256_a0.5                     20 steps, scored fp32, timed fp16
    4_256_w4a16        7_moelora/shared/4_256/qat/shmoe_n12k6r16_fp16_w4a16_qat   4 steps, scored fp16, timed fp16
    4_256_w8a8         7_lora/split/4_256/ptq/lora_fp16_w8a8_ptq                  4 steps, scored fp16, timed fp16
    gru3_full / gru3_w4a16 / gru3_w8a8     the same three for GRU-SWDiT
Scoring precision = the one of the matching stage 1-5 (fp32) / stage 7 (fp16 row) evals. fp16 = weights in fp16
+ autocast (precision_eval's CastModel); for the W/A models it applies to everything that is not int4 / int8,
i.e. they are scored as W4A16 / W8A8 (simulated quantization, 16-bit sensitive layers for W8A8).

Seeds: --split_seed (42) picks the test aircraft, and a checkpoint that recorded another split is refused; one
that recorded none (the CITRIS teacher) is reported, since its training split cannot be checked here.
--seed (0, as in evaluate.py / precision_eval.py) seeds the sampling noise and the bootstrap.

How K is varied: each test window is sampled ONCE and the metrics at each K use the first K futures, so the
curves are nested (K=5 ⊂ K=10 ⊂ …) and differ only by K, not by noise draws. The first 20 futures are
drawn exactly as evaluate.py / precision_eval.py draw their K = 20 (same seed, batch size and order), so K=20 here
is the same experiment as those tables; futures beyond 20 come from a second random stream (--seed + 1) that
leaves the first untouched. Keep --batch_size 256 (their default) for this to hold.

Metrics at every K (test split, ground truth, metres), as in eval/evaluate.py:
    minADE, minFDE, avgADE, avgFDE              means over the 63,016 test windows
    minFDE_turn, avgFDE_turn                    over the windows turning >= --turn_deg
    <metric>_std                                std over windows
    <metric>_p1 / _p99                          1st / 99th percentile over windows (every metric)
    <metric>_ci95                               95% bootstrap CI of the mean (--n_boot resamples of windows)
plus, unless --no_latency, latency per K: --lat_n_calls timed calls, each sampling K futures for --lat_batch_size test
windows (whole batch in one eager model call, as eval/latency.py), → ms per call, ms per window, windows/s.
Every custom model is timed in fp16, Flow Small in fp32. The W/A models are timed as fp16 models with their
adapters and activation rounding off: simulated quantization only adds rounding work, so its time means
nothing. Real int8 / int4 kernels: latency_evals/savio/quant_tradeoff.sh (base models, no adapters).

Output, per model (rewritten after each part, so a job cut off by its time limit resumes):
    results/eval/k_curve_s42/<label>.json           metrics per K
    results/eval/k_curve_s42/<label>.npz            per-window arrays <metric>_k<K> (+ "turning" mask), for paired tests
    results/eval/k_curve_s42/<label>_latency.json   latency per K (own file: may come from another GPU)
and with --collect (no GPU): results/eval/k_curve_s42/summary.json + tables, including, per K and metric, the
paired difference of every model vs. --ref (default dit_cfm_7M) with a 95% bootstrap CI over the same
windows (the test loader is unshuffled and every model uses split seed 42, so window i is the same aircraft).

Usage (from the repo root; on Savio use savio/k_curve.sh):
    python eval/k_curve.py                                  # all 7 models
    python eval/k_curve.py --models gru3_full dit_cfm_7M
    python eval/k_curve.py --models gru3_w4a16 --max_batches 2 --lat_n_calls 5 --device cpu   # quick check
    python eval/k_curve.py --latency_only --lat_batch_size 1  # timing only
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
from evaluate import load_checkpoint, load_model, pick_device, sample
from latency import real_windows, time_model, summarize
from precision_eval import build_variant
import act_quant
from training.loss_weighting import turn_angle

MODELS = {                       # label → (folder, precision it is scored in, precision it is timed in)
    "dit_cfm_7M":  ("finished_ckpt/1_teacher/dit_cfm_7M", "fp32", "fp32"),
    "4_256_full":  ("finished_ckpt/alpha/distill_4_256_a0.5/model", "fp32", "fp16"),
    "4_256_w4a16": ("finished_ckpt/7_moelora/shared/4_256/qat/shmoe_n12k6r16_fp16_w4a16_qat_4_256/model", "fp16", "fp16"),
    "4_256_w8a8":  ("finished_ckpt/7_lora/split/4_256/ptq/lora_fp16_w8a8_ptq_4_256/model", "fp16", "fp16"),
    "gru3_full":   ("finished_ckpt/3_gru/gru3_1L_256_a0.5/model", "fp32", "fp16"),
    "gru3_w4a16":  ("finished_ckpt/7_moelora/shared/gru3/qat/shmoe_n12k6r16_fp16_w4a16_qat_gru3/model", "fp16", "fp16"),
    "gru3_w8a8":   ("finished_ckpt/7_lora/split/gru3/ptq/lora_fp16_w8a8_ptq_gru3/model", "fp16", "fp16"),
}
BASE_K = 20                      # futures per window in the other evals
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE", "minFDE_turn", "avgFDE_turn")
OUT_DIR = ROOT / "results" / "eval" / "k_curve_s42"     # s42 = data split; k_curve/ = the earlier runs


def bootstrap_ci(x, n_boot, rng, paired_with=None):
    """95% CI of mean(x) (or of mean(x - paired_with)) by resampling windows."""
    d = x - paired_with if paired_with is not None else x
    means = np.concatenate([d[rng.integers(0, len(d), size=(min(50, n_boot - i), len(d)))].mean(axis=1)
                            for i in range(0, n_boot, 50)])         # 50 resamples at a time: bounded memory
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [float(lo), float(hi)]


def recorded_split(folder, ckpt_name):
    """The split seed the checkpoint says it was trained with, or None if it doesn't say."""
    cfg = load_checkpoint(folder, ckpt_name, "cpu")[0].get("train_config") or {}
    return cfg.get("split_seed", cfg.get("seed"))


def stats(x, n_boot, rng):
    x = x.astype(np.float64)
    p1, p99 = np.percentile(x, [1, 99])
    return {"mean": float(x.mean()), "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
            "p1": float(p1), "p99": float(p99), "ci95": bootstrap_ci(x, n_boot, rng)}


def rng_state(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def set_rng_state(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


def accuracy(model, loader, feat_std, feat_mean, device, ks, n_steps, args):
    """Per-window arrays {metric_k<K>: (N,) float32} + turning mask, from one sampling pass (see "How K is varied")."""
    if device.type not in ("cuda", "cpu"):
        sys.exit("k_curve accuracy: use --device cuda or cpu")
    std_t = torch.tensor(feat_std, device=device, dtype=torch.float32)
    mean_t = torch.tensor(feat_mean, device=device, dtype=torch.float32)
    k_max, chunk = max(ks), args.chunk
    per = {f"{m}_k{k}": [] for k in ks for m in ("minADE", "minFDE", "avgADE", "avgFDE")}
    turning_all = []
    torch.manual_seed(args.seed + 1)
    extra_stream = rng_state(device)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        for b, batch in enumerate(loader):
            if args.max_batches is not None and b >= args.max_batches:
                break
            obs, fut, t_rel = (batch[k].to(device) for k in ("obs", "fut", "t_rel"))
            preds, chunk = sample(model, obs, t_rel, BASE_K, n_steps, device, chunk)   # (20, B, 43, 6), as evaluate.py
            if k_max > BASE_K:
                main_stream = rng_state(device)
                set_rng_state(extra_stream, device)
                more, chunk = sample(model, obs, t_rel, k_max - BASE_K, n_steps, device, chunk)
                extra_stream = rng_state(device)
                set_rng_state(main_stream, device)
                preds = torch.cat([preds, more])                                       # (K_max, B, 43, 6)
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


def metrics_from_arrays(arrays, ks, n_boot, seed):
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
    settings = {"nc_path": args.nc_path, "device": gpu, "ckpt": args.ckpt, "ks": ks, "noise_seed": args.seed,
                "noise_streams": f"first {BASE_K} futures as evaluate.py, rest from seed + 1", "batch_size": args.batch_size,
                "split_seed": args.split_seed, "max_batches": args.max_batches, "turn_deg": args.turn_deg,
                "n_boot": args.n_boot}
    lat_settings = {"device": gpu, "ckpt": args.ckpt, "n_calls": args.lat_n_calls, "seed": args.seed,
                    "batch_size": args.lat_batch_size, "n_warmup": args.lat_n_warmup}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    loader = pool = None

    def resume(path, want):
        """The saved state if it was made with the same settings, folder, precision and steps."""
        if not path.exists() or args.redo:
            return None
        prev = json.loads(path.read_text())
        if any(prev.get(k) != v for k, v in want.items()):
            sys.exit(f"{path} was made with other settings; delete it, pass --redo, or use --out_dir")
        return prev

    def save(path, state):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(state, indent=2))
        tmp.replace(path)

    for label in labels:
        rel, acc_prec, lat_prec = MODELS[label]
        folder = ROOT / rel
        if not folder.is_dir():
            sys.exit(f"{label}: {folder} not found")
        print(f"\n=== {label}: {rel} (scored {acc_prec}, timed {lat_prec}) ===")
        trained_split = recorded_split(folder, args.ckpt)
        if trained_split is None:
            print(f"!! {label}: the checkpoint records no split seed, so whether its training aircraft overlap the "
                  f"split-{args.split_seed} test set cannot be checked")
        elif trained_split != args.split_seed:
            sys.exit(f"{label}: trained with split seed {trained_split}, test split is {args.split_seed}: "
                     "training aircraft would leak into the test set")
        base, _, ckpt_steps = load_model(folder, args.ckpt, device)
        n_steps = ckpt_steps or args.n_steps
        n_params = sum(p.numel() for p in base.parameters())
        ident = {"model": label, "folder": rel, "steps": n_steps}

        if not args.latency_only:
            out, npz = out_dir / f"{label}.json", out_dir / f"{label}.npz"
            ident_acc = {**ident, "precision": acc_prec}
            state = resume(out, {**ident_acc, "settings": settings})
            if state is None or not npz.exists():
                if loader is None:
                    _, _, loader = get_dataloaders(args.nc_path, batch_size=args.batch_size, seed=args.split_seed,
                                                   num_workers=args.num_workers)
                print(f"accuracy: {n_steps} steps, K_max={max(ks)}, K in {ks}")
                model, _ = build_variant(base, acc_prec, 64)
                arrays = accuracy(model, loader, feat_std, feat_mean, device, ks, n_steps, args)
                np.savez_compressed(npz, **arrays)
                state = {**ident_acc, "split_seed": args.split_seed, "checkpoint_split_seed": trained_split,
                         "params": n_params, "settings": settings,
                         "n_windows": int(arrays["turning"].size), "n_turning": int(arrays["turning"].sum()),
                         "accuracy": metrics_from_arrays(arrays, ks, args.n_boot, args.seed)}
                save(out, state)
                print(f"Saved {out}")
            for k in ks:
                a = state["accuracy"][str(k)]
                print(f"  K={k:<3} " + " | ".join(f"{m} {a[m]:.1f}" for m in METRICS))

        if not args.no_latency:
            out = out_dir / f"{label}_latency.json"
            ident_lat = {**ident, "precision": lat_prec}
            state = resume(out, {**ident_lat, "settings": lat_settings}) or \
                {**ident_lat, "params": n_params, "settings": lat_settings, "latency": {}}
            model, _ = build_variant(base, lat_prec, 64)
            act_quant.set_prec(model, None)          # W8A8: time the fp16 model, not the simulated rounding
            for k in ks:
                if str(k) in state["latency"]:
                    continue
                if pool is None:
                    pool = real_windows(args.nc_path, args.split_seed, args.lat_n_calls * args.lat_batch_size, device)
                print(f"latency K={k}")
                torch.manual_seed(args.seed)
                times = time_model(model, *pool, device, args.lat_batch_size, args.lat_n_calls, k,
                                   n_steps, args.lat_n_warmup, False)
                state["latency"][str(k)] = {q: float(v) for q, v in summarize(times, args.lat_batch_size).items()}
                save(out, state)
                print(f"  {state['latency'][str(k)]['mean_ms']:.3f} ms/call")
            print(f"Saved {out}")
        model = base = None
        if device.type == "cuda":
            torch.cuda.empty_cache()


def collect(args):
    out_dir = Path(args.out_dir)
    found = {l: json.loads((out_dir / f"{l}.json").read_text()) for l in MODELS if (out_dir / f"{l}.json").exists()}
    if not found:
        sys.exit(f"No results in {out_dir}")
    for l, r in found.items():
        lat = out_dir / f"{l}_latency.json"
        lat = json.loads(lat.read_text()) if lat.exists() else {}
        r["latency_precision"] = lat.get("precision")
        r["latency"], r["latency_settings"] = lat.get("latency", {}), lat.get("settings")
    ks = sorted({int(k) for r in found.values() for k in (r.get("accuracy") or {})})
    arrays = {l: np.load(out_dir / f"{l}.npz") for l in found if (out_dir / f"{l}.npz").exists()}
    ref = args.ref if args.ref in arrays else None
    rng = np.random.default_rng(args.seed)
    summary = {"ref": ref, "ks": ks, "models": {}, "paired_vs_ref": {}}
    for l, r in found.items():
        summary["models"][l] = {"folder": r["folder"], "steps": r["steps"], "precision": r["precision"],
                                "params": r["params"], "latency_precision": r["latency_precision"], "latency_settings": r["latency_settings"],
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
    p.add_argument("--seed", type=int, default=0, help="sampling noise and bootstrap (0 = the other evals)")
    p.add_argument("--split_seed", type=int, default=42, help="aircraft split (42 throughout the pipeline)")
    part = p.add_mutually_exclusive_group()
    part.add_argument("--no_latency", action="store_true", help="metrics only")
    part.add_argument("--latency_only", action="store_true", help="timing only")
    p.add_argument("--lat_n_calls", type=int, default=200)
    p.add_argument("--lat_batch_size", type=int, default=64)
    p.add_argument("--lat_n_warmup", type=int, default=20)
    p.add_argument("--redo", action="store_true", help="ignore existing results for the chosen models")
    p.add_argument("--out_dir", default=str(OUT_DIR))
    a = p.parse_args()
    collect(a) if a.collect else run(a)
