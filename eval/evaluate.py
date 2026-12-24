"""
Evaluate finished CFM SWI_DiT checkpoints on the test set.

Usage (from the repo root):
    python eval/evaluate.py                                   # every model in finished_ckpt/
    python eval/evaluate.py finished_ckpt/2_architecture      # one pipeline stage
    python eval/evaluate.py finished_ckpt/2_architecture/distill_4_256 --device mps
    python eval/evaluate.py checkpoints/swi_dit --ckpt best_swi_dit.pt   # the preset teacher
    python eval/evaluate.py --n_samples 20 --max_batches 10

With no folders, every folder under finished_ckpt/ holding best.pt (or --ckpt) is one
model, e.g. finished_ckpt/2_architecture/distill_4_256/model and each round of
finished_ckpt/5_stepwise_distillation/progressive_4_256/model/steps_NN; models are named after the
folder above model/. Every model is scored on the test aircraft of its run's split seed
(train_config split_seed, 42 throughout the pipeline), so they share one test set. A folder given on the command line can be the run folder itself
or any parent of it. A checkpoint that was split to fit GitHub's file limit
(finished_ckpt/compress_ckpts.py's best.pt.gz.part000 + best.pt.manifest.json, or the
older best_0.pt, best_1.pt, ... / best.pt.part_aa, ...) is joined in memory automatically. Progressive-distillation students are sampled with their own
step count (stored in the checkpoint) instead of --n_steps.

For every test window the model samples K possible futures (K = --n_samples).
Errors are distances in metres between predicted and true (x, y) positions:

    ADE  = average error over all 43 future steps     (how good is the whole path)
    FDE  = error at the last future step only           (how good is the endpoint)
    min  = error of the best of the K samples           (did ANY sample get it right)
    avg  = error averaged over the K samples            (how good is a typical sample)
    p1 / p99 = 1st / 99th percentile over test windows of minADE and minFDE
               (the easiest and hardest 1% of windows; the plain values are means)
    *_std    = standard deviation over test windows of each metric (how much the error
               varies from window to window; NOT run-to-run variation across training seeds)

So you get minADE, minFDE, avgADE, avgFDE, each averaged over all test windows,
and minFDE_turn / avgFDE_turn: the same over only the windows whose true future
turns >= --turn_deg (default 45°) away from the last observed heading
(training/loss_weighting.py), since that is where the models under-turn.
"""
import argparse
import hashlib
import io
import json
import re
import sys
import zlib
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from DataLoaders.ADSBdataset import get_dataloaders
from models.registry import build_model, model_weights
from models.cfm import euler_sample
from training.loss_weighting import turn_angle

def find_run_folders(ckpt_name, root=ROOT / "finished_ckpt"):
    """Every folder under root holding ckpt_name (or split pieces of it) — one per model."""
    stem  = Path(ckpt_name).stem
    found = [*Path(root).rglob(ckpt_name), *Path(root).rglob(f"{stem}_0.pt"),
             *Path(root).rglob(f"{ckpt_name}.manifest.json")]
    return sorted({p.parent for p in found})


def model_name(folder, n_steps=None):
    """finished_ckpt/2_architecture/distill_4_256/model → distill_4_256 (the folder above model/);
    progressive rounds (.../model/steps_NN) get _<n>step."""
    parts = Path(folder).resolve().parts
    if "model" in parts[1:]:
        name = parts[len(parts) - 1 - parts[::-1].index("model") - 1]
    else:
        name = Path(folder).name
    return name + (f"_{n_steps}step" if n_steps else "")


def find_file(folder, name):
    matches = sorted(Path(folder).rglob(name))
    return matches[0] if matches else None


def find_pieces(folder, ckpt_name):
    """Byte pieces of a checkpoint that was too big for GitHub, in join order:
    best_0.pt, best_1.pt, ...   (split -d, renamed to .pt)
    best.pt.part_aa, _ab, ...   (split's default names)
    Returns [] if there are none."""
    stem = Path(ckpt_name).stem
    numbered = [p for p in Path(folder).rglob(f"{stem}_*.pt")
                if re.fullmatch(rf"{re.escape(stem)}_\d+\.pt", p.name)]
    if numbered:
        return sorted(numbered, key=lambda p: (p.parent, int(p.stem.rsplit("_", 1)[1])))
    return sorted(Path(folder).rglob(f"{ckpt_name}.part_*"))


def read_compressed(manifest_path):
    """Rebuild a checkpoint split by finished_ckpt/compress_ckpts.py, in memory, checking its sha256."""
    m = json.loads(manifest_path.read_text())
    parts = [manifest_path.parent / name for name in m["parts"]]
    missing = [p.name for p in parts if not p.exists()]
    if missing:
        sys.exit(f"{manifest_path}: missing parts {missing}")
    print(f"Decompressing {len(parts)} parts: {', '.join(p.name for p in parts)}")
    d, buf = zlib.decompressobj(), io.BytesIO()
    for p in parts:
        buf.write(d.decompress(p.read_bytes()))
    buf.write(d.flush())
    data = buf.getvalue()
    if len(data) != m["size"] or hashlib.sha256(data).hexdigest() != m["sha256"]:
        sys.exit(f"{manifest_path}: decompressed checkpoint fails its sha256/size check")
    buf.seek(0)
    return buf


def load_checkpoint(folder, ckpt_name, device):
    """Load ckpt_name from folder; if only split pieces exist, join them in memory first
    (nothing is written to disk). Returns (checkpoint dict, path of the checkpoint)."""
    ckpt_path = find_file(folder, ckpt_name)
    if ckpt_path is not None:
        return torch.load(ckpt_path, map_location=device, weights_only=False), ckpt_path

    manifest = find_file(folder, f"{ckpt_name}.manifest.json")
    if manifest is not None:
        ckpt_path = manifest.parent / ckpt_name
        return torch.load(read_compressed(manifest), map_location=device, weights_only=False), ckpt_path

    pieces = find_pieces(folder, ckpt_name)
    if pieces:
        if len({p.parent for p in pieces}) > 1:
            sys.exit(f"Pieces of {ckpt_name} found in more than one folder under {folder}: "
                     + ", ".join(str(p) for p in pieces))
        print(f"Joining {len(pieces)} pieces: {', '.join(p.name for p in pieces)}")
        data = b"".join(p.read_bytes() for p in pieces)
        ckpt_path = pieces[0].parent / ckpt_name
        return torch.load(io.BytesIO(data), map_location=device, weights_only=False), ckpt_path

    sys.exit(f"No {ckpt_name} (or split pieces of it) found under {folder}")


def load_model(folder, ckpt_name, device):
    ckpt, ckpt_path = load_checkpoint(folder, ckpt_name, device)

    # architecture: student_config.json next to the checkpoint, else the copy saved inside it,
    # else the configs/teacher*.json whose "checkpoint" is this file
    cfg_path = ckpt_path.parent / "student_config.json"
    teachers = [json.loads(p.read_text()) for p in sorted((ROOT / "configs").glob("teacher*.json"))]
    named    = [c for c in teachers
                if (ROOT / c.get("checkpoint", "-")).resolve() == ckpt_path.resolve()]
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    elif ckpt.get("student_config"):
        cfg = ckpt["student_config"]
    elif named:
        cfg = named[0]
    else:
        sys.exit(f"No student_config.json next to {ckpt_path} and none stored in the checkpoint")

    model = build_model(cfg).to(device)
    model.load_state_dict(model_weights(ckpt))   # EMA weights if saved, like training's val
    if cfg.get("base_act_quant"):                # LoRA on a W8A8 / W4A4 base: score it as deployed
        from models.Swi_DiT_LoRA import apply_base_act_quant
        apply_base_act_quant(model, cfg)
    model.eval()

    # the split seed decides the test aircraft; older checkpoints only stored "seed" (= split then)
    train_config = ckpt.get("train_config", {})
    split_seed   = train_config.get("split_seed", train_config.get("seed", 42))
    # eval precision: fp32 unless the config sets "eval_amp" (CUDA only). The config's "amp" is
    # for distillation only (fp16 teacher calls in training), so it does not affect eval.
    model.default_amp = bool(cfg.get("eval_amp")) and device.type == "cuda"
    print(f"Checkpoint: {ckpt_path} (epoch {ckpt.get('epoch')})"
          f"{' | fp16 sampling by default (--no-amp to turn off)' if model.default_amp else ''}")
    print(f"Model: {cfg.get('arch', 'swi_dit')} {cfg['model']} | "
          f"{sum(p.numel() for p in model.parameters()):,} params")
    return model, split_seed, ckpt.get("n_steps")   # n_steps: set by progressive distillation


AMP_DTYPES = {"cuda": torch.float16, "mps": torch.float16, "cpu": torch.bfloat16}


def sample(model, obs, t_rel, n_samples, n_steps, device, chunk=256, amp=False):
    """euler_sample, running up to `chunk` trajectories per model call. If that runs out of
    GPU memory, halve the chunk and retry with the same random state, so the sampled
    futures are identical whatever chunk size ends up working. Returns (preds, chunk used).
    amp=True runs the model in half precision (fp16 on GPU, bf16 on CPU): about half the
    activation memory and faster on tensor-core GPUs; results change slightly, not exactly."""
    if amp:
        with torch.autocast(device_type=device.type, dtype=AMP_DTYPES[device.type]):
            preds, chunk = sample(model, obs, t_rel, n_samples, n_steps, device, chunk)
        return preds.float(), chunk
    while True:
        cpu_state  = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        try:
            return euler_sample(model, obs, t_rel, n_samples=n_samples, n_steps=n_steps,
                                device=str(device), chunk=chunk), chunk
        except RuntimeError as e:
            if "out of memory" not in str(e) or chunk <= 1:
                raise
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, device)
                torch.cuda.empty_cache()
            chunk //= 2
            print(f"\n  out of GPU memory, retrying with --chunk {chunk}")


def evaluate(model, test_loader, feat_mean, feat_std, device, n_samples, n_steps, max_batches,
             turn_deg=45.0, chunk=256, amp=False):
    mean_t = torch.tensor(feat_mean, device=device, dtype=torch.float32)
    std_t  = torch.tensor(feat_std,  device=device, dtype=torch.float32)
    std_xy = std_t[:2]
    totals = {"minADE": 0.0, "minFDE": 0.0, "avgADE": 0.0, "avgFDE": 0.0,
              "minFDE_turn": 0.0, "avgFDE_turn": 0.0}
    n_windows = n_turn = 0
    # kept per window for the percentiles and standard deviations
    per_window = {k: [] for k in totals}

    with torch.no_grad():
        for b, batch in enumerate(test_loader):
            if max_batches is not None and b >= max_batches:
                break
            obs   = batch["obs"].to(device)
            fut   = batch["fut"].to(device)
            t_rel = batch["t_rel"].to(device)

            preds, chunk = sample(model, obs, t_rel, n_samples, n_steps, device, chunk, amp)  # (K, B, 43, 6)

            # back to metres: only x, y; the mean cancels in a difference, so multiply by std
            pred_xy = preds[..., :2] * std_xy            # (K, B, 43, 2)
            true_xy = fut[..., :2] * std_xy              # (B, 43, 2)

            err = torch.norm(pred_xy - true_xy[None], dim=-1)   # (K, B, 43) metres per step
            ade = err.mean(dim=-1)                              # (K, B) average over steps
            fde = err[..., -1]                                  # (K, B) last step

            turning = turn_angle(obs, fut, mean_t, std_t) >= turn_deg     # (B,)
            min_fde, avg_fde = fde.min(dim=0).values, fde.mean(dim=0)
            window = {"minADE": ade.min(dim=0).values, "minFDE": min_fde,          # each (B,)
                      "avgADE": ade.mean(dim=0),       "avgFDE": avg_fde,
                      "minFDE_turn": min_fde[turning], "avgFDE_turn": avg_fde[turning]}
            for k, v in window.items():
                totals[k] += v.sum().item()
                per_window[k].append(v.cpu())
            n_windows += obs.shape[0]
            n_turn += turning.sum().item()
            print(f"  batch {b + 1}/{len(test_loader)} | running minFDE "
                  f"{totals['minFDE'] / n_windows:.1f}m", end="\r", flush=True)

    print()
    results = {k: v / (max(n_turn, 1) if k.endswith("_turn") else n_windows)
               for k, v in totals.items()}
    # spread over test windows: standard deviation, plus best- and worst-case tails
    for k, chunks in per_window.items():
        x = torch.cat(chunks).double().numpy()
        results[f"{k}_std"] = float(x.std(ddof=1)) if x.size > 1 else 0.0
        if k in ("minADE", "minFDE"):
            p1, p99 = np.percentile(x, [1, 99])
            results[f"{k}_p1"], results[f"{k}_p99"] = float(p1), float(p99)
    return results, n_windows, n_turn


def pick_device(name):
    """auto → CUDA if available, else Apple MPS, else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    """Parse args and evaluate every folder."""
    parser = argparse.ArgumentParser(description="Test-set ADE/FDE for finished checkpoints")
    parser.add_argument("folders", nargs="*", help="run folders (default: every model in finished_ckpt/)")
    parser.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    parser.add_argument("--ckpt", default="best.pt", help="best.pt or last.pt")
    parser.add_argument("--n_samples", type=int, default=20, help="K futures sampled per window")
    parser.add_argument("--n_steps", type=int, default=20,
                        help="Euler steps (training used 20; progressive students use their own)")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--chunk", type=int, default=256,
                        help="trajectories per model call while sampling (bigger can be faster on a GPU with "
                             "spare capacity; halves automatically on out-of-memory; results don't change)")
    parser.add_argument("--max_batches", type=int, default=None, help="limit for a quick check")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--turn_deg", type=float, default=45.0,
                        help="windows turning at least this much count for the *_turn metrics")
    parser.add_argument("--out", default=None,
                        help="also save the results to this JSON file, rewritten after every model; "
                             "re-running with the same --out skips the models already in it (resume)")
    parser.add_argument("--device", default="auto", help="auto (CUDA, else MPS, else CPU), cuda, mps or cpu")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None,
                        help="sample in half precision: less memory, faster on GPU, slightly different "
                             "numbers. Default: on for models whose config sets eval_amp (on CUDA), else off (fp32)")
    args = parser.parse_args()

    folders = [f if Path(f).is_absolute() or Path(f).exists() else ROOT / f
               for f in args.folders] or find_run_folders(args.ckpt)
    missing = [str(f) for f in folders if not Path(f).is_dir()]
    if missing:
        sys.exit("Folder(s) not found: " + ", ".join(missing))
    # a parent folder holding several checkpoints (e.g. every progressive round) → one entry each
    folders = [run for f in folders for run in (find_run_folders(args.ckpt, f) or [f])]

    device = pick_device(args.device)
    print(f"Device: {device}")
    ds = nc.Dataset(args.nc_path, "r")
    feat_mean = np.array(ds.feature_mean)
    feat_std  = np.array(ds.feature_std)
    ds.close()

    # --out is rewritten after every model, so a job cut off by its time limit keeps what it
    # finished; running again with the same --out skips those models (same settings only)
    settings = {k: getattr(args, k) for k in ("ckpt", "n_samples", "n_steps", "max_batches",
                                              "turn_deg", "nc_path")}
    all_results, done, n, n_turn = {}, {}, None, None
    out = Path(args.out) if args.out else None
    if out is not None and out.exists():
        prev = json.loads(out.read_text())
        if prev.get("settings") != settings:
            sys.exit(f"{out} was made with other settings ({prev.get('settings')}); "
                     f"use another --out, or delete it to start over")
        all_results, done = prev["results_m"], prev.get("folders", {})
        n, n_turn = prev.get("n_windows"), prev.get("n_turning")
        print(f"Resuming {out}: {len(all_results)} model(s) already done")

    def save():
        payload = {"settings": settings, "n_windows": n, "n_turning": n_turn,
                   "results_m": all_results, "folders": done}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(out)                       # never leaves a half-written file

    test_loaders = {}   # one per training seed; the seed decides the aircraft-level split
    for folder in folders:
        key = str(Path(folder).resolve().relative_to(ROOT)) if Path(folder).resolve().is_relative_to(ROOT) \
              else str(Path(folder).resolve())
        if key in done.values():
            print(f"\n=== {folder} === already in {out}, skipping")
            continue
        print(f"\n=== {folder} ===")
        model, seed, ckpt_steps = load_model(folder, args.ckpt, device)
        if seed not in test_loaders:
            # same seed as training → same split, so these aircraft were never trained on
            _, _, test_loaders[seed] = get_dataloaders(args.nc_path, batch_size=args.batch_size,
                                                       seed=seed, num_workers=args.num_workers)

        torch.manual_seed(0)   # same sampling noise for every model → comparable numbers
        results, n, n_turn = evaluate(model, test_loaders[seed], feat_mean, feat_std, device,
                                      args.n_samples, ckpt_steps or args.n_steps,
                                      args.max_batches, args.turn_deg, args.chunk,
                                      model.default_amp if args.amp is None else args.amp)
        name = model_name(folder, ckpt_steps)
        all_results[name], done[name] = results, key
        for metric, value in results.items():
            print(f"  {metric}: {value:8.1f} m")
        if out is not None:
            save()
            print(f"  saved to {out}")

    if not all_results:
        sys.exit("No models evaluated")

    # side-by-side summary
    print(f"\nTest set: {n or 0:,} windows ({n_turn or 0:,} turning >= {args.turn_deg:g}°) | K={args.n_samples} samples | {args.n_steps} Euler steps (progressive: own) | metres")
    names = list(dict.fromkeys(m for r in all_results.values() for m in r))   # older entries may lack *_std
    width = max(len(k) for k in all_results) + 2
    print("model".ljust(width) + "".join(f"{m:>13}" for m in names))
    for run, results in all_results.items():
        print(run.ljust(width) + "".join(f"{results[m]:13.1f}" if m in results else f"{'-':>13}"
                                         for m in names))

    if out is not None:
        print(f"\nSaved results to {out}")


if __name__ == "__main__":
    main()
