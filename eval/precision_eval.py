"""
Stage 6: post-training quantization (PTQ) of a finished checkpoint at several numeric precisions.

For each model folder given, evaluates the same checkpoint at:
    fp32   reference (as trained)
    fp16   weights float16, forward under fp16 autocast      real low-precision run (+ latency)
    bf16   weights bfloat16, forward under bf16 autocast     real low-precision run (+ latency)
    fp8    weights → float8 e4m3, per-output-channel scale   simulated (fake-quant)
    int8   weights → int8, symmetric, per-output-channel     simulated (fake-quant)
    int4   weights → int4, symmetric, per-group (64 inputs)  simulated (fake-quant)
fp8 / int8 / int4 are simulated: weights are rounded to the low-precision grid and turned back
into float32, so accuracy is exactly that of the quantized weights, but compute stays fp32 and
latency is not measured (it would just be the fp32 latency). Model size is reported for all.

Which weights are quantized (fp8 / int8 / int4): every 2-D weight matrix — nn.Linear, the
attention in/out projections, GRU weights — except embedding tables (pos_emb). Biases and
LayerNorms stay fp32. With --scope mixed (or both) a second variant <prec>_mixed also keeps the
conditioning / input / output layers (adaLN, trel_mlp, tflow_mlp, input_proj, output_head) in
fp32, since errors there shift every block. --act_quant adds <prec>_wa variants (W8A8 / W4A4)
that also quantize activations (dynamic, per token) at the input of every quantized weight's
matmul: nn.Linear, the attention QKV / output projections and the GRU input / recurrent
projections (eval/act_quant.py). Attention scores, softmax, LayerNorm and residuals stay fp32.
--half adds <variant>_fp16 for each of those: the same rounding, with every weight and activation
that is NOT int8/int4 (incl. the sensitive layers of _mixed) in fp16 under autocast, as deployed:
    int8_fp16           W8A16 (weight-only int8, fp16 compute)
    int8_mixed_wa_fp16  W8A8, adaLN / time MLPs / input / output layers in fp16
--act_precs sets the activation precision separately (default: the weights'): with
--precisions int4 --act_precs int8 the variants are int4[_mixed]_a8[_fp16] = W4A8.

Output: results/eval/stage_6_precision/<model name>.json, rewritten after every precision. Re-running
with the same settings skips precisions already in it (resumes a job cut off by its time limit).

Usage (from the repo root; on Savio use savio/stage6_precision.sh):
    python eval/precision_eval.py finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_04
    python eval/precision_eval.py finished_ckpt/alpha/distill_4_256_a0.5 --n_steps 20
    python eval/precision_eval.py <folder> --precisions fp32 int8 int4 --scope both --act_quant
    python eval/precision_eval.py <folder> --max_batches 2 --lat_n_calls 20 --device cpu   # quick check
A progressive run folder holds one model per round; pass the round you want (.../model/steps_04),
or the run folder to do every round (one JSON each). Progressive rounds use their own step count.
"""
import argparse
import json
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from DataLoaders.ADSBdataset import get_dataloaders
from evaluate import load_model, model_name, find_run_folders, pick_device, evaluate
from latency import real_windows, time_model, summarize

PRECISIONS = ["fp32", "fp16", "bf16", "fp8", "int8", "int4"]
CAST       = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
BITS       = {"fp32": 32, "fp16": 16, "bf16": 16, "fp8": 8, "int8": 8, "int4": 4}
SENSITIVE  = ("adaLN", "trel_mlp", "tflow_mlp", "input_proj", "output_head")
FP8_MAX    = 448.0                                # largest float8 e4m3 value
ACT_FLAGS  = {"a8": "int8", "a4": "int4"}         # variant flag → activation precision (W4A8 = int4_a8)


# ---------------------------------------------------------------------------
# Quantizers: return the dequantized (float32) tensor, i.e. what the low-precision value means
# ---------------------------------------------------------------------------
def _absmax(x, dim):
    return x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-12)


def fake_quant(w, prec, group_size=64):
    """Weight matrix (out, in) → dequantized float32 copy at `prec`. Scales are per output row
    (per group of `group_size` inputs for int4)."""
    w = w.detach().float()
    if prec == "int8":
        s = _absmax(w, 1) / 127
        return (w / s).round().clamp(-127, 127) * s
    if prec == "int4":
        out, inp = w.shape
        g = group_size if group_size and inp % group_size == 0 else inp
        wg = w.reshape(out, inp // g, g)
        s = _absmax(wg, 2) / 7
        return ((wg / s).round().clamp(-7, 7) * s).reshape(out, inp)
    if prec == "fp8":
        if not hasattr(torch, "float8_e4m3fn"):
            sys.exit("fp8 needs PyTorch >= 2.1 (torch.float8_e4m3fn)")
        s = _absmax(w, 1) / FP8_MAX
        return (w / s).to(torch.float8_e4m3fn).float() * s
    raise ValueError(prec)


def fake_quant_act(x, prec):
    """Dynamic per-token activation quantization (last dim = features)."""
    if prec == "int8":
        s = _absmax(x, -1) / 127
        return (x / s).round().clamp(-127, 127) * s
    if prec == "int4":
        s = _absmax(x, -1) / 7
        return (x / s).round().clamp(-7, 7) * s
    if prec == "fp8":
        s = _absmax(x, -1) / FP8_MAX
        return (x / s).to(torch.float8_e4m3fn).to(x.dtype) * s
    raise ValueError(prec)


def quant_targets(model, keep_sensitive):
    """Names of the 2-D weight parameters to quantize (skips embedding tables, and LoRA adapters,
    which stay full precision: a LoRA model's int8 = int8 base + fp32 LoRA)."""
    embeds = {n for n, m in model.named_modules() if isinstance(m, nn.Embedding)}
    names = []
    for n, p in model.named_parameters():
        owner = n.rsplit(".", 1)[0] if "." in n else ""
        if p.ndim != 2 or "weight" not in n.rsplit(".", 1)[-1] or owner in embeds or ".lora." in n:
            continue
        if keep_sensitive and any(k in n.split(".") for k in SENSITIVE):
            continue
        names.append(n)
    return names


class CastModel(nn.Module):
    """Runs the model in `dtype` (fp16 / bf16): weights stored in `dtype`, and the forward pass
    under autocast, so matmuls / attention / GRU run in `dtype` while LayerNorm, softmax and
    the time embeddings stay fp32 (standard half-precision inference; a bare .half() breaks on
    the fp32 tensors the model builds internally). The velocity comes back as float32, so the
    Euler update itself stays fp32."""

    def __init__(self, model, dtype):
        super().__init__()
        self.model, self.dtype = model.to(dtype), dtype

    def forward(self, *args, **kwargs):
        dev = next(a for a in args if torch.is_tensor(a)).device.type
        with torch.autocast(device_type=dev, dtype=self.dtype):
            return self.model(*args, **kwargs).float()


class Autocast(nn.Module):
    """Training-time 16-bit activations: the forward under fp16 autocast, the weights NOT cast (fp32
    master weights keep their gradients), the velocity back as fp32. Used by --half in
    training/train_qat.py and train_lora.py so W8A16 / W4A16 models train in the precision they run in."""

    def __init__(self, model, dtype=torch.float16):
        super().__init__()
        self.model, self.dtype = model, dtype

    def forward(self, *args, **kwargs):
        dev = next(a for a in args if torch.is_tensor(a)).device.type
        if dev != "cuda":                       # CPU fp16 autocast is unsupported/slow: smoke tests only
            return self.model(*args, **kwargs)
        with torch.autocast(device_type=dev, dtype=self.dtype):
            return self.model(*args, **kwargs).float()


def build_variant(model, variant, group_size):
    """(model to run, info dict). The base model is copied, never changed in place."""
    prec, flags = variant.split("_", 1) if "_" in variant else (variant, "")
    flags = set(flags.split("_")) - {""}
    total = sum(p.numel() for p in model.parameters())
    if prec in CAST:
        m = CastModel(_copy(model), CAST[prec]) if prec != "fp32" else model
        return m, {"precision": prec, "simulated": False, "quantized_fraction": 1.0 if prec != "fp32" else 0.0,
                   "size_mb": total * BITS[prec] / 8 / 2**20}

    m = _copy(model)
    targets = quant_targets(m, keep_sensitive="mixed" in flags)
    params = dict(m.named_parameters())
    n_q, scale_bytes = 0, 0
    with torch.no_grad():
        for n in targets:
            p = params[n]
            p.copy_(fake_quant(p, prec, group_size).to(p.dtype))
            n_q += p.numel()
            groups = (p.shape[1] // group_size if prec == "int4" and group_size and p.shape[1] % group_size == 0 else 1)
            scale_bytes += p.shape[0] * groups * 2          # fp16 scales
    hooks = 0
    act_prec = prec if "wa" in flags else next((ACT_FLAGS[f] for f in flags if f in ACT_FLAGS), None)
    if act_prec:
        import act_quant
        counts = act_quant.install(m, targets)      # nn.Linear, attention projections and GRU
        act_quant.set_prec(m, act_prec)
        hooks = sum(counts.values())
    half = "fp16" in flags
    if half:       # everything not quantized (incl. the sensitive layers with mixed) runs in fp16
        m = CastModel(m, torch.float16)
    size = (n_q * BITS[prec] / 8 + scale_bytes + (total - n_q) * (2 if half else 4)) / 2**20
    rest = "fp16" if half else "fp32"
    return m, {"precision": prec, "simulated": True, "scope": "mixed" if "mixed" in flags else "all",
               "rest": rest,
               "activations": f"{act_prec}, dynamic per-token at every quantized weight's matmul input "
                              "(nn.Linear, attention in/out projections, GRU ih/hh)" if act_prec else rest,
               "quantized_tensors": len(targets), "act_quant_layers": hooks,
               "quantized_fraction": n_q / total, "size_mb": size,
               "int4_group_size": group_size if prec == "int4" else None}


def _copy(model):
    import copy
    c = copy.deepcopy(model)
    c.eval()
    return c


def variants(args):
    out = []
    for p in args.precisions:
        if p in CAST:
            out.append(p)
            continue
        for scope in (["all", "mixed"] if args.scope == "both" else [args.scope]):
            base = p if scope == "all" else f"{p}_mixed"
            acts = []
            if args.act_quant:     # _wa: activations at the weights' precision; _a8 / _a4: at int8 / int4
                for ap in args.act_precs or [p]:
                    tag = "wa" if ap == p else next(f for f, q in ACT_FLAGS.items() if q == ap)
                    acts.append(f"{base}_{tag}")
            for v in [base] + acts:
                if not getattr(args, "half_only", False):
                    out.append(v)
                if args.half or getattr(args, "half_only", False):
                    out.append(f"{v}_fp16")
    return out


def main():
    p = argparse.ArgumentParser(description="Stage 6: post-training quantization at several precisions")
    p.add_argument("folders", nargs="+", help="model folder(s): a run folder, or one progressive round (…/model/steps_04)")
    p.add_argument("--precisions", nargs="+", default=PRECISIONS, choices=PRECISIONS)
    p.add_argument("--scope", choices=("all", "mixed", "both"), default="all",
                   help="fp8/int8/int4: quantize every weight matrix (all), keep conditioning/input/output "
                        "layers fp32 (mixed), or both")
    p.add_argument("--act_quant", action="store_true", help="also run <prec>_wa: activations quantized too")
    p.add_argument("--act_precs", nargs="+", choices=list(ACT_FLAGS.values()), default=None,
                   help="--act_quant: activation precision(s) (default: each weight precision, <prec>_wa); "
                        "e.g. --precisions int4 --act_precs int8 → int4_a8 = W4A8")
    p.add_argument("--half", action="store_true",
                   help="also run <variant>_fp16: the same quantization with everything else in fp16 "
                        "(int8_fp16 = W8A16; int8_mixed_wa_fp16 = W8A8 with 16-bit sensitive layers)")
    p.add_argument("--half_only", action="store_true",
                   help="like --half but ONLY the _fp16 rows of quantized precisions (int8 → int8_fp16 = W8A16, "
                        "int4 → int4_fp16 = W4A16; no fp32-activation int8 / int4 rows); fp32 / fp16 / bf16 unchanged")
    p.add_argument("--group_size", type=int, default=64, help="int4 weights: inputs per scale")
    p.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--n_steps", type=int, default=20, help="Euler steps (progressive rounds use their own)")
    p.add_argument("--device", default="auto")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--out_dir", default=str(ROOT / "results" / "eval" / "stage_6_precision"))
    p.add_argument("--redo", nargs="+", default=[], metavar="VARIANT", help="variants to evaluate again")
    p.add_argument("--n_samples", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_batches", type=int, default=None)
    p.add_argument("--turn_deg", type=float, default=45.0)
    p.add_argument("--no_latency", action="store_true", help="skip latency (fp32/fp16/bf16)")
    p.add_argument("--lat_n_calls", type=int, default=1000)
    p.add_argument("--lat_batch_size", type=int, default=64)
    p.add_argument("--lat_n_samples", type=int, default=1)
    p.add_argument("--lat_n_warmup", type=int, default=50)
    args = p.parse_args()

    folders = [Path(f) if Path(f).is_absolute() or Path(f).exists() else ROOT / f for f in args.folders]
    missing = [str(f) for f in folders if not f.is_dir()]
    if missing:
        sys.exit("Folder(s) not found: " + ", ".join(missing))
    folders = [run for f in folders for run in (find_run_folders(args.ckpt, f) or [f])]

    device = pick_device(args.device)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    ds = nc.Dataset(args.nc_path, "r")
    feat_mean, feat_std = np.array(ds.feature_mean), np.array(ds.feature_std)
    ds.close()
    todo = variants(args)
    print(f"Device: {gpu} | variants: {', '.join(todo)}")

    settings = {"ckpt": args.ckpt, "nc_path": args.nc_path, "device": gpu, "group_size": args.group_size,
                "accuracy": {k: getattr(args, k) for k in ("n_samples", "max_batches", "turn_deg")},
                "latency": None if args.no_latency else
                {"n_calls": args.lat_n_calls, "batch_size": args.lat_batch_size,
                 "n_samples": args.lat_n_samples, "n_warmup": args.lat_n_warmup}}
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        settings["bf16_native"] = torch.cuda.get_device_capability(device) >= (8, 0)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_loaders, pools = {}, {}
    for folder in folders:
        print(f"\n=== {folder} ===")
        model, seed, ckpt_steps = load_model(folder, args.ckpt, device)
        name = model_name(folder, ckpt_steps)
        n_steps = ckpt_steps or args.n_steps
        out = out_dir / f"{name}.json"
        res = Path(folder).resolve()
        state = {"model": name, "folder": str(res.relative_to(ROOT)) if res.is_relative_to(ROOT) else str(res),
                 "settings": settings, "steps": n_steps,
                 "params": sum(p.numel() for p in model.parameters()),
                 "n_windows": None, "n_turning": None, "results": {}}
        if out.exists():
            prev = json.loads(out.read_text())
            if prev.get("settings") != settings or prev.get("steps") != n_steps:
                sys.exit(f"{out} was made with other settings; delete it or pass --out_dir")
            state = prev
            print(f"Resuming {out}: done {', '.join(state['results']) or 'nothing'}")
        for v in args.redo:
            state["results"].pop(v, None)

        def save():
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_text(json.dumps(state, indent=2))
            tmp.replace(out)

        if seed not in test_loaders:
            _, _, test_loaders[seed] = get_dataloaders(args.nc_path, batch_size=args.batch_size,
                                                       seed=seed, num_workers=args.num_workers)
        for v in todo:
            entry = state["results"].get(v, {})
            want_lat = not args.no_latency and v in CAST
            if "accuracy" in entry and ("latency" in entry or not want_lat):
                print(f"[{v}] already done")
                continue
            m, info = build_variant(model, v, args.group_size)
            entry.update(info)
            state["results"][v] = entry
            if "accuracy" not in entry:
                print(f"[{v}] accuracy ({n_steps} steps, K={args.n_samples}) | "
                      f"{info['quantized_fraction']:.0%} of params low-precision | {info['size_mb']:.2f} MB")
                torch.manual_seed(0)       # same noise for every variant → differences are precision only
                acc, state["n_windows"], state["n_turning"] = evaluate(
                    m, test_loaders[seed], feat_mean, feat_std, device, args.n_samples, n_steps,
                    args.max_batches, args.turn_deg, args.chunk, False)
                entry["accuracy"] = acc
                save()
                print("  " + " | ".join(f"{k} {acc[k]:.1f}" for k in
                                        ("minADE", "minFDE", "avgFDE", "minFDE_turn", "avgFDE_turn")))
            if want_lat and "latency" not in entry:
                if seed not in pools:
                    pools[seed] = real_windows(args.nc_path, seed, args.lat_n_calls * args.lat_batch_size, device)
                print(f"[{v}] latency")
                torch.manual_seed(0)
                times = time_model(m, *pools[seed], device, args.lat_batch_size, args.lat_n_calls,
                                   args.lat_n_samples, n_steps, args.lat_n_warmup, False)
                entry["latency"] = {k: float(x) for k, x in summarize(times, args.lat_batch_size).items()}
                save()
                print(f"  {entry['latency']['ms_per_window']:.3f} ms/window")
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # summary, relative to fp32
        ref = state["results"].get("fp32", {}).get("accuracy", {})
        print(f"\n{name} | {n_steps} steps | {state['n_windows'] or 0:,} test windows | metres (Δ vs fp32)")
        print(f"{'variant':<16}{'MB':>8}" + "".join(f"{c:>20}" for c in ("minFDE", "avgFDE", "minFDE_turn"))
              + f"{'ms/window':>12}")
        for v, r in state["results"].items():
            a = r.get("accuracy", {})
            cells = "".join(
                f"{a[c]:10.1f} ({(a[c] / ref[c] - 1) * 100:+5.1f}%)" if c in a and c in ref else "-".rjust(20)
                for c in ("minFDE", "avgFDE", "minFDE_turn"))
            lat = r.get("latency", {}).get("ms_per_window")
            lat_txt = f"{lat:12.3f}" if lat else "-".rjust(12)
            print(f"{v:<16}{r.get('size_mb', 0):8.2f}{cells}{lat_txt}")
        print(f"Saved {out}")
        del model


if __name__ == "__main__":
    main()
