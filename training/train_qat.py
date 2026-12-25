"""
Quantization-aware training (QAT) of a finished model (pipeline stage 6b): fine-tunes it so its
weights survive rounding to int8 / int4, then eval/precision_eval.py scores it like any PTQ model.

The quantizer is eval/precision_eval.py's fake_quant (int8: symmetric per output row; int4:
symmetric per group of --group_size inputs; fp8: e4m3 per row), applied to the same weights
(quant_targets: every 2-D weight matrix except embedding tables; --scope mixed also keeps the
conditioning / input / output layers fp32). During training every forward pass uses the
quantized weights, and the gradient passes straight through the rounding (STE):

    w_q = w + (fake_quant(w) - w).detach()        forward sees w_q, backward updates w

Loss (--target), on the model's own Euler grid t ∈ {0, 1/N, ..., (N-1)/N}, N = its step count:
    self      (default) match the frozen fp32 copy of the same model:
                  L = weighted_mse(q_model(obs, x_t, t, t_rel), fp32_model(obs, x_t, t, t_rel))
              i.e. QAT recovers the fp32 model's behaviour; it cannot beat it.
    two_step  re-run the progressive-distillation objective with the quantized student:
                  L = weighted_mse(q_model(...), two-step target of --teacher at 2N steps)
              (--teacher = the previous progressive round, e.g. .../model/steps_08)

Output: <output_dir>/{best.pt, last.pt, metrics.csv, student_config.json, done}. The checkpoint
holds the float "latent" weights (EMA) and the step count; precision_eval.py's int8 / int4 variant
quantizes them exactly as training did, so evaluate with the SAME precision / --group_size / --scope:

    python eval/precision_eval.py <output_dir> --precisions fp32 int8          # after --prec int8
    python eval/precision_eval.py <output_dir> --precisions fp32 int4          # after --prec int4
(the fp32 row of a QAT model is its un-rounded latent weights; compare QAT int8 against the
original model's fp32 / PTQ int8 in results/eval/stage_6_precision/<original>.json.)

Usage (from the repo root; on Savio use savio/stage6_qat.sh):
    python training/train_qat.py --nc_path <nc> --prec int8 \
        --base finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_04
    python training/train_qat.py ... --prec int4 --group_size 64 --epochs 10
    python training/train_qat.py ... --prec int8 --act_quant      # W8A8 → finished_ckpt/6_qat/w8a8/
    python training/train_qat.py ... --prec int4 --act_quant --act_prec int8 --scope mixed   # W4A8 → 6_qat/w4a8/
Resubmitting with the same output dir resumes from last.pt.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from DataLoaders.ADSBdataset import get_dataloaders
from models.registry import build_model
from models.cfm import forward_cfm
from eval.evaluate import load_checkpoint
from eval.precision_eval import Autocast, fake_quant, quant_targets
from eval import act_quant
from training.loss_weighting import turn_weights, feature_weights, feature_stats, TURN_MODES
from training.train_distill import EMA, set_seed, weighted_mse
from training.train_stepwise import (
    load_model_spec, run_label, sample_grid_time, two_step_target, validate_fde, append_metrics,
)

METRIC_FIELDS = ["epoch", "lr", "epoch_time_s", "train_loss", "val_loss", "val_minfde"]


class QATModel(nn.Module):
    """Runs `model` with its target weights fake-quantized, gradients straight through (STE).
    With act_quant=True the inputs of those weights' matmuls are fake-quantized too (W8A8 / W4A4,
    eval/act_quant.py), switched on only for this call, so the same model run directly (e.g. as
    the fp32 target) is unaffected. The wrapped model's state_dict is unchanged."""

    def __init__(self, model, targets, prec, group_size, act_prec=None):
        super().__init__()
        self.model, self.targets, self.prec, self.group_size = model, targets, prec, group_size
        self.act_prec = act_prec                     # None: weights only; int8 / int4 / fp8: activations too
        self.aq_counts = act_quant_install(model, targets) if act_prec else None

    def forward(self, *args, **kwargs):
        params = dict(self.model.named_parameters())
        q = {}
        for n in self.targets:
            w = params[n]
            q[n] = w + (fake_quant(w, self.prec, self.group_size).to(w.dtype) - w).detach()
        if not self.act_prec:
            return torch.func.functional_call(self.model, q, args, kwargs)
        act_quant.set_prec(self.model, self.act_prec)
        try:
            return torch.func.functional_call(self.model, q, args, kwargs)
        finally:
            act_quant.set_prec(self.model, None)


def act_quant_install(model, targets):
    return act_quant.install(model, targets)


def wa_tag(prec, act_prec=None):
    """Folder / name tag of a weight + activation run: w<weight bits>a<activation bits>, e.g. int8 → w8a8,
    int4 → w4a4, int4 weights + int8 activations → w4a8; fp8 in either adds an fp8 suffix."""
    act_prec = act_prec or prec
    bits = {"int8": 8, "int4": 4, "fp8": 8}
    return f"w{bits[prec]}a{bits[act_prec]}" + ("fp8" if "fp8" in (prec, act_prec) else "")


def run_tag(args):
    """Folder / name tag: w8a8 / w4a8 / ... with --act_quant, w8a16 / w4a16 with --half (weight-only
    quantization, everything else in fp16), None for the plain weight-only runs (fp32 activations)."""
    if args.act_quant:
        return wa_tag(args.prec, args.act_prec)
    if args.half:
        return f"w{ {'int8': 8, 'int4': 4, 'fp8': 8}[args.prec] }a16" + ("fp8" if args.prec == "fp8" else "")
    return None


def make_target_fn(args, base_model, device):
    """(obs, x_t, t, t_rel) → target velocity, from a frozen model (no grad)."""
    if args.target == "self":
        ref = base_model                                     # frozen fp32 copy of the start point
        return lambda obs, x_t, t, t_rel: ref(obs, x_t, t, t_rel), "fp32 self"
    if not args.teacher:
        sys.exit("--target two_step needs --teacher (the previous progressive round, e.g. .../steps_08)")
    teacher, _, teacher_ckpt = load_model_spec(args.teacher, None, args.ckpt_name, device)
    dt = 0.5 / args.n_steps
    return (lambda obs, x_t, t, t_rel: two_step_target(teacher, obs, x_t, t, t_rel, dt),
            f"two-step {teacher_ckpt}")


def val_loss(q_model, target_fn, val_loader, device, seed, n_steps, max_batches=20):
    q_model.eval()
    torch.manual_seed(seed)
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in val_loader:
            if n >= max_batches:
                break
            obs, fut, t_rel = (batch[k].to(device) for k in ("obs", "fut", "t_rel"))
            t = sample_grid_time(obs.shape[0], n_steps, device)
            x_t, _, _ = forward_cfm(fut, t)
            total += weighted_mse(q_model(obs, x_t, t, t_rel), target_fn(obs, x_t, t, t_rel)).item()
            n += 1
    return total / n


def main(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("Base:", end=" ")
    base_model, cfg, base_ckpt_path = load_model_spec(args.base, None, args.ckpt_name, device)
    base_ckpt, _ = load_checkpoint(base_ckpt_path.parent, base_ckpt_path.name, "cpu")
    args.n_steps = args.n_steps or base_ckpt.get("n_steps")
    if not args.n_steps:
        sys.exit("The base checkpoint stores no step count: pass --n_steps")
    split_seed = base_ckpt.get("train_config", {}).get("split_seed", 42)
    del base_ckpt

    label = run_label(str(base_ckpt_path.parent.parent) if base_ckpt_path.parent.name.startswith("steps_")
                      else args.base)
    scope_tag = "" if args.scope == "all" else "_mixed"
    tag = run_tag(args)
    if tag:                # weight + activation / 16-bit runs live in their own folder: 6_qat/w8a8/, 6_qat/w8a16/
        default_out = ROOT / "finished_ckpt" / "6_qat" / tag / f"qat_{tag}{scope_tag}_{label}" / "model"
    else:
        default_out = ROOT / "finished_ckpt" / "6_qat" / f"qat_{args.prec}{scope_tag}_{label}" / "model"
    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "student_config.json").write_text(json.dumps(cfg, indent=2))
    metrics_path, last_ckpt = out_dir / "metrics.csv", out_dir / "last.pt"
    if (out_dir / "done").exists():
        print(f"Already done (best quantized minFDE {(out_dir / 'done').read_text().strip()}m): {out_dir}")
        return

    num_workers = args.num_workers if args.num_workers is not None else int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    train_loader, val_loader, _ = get_dataloaders(args.nc_path, batch_size=args.batch_size, seed=split_seed,
                                                  subset=args.subset, num_workers=num_workers)
    import netCDF4 as nc
    ds = nc.Dataset(args.nc_path, "r")
    feat_std = np.array(ds.feature_std)
    ds.close()

    model = build_model(cfg).to(device)
    model.load_state_dict(base_model.state_dict())
    targets = quant_targets(model, keep_sensitive=args.scope == "mixed")
    n_q = sum(dict(model.named_parameters())[n].numel() for n in targets)
    print(f"QAT {args.prec}{' weights + ' + args.act_prec + ' activations (' + wa_tag(args.prec, args.act_prec) + ')' if args.act_quant else ' weights'} "
          f"({args.scope}{f', group {args.group_size}' if args.prec == 'int4' else ''}) | "
          f"{len(targets)} weight tensors, {n_q / sum(p.numel() for p in model.parameters()):.1%} of params | "
          f"{args.n_steps} Euler steps | split seed {split_seed} → {out_dir}")

    ema = EMA(model, decay=args.ema_decay)
    act_prec = args.act_prec if args.act_quant else None
    q_model, q_ema = (QATModel(m, targets, args.prec, args.group_size, act_prec) for m in (model, ema.shadow))
    half = (lambda m: Autocast(m)) if args.half else (lambda m: m)    # --half: forward in fp16 (W·A16)
    q_model, q_ema = half(q_model), half(q_ema)
    if args.half:
        print("16-bit activations: the quantized model's forward runs under fp16 autocast "
              "(fp32 master weights, loss scaling)")
    if args.act_quant:
        print(f"Activation quantization on (per-token, STE) at modules: {q_model.aq_counts}")
    target_fn, target_desc = make_target_fn(args, base_model, device)
    print(f"Target: {target_desc}")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # --half: loss scaling keeps the fp16 activation gradients from underflowing
    scaler = torch.amp.GradScaler("cuda", enabled=args.half and device.type == "cuda")
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 1), eta_min=args.lr * args.min_lr_frac)
    feat_mean_t, feat_std_t = feature_stats(train_loader, device)

    start_epoch, global_step, best_fde = 0, 0, float("inf")
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        ema.shadow.load_state_dict(ck["ema_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scheduler.load_state_dict(ck["scheduler_state"])
        if ck.get("scaler_state"):
            scaler.load_state_dict(ck["scaler_state"])
        start_epoch, global_step, best_fde = ck["epoch"] + 1, ck["global_step"], ck["best_fde"]
        print(f"Resumed at epoch {start_epoch}")

    # References: the fp32 model, and the same model quantized without training (= PTQ)
    fp32_fde = validate_fde(base_model, val_loader, device, feat_std, args.seed, args.n_steps)
    ptq_fde = validate_fde(half(QATModel(base_model, targets, args.prec, args.group_size, act_prec)),
                           val_loader, device, feat_std, args.seed, args.n_steps)
    print(f"val minFDE@5 ({args.n_steps} steps): fp32 {fp32_fde:.1f}m | {args.prec} PTQ (no training) "
          f"{ptq_fde:.1f}m", flush=True)

    run_info = {"base_ckpt": str(base_ckpt_path), "split_seed": split_seed, "targets": targets,
                "fp32_val_fde": fp32_fde, "ptq_val_fde": ptq_fde}
    for epoch in range(start_epoch, args.epochs):
        torch.manual_seed(args.seed + 31 * epoch)
        epoch_start, epoch_lr = time.time(), optimizer.param_groups[0]["lr"]
        model.train()
        total, n_batches = 0.0, 0
        for batch in train_loader:
            obs, fut, t_rel = (batch[k].to(device) for k in ("obs", "fut", "t_rel"))
            t = sample_grid_time(obs.shape[0], args.n_steps, device)
            x_t, _, _ = forward_cfm(fut, t)
            with torch.no_grad():
                v_tgt = target_fn(obs, x_t, t, t_rel)
            sample_w = turn_weights(obs, fut, feat_mean_t, feat_std_t, args.turn_weight,
                                    mode=args.turn_mode, threshold_deg=args.turn_threshold)
            loss = weighted_mse(q_model(obs, x_t, t, t_rel), v_tgt, sample_w,
                                feat_w=feature_weights(args.z_weight, device=device))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            if global_step < args.warmup_steps:
                for pg in optimizer.param_groups:
                    pg["lr"] = args.lr * (global_step + 1) / args.warmup_steps
            ema.update(model)
            total += loss.item()
            n_batches += 1
            global_step += 1
            if args.log_every and n_batches % args.log_every == 0:
                print(f"    epoch {epoch + 1:03d} | batch {n_batches:,}/{len(train_loader):,} | "
                      f"loss {total / n_batches:.6f} | {n_batches / (time.time() - epoch_start):.1f} it/s",
                      flush=True)
        scheduler.step()

        vloss = val_loss(q_ema, target_fn, val_loader, device, args.seed, args.n_steps)
        vfde = validate_fde(q_ema, val_loader, device, feat_std, args.seed, args.n_steps)
        metrics = {"epoch": epoch + 1, "lr": f"{epoch_lr:.3e}", "train_loss": f"{total / n_batches:.6f}",
                   "val_loss": f"{vloss:.6f}", "val_minfde": f"{vfde:.1f}",
                   "epoch_time_s": f"{time.time() - epoch_start:.1f}"}
        append_metrics(metrics_path, metrics, METRIC_FIELDS)
        ck = {"epoch": epoch, "model_state": model.state_dict(), "ema_state": ema.shadow.state_dict(),
              "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
              "scaler_state": scaler.state_dict(), "global_step": global_step, "best_fde": best_fde,
              "val_fde": vfde, "n_steps": args.n_steps, "method": "qat",
              "qat": {"prec": args.prec, "scope": args.scope,
                      "group_size": args.group_size if args.prec == "int4" else None,
                      "act_quant": act_prec, "half": args.half},
              "student_config": cfg, "train_config": {**vars(args), **run_info}, "metrics": metrics}
        mark = ""
        if vfde < best_fde:
            best_fde = ck["best_fde"] = vfde
            torch.save(ck, out_dir / "best.pt")
            mark = "  ✓ best"
        torch.save(ck, last_ckpt)
        print(f"  [QAT {args.prec}] epoch {epoch + 1:03d} | train {metrics['train_loss']} | val {vloss:.6f} | "
              f"{args.prec} minFDE {vfde:.1f}m (fp32 {fp32_fde:.1f}m, PTQ {ptq_fde:.1f}m){mark}", flush=True)

    (out_dir / "done").write_text(f"{best_fde:.1f}\n")
    print(f"Done: best {args.prec} val minFDE {best_fde:.1f}m → {out_dir / 'best.pt'}")


def build_parser():
    p = argparse.ArgumentParser(description="Quantization-aware fine-tuning (int8 / int4 / fp8 weights)")
    p.add_argument("--nc_path", required=True)
    p.add_argument("--base", required=True, help="model to quantize: run folder, progressive round "
                                                 "(…/model/steps_04), shorthand (4_256) or .pt")
    p.add_argument("--prec", choices=("int8", "int4", "fp8"), required=True)
    p.add_argument("--group_size", type=int, default=64, help="int4: inputs per scale (match precision_eval)")
    p.add_argument("--act_quant", action="store_true",
                   help="also quantize activations (W8A8 for int8, W4A4 for int4): dynamic per-token "
                        "at every quantized matmul input, STE; output goes to finished_ckpt/6_qat/<w8a8|w4a4>/")
    p.add_argument("--act_prec", choices=("int8", "int4", "fp8"), default=None,
                   help="--act_quant: activation precision (default: --prec), e.g. --prec int4 --act_prec int8 = W4A8")
    p.add_argument("--half", action="store_true",
                   help="16-bit activations: train the quantized model under fp16 autocast (W8A16 / W4A16 "
                        "without --act_quant) → finished_ckpt/6_qat/<w8a16|w4a16>/qat_<tag>_<base>/model")
    p.add_argument("--scope", choices=("all", "mixed"), default="all",
                   help="all: every weight matrix; mixed: keep conditioning/input/output layers fp32")
    p.add_argument("--target", choices=("self", "two_step"), default="self",
                   help="self: match the fp32 model; two_step: progressive objective from --teacher")
    p.add_argument("--teacher", default=None, help="--target two_step: the 2N-step model (e.g. …/steps_08)")
    p.add_argument("--n_steps", type=int, default=None, help="Euler steps (default: stored in the base ckpt)")
    p.add_argument("--ckpt_name", default="best.pt")
    p.add_argument("--output_dir", default=None,
                   help="default: finished_ckpt/6_qat/qat_<prec>[_mixed]_<base>/model, or with --act_quant "
                        "finished_ckpt/6_qat/<w8a8|w4a4>/qat_<w8a8|w4a4>[_mixed]_<base>/model")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.0,
                   help="0 by default: decay drags latent weights across rounding boundaries")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--turn_weight", type=float, default=0.0)
    p.add_argument("--turn_mode", choices=TURN_MODES, default="continuous")
    p.add_argument("--turn_threshold", type=float, default=45.0)
    p.add_argument("--z_weight", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--subset", type=int, default=None, help="limit to N samples (quick test)")
    p.add_argument("--device", default="cuda")
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.act_prec = a.act_prec or a.prec
    main(a)
