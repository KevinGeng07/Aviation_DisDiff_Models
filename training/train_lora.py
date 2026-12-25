"""
LoRA fine-tuning on top of a frozen (optionally int8 / int4-rounded) base model — pipeline stage 7.

The model is models/Swi_DiT_LoRA.py: the base (SWI_DiT or GRU3, from a configs/LoRAs/*.json
template) with LoRA adapters on every SwiGLU. Typical use: the base is a QAT checkpoint, its
weights are rounded to int8 once at load (--base_quant int8) and stay frozen, and only the LoRA
trains, in fp32 or fp16 (--lora_dtype), i.e. QLoRA:

    y = int8_ffn(h) + scale · B(A(h))     A, B: fp32 master weights; fp16 → rounded to fp16 in forward

Loss, on the base's Euler grid t ∈ {0, 1/N, ..., (N-1)/N} (N = the base's step count):
    two_step  (default) progressive-distillation objective from --teacher at 2N steps
                  (= the previous progressive round, e.g. …/model/steps_08): the LoRA can recover the
                  rounding error AND close part of the gap to the 2N-step model
    match     match --teacher's velocity directly (--teacher = the fp32 N-step model): recovers the
                  rounding error only, cannot beat the fp32 model

Output: <output_dir>/{best.pt, last.pt, metrics.csv, student_config.json, done}. student_config.json
is the effective LoRA config, and the checkpoint holds the full state dict (rounded base + LoRA), so
    python eval/precision_eval.py <output_dir> --precisions fp32 --no_latency
scores exactly the deployed model: its "fp32" row = rounded base + LoRA in --lora_dtype.

Usage (from the repo root; on Savio use savio/stage7_lora.sh):
    python training/train_lora.py --nc_path <nc> --config configs/LoRAs/swi_dit_4L_256_lora_r16.json \
        --base finished_ckpt/6_qat/qat_int8_progressive_4_256_a0.5_e20/model --base_quant int8 \
        --lora_dtype fp16 --teacher finished_ckpt/5_stepwise_distillation/progressive_4_256_a0.5_e20/model/steps_08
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
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from DataLoaders.ADSBdataset import get_dataloaders
from models.cfm import forward_cfm
from models.Swi_DiT_LoRA import from_config
from eval.evaluate import load_checkpoint
from eval.precision_eval import Autocast
from training.loss_weighting import turn_weights, feature_weights, feature_stats, TURN_MODES
from training.train_distill import EMA, set_seed, weighted_mse
from training.train_stepwise import (
    load_model_spec, sample_grid_time, two_step_target, validate_fde, append_metrics,
)

METRIC_FIELDS = ["epoch", "lr", "epoch_time_s", "train_loss", "val_loss", "val_minfde"]


class LoRAEMA(EMA):
    """EMA of the LoRA weights only. Averaging the frozen base too would be a no-op in exact
    arithmetic, but d·w + (1-d)·w rounds, which would nudge the int8 base off its grid."""

    def update(self, model):
        with torch.no_grad():
            for s_param, param in zip(self.shadow.parameters(), model.parameters()):
                if param.requires_grad:
                    s_param.lerp_(param, 1 - self.decay)


def base_label(path):
    """finished_ckpt/6_qat/qat_int8_x/model → qat_int8_x; …/<run>/model/steps_04 → <run>_4step."""
    p = Path(path)
    p = p.parent if p.suffix == ".pt" else p
    if p.name.startswith("steps_"):
        return f"{p.parent.parent.name}_{int(p.name[6:])}step"
    return (p.parent if p.name == "model" else p).name.removeprefix("distill_")


def run_name(cfg, target="two_step"):
    """lora[_shared][_r<rank>a<alpha>]_<lora dtype>_<base>[_<prec>base][_<target>]  (rank/alpha tag
    only when not the default 16/32, target tag only when not two_step, so earlier runs keep their
    folder names)."""
    m, quant, base = cfg["model"], cfg.get("base_quant"), str(cfg["base_checkpoint"])
    r, a = m.get("lora_rank", 16), m.get("lora_alpha", 32)
    if m.get("lora_experts"):       # moelora_n<experts>_k<top k>_r<rank>_<dtype>_<base>[_<prec>base]
        return ("moelora" + ("_shared" if m.get("lora_shared") else "") + f"_n{m['lora_experts']}_k{m.get('lora_top_k', 2)}_r{r}"
                + ("" if a == 2 * r else f"a{a:g}")
                + f"_{m.get('lora_dtype', 'fp32')}_{base_label(base)}"
                + (f"_{quant}base" if quant and quant not in base else "")
                + ("" if target == "two_step" else f"_{target}"))
    return ("lora" + ("_shared" if m.get("lora_shared") else "")
            + ("" if (r, a) == (16, 32) else f"_r{r}a{a:g}")
            + f"_{m.get('lora_dtype', 'fp32')}_{base_label(base)}"
            + (f"_{quant}base" if quant and quant not in base else "")
            + ("" if target == "two_step" else f"_{target}"))


def resolve_config(args):
    """The configs/LoRAs template with the command-line overrides applied."""
    cfg = json.loads(Path(args.config).read_text())
    cfg["base_checkpoint"] = args.base or cfg["base_checkpoint"]
    if args.base_quant is not None:
        cfg["base_quant"] = None if args.base_quant == "none" else args.base_quant
    cfg["base_group_size"] = args.group_size
    if args.base_scope is not None:
        cfg["base_scope"] = args.base_scope
    if args.base_act_quant:
        if cfg.get("base_quant") not in ("int8", "int4", "fp8"):
            sys.exit("--base_act_quant needs --base_quant int8 / int4 / fp8")
        cfg["base_act_quant"] = args.base_act_prec or cfg["base_quant"]   # W4A8 base: int4 + --base_act_prec int8
    for k in ("lora_dtype", "lora_rank", "lora_alpha", "lora_experts", "lora_top_k"):
        if getattr(args, k) is not None:
            cfg["model"][k] = getattr(args, k)
    m = cfg["model"]
    if args.lora_rank is not None and args.lora_alpha is None:
        m["lora_alpha"] = 2 * m["lora_rank"]        # keep alpha / rank = 2 (the r16 / a32 default)
    return cfg


def size_report(model, cfg):
    """Deployed weight memory (MB): rounded base at its precision + LoRA at lora_dtype."""
    from eval.precision_eval import quant_targets
    bits = {"int8": 8, "int4": 4, "fp8": 8, None: 32}
    quant, gs = cfg.get("base_quant"), cfg.get("base_group_size", 64)
    params = dict(model.named_parameters())     # a shared adapter is counted once
    lora = sum(p.numel() for n, p in params.items() if ".lora." in n)
    lora_bytes = 2 if cfg["model"].get("lora_dtype", "fp32") in ("fp16", "bf16") else 4
    total = sum(p.numel() for p in params.values())
    if quant in ("fp16", "bf16"):
        return {"base_mb": (total - lora) * 2 / 2**20, "lora_mb": lora * lora_bytes / 2**20,
                "fp32_mb": total * 4 / 2**20}
    targets = set(quant_targets(model, keep_sensitive=cfg.get("base_scope") == "mixed")) if quant else set()
    q = sum(params[n].numel() for n in targets)
    scales = sum(params[n].shape[0] * (params[n].shape[1] // gs if quant == "int4" else 1) * 2 for n in targets)
    rest = total - q - lora
    return {"base_mb": (q * bits[quant] / 8 + scales + rest * 4) / 2**20,
            "lora_mb": lora * lora_bytes / 2**20,
            "fp32_mb": sum(p.numel() for p in params.values()) * 4 / 2**20}


def main(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    cfg = resolve_config(args)
    label = run_name(cfg, args.target)
    out_dir = Path(args.output_dir or ROOT / "finished_ckpt" / "7_lora" / label / "model")
    if args.print_out_dir:
        print(out_dir)
        return
    if not args.nc_path:
        sys.exit("--nc_path is required")
    lora_dtype = cfg["model"].get("lora_dtype", "fp32")
    quant = cfg.get("base_quant")

    base_path = Path(cfg["base_checkpoint"])
    base_path = base_path if base_path.is_absolute() else ROOT / base_path
    if base_path.is_file():
        base_ckpt = torch.load(base_path, map_location="cpu", weights_only=False)
    else:
        base_ckpt, base_path = load_checkpoint(base_path, cfg.get("base_ckpt_name", "best.pt"), "cpu")
    args.n_steps = args.n_steps or base_ckpt.get("n_steps")
    if not args.n_steps:
        sys.exit("The base checkpoint stores no step count: pass --n_steps")
    split_seed = base_ckpt.get("train_config", {}).get("split_seed", 42)
    base_qat = base_ckpt.get("qat") or {}
    del base_ckpt
    if base_qat and base_qat.get("prec") != quant:
        print(f"WARNING: the base was QAT-trained for {base_qat.get('prec')} but --base_quant is {quant}")
    if base_qat and (base_qat.get("act_quant") or None) != cfg.get("base_act_quant"):
        print(f"WARNING: the base was QAT-trained with activations {base_qat.get('act_quant') or 'fp32'} "
              f"but base_act_quant is {cfg.get('base_act_quant') or 'off'}")
    if base_qat and base_qat.get("scope", "all") != cfg.get("base_scope", "all"):
        print(f"WARNING: the base was QAT-trained with scope {base_qat.get('scope')} "
              f"but base_scope is {cfg.get('base_scope', 'all')}")
    elif not base_qat and quant in ("int8", "int4", "fp8"):
        print(f"NOTE: the base is not a QAT checkpoint, so its {quant} rounding is plain PTQ")

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg["name"] = label
    (out_dir / "student_config.json").write_text(json.dumps(cfg, indent=2))
    metrics_path, last_ckpt = out_dir / "metrics.csv", out_dir / "last.pt"
    if (out_dir / "done").exists():
        print(f"Already done (best val minFDE {(out_dir / 'done').read_text().strip()}m): {out_dir}")
        return

    model, _ = from_config(cfg, device)
    sizes = size_report(model, cfg)
    print(f"Weights: base {sizes['base_mb']:.2f} MB ({quant or 'fp32'}) + LoRA {sizes['lora_mb'] * 1024:.0f} KB "
          f"({lora_dtype}) = {sizes['base_mb'] + sizes['lora_mb']:.2f} MB (all-fp32 {sizes['fp32_mb']:.2f} MB) | "
          f"{args.n_steps} Euler steps | split seed {split_seed} → {out_dir}")

    teacher, _, teacher_ckpt = load_model_spec(args.teacher, None, args.ckpt_name, device)
    if args.target == "two_step":
        dt = 0.5 / args.n_steps
        target_fn = lambda obs, x_t, t, t_rel: two_step_target(teacher, obs, x_t, t, t_rel, dt)
    else:
        target_fn = lambda obs, x_t, t, t_rel: teacher(obs, x_t, t, t_rel)
    print(f"Target: {args.target} from {teacher_ckpt}")

    num_workers = args.num_workers if args.num_workers is not None else int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    train_loader, val_loader, _ = get_dataloaders(args.nc_path, batch_size=args.batch_size, seed=split_seed,
                                                  subset=args.subset, num_workers=num_workers)
    import netCDF4 as nc
    ds = nc.Dataset(args.nc_path, "r")
    feat_std = np.array(ds.feature_std)
    ds.close()

    ema = LoRAEMA(model, decay=args.ema_decay)
    params = model.trainable_parameters()
    optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - 1), eta_min=args.lr * args.min_lr_frac)
    # fp16 LoRA: loss scaling keeps the small fp16 gradients from underflowing (master weights stay fp32)
    # (also with --half: the whole forward then runs in fp16)
    scaler = torch.amp.GradScaler("cuda", enabled=(lora_dtype == "fp16" or args.half) and device.type == "cuda")
    fwd = (lambda m: Autocast(m)) if args.half else (lambda m: m)   # --half: base + LoRA forward in fp16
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

    start_fde = validate_fde(fwd(model), val_loader, device, feat_std, args.seed, args.n_steps)
    teacher_fde = validate_fde(teacher, val_loader, device, feat_std, args.seed, args.n_steps)
    print(f"val minFDE@5 ({args.n_steps} steps): {quant or 'fp32'} base, no LoRA {start_fde:.1f}m | "
          f"teacher at {args.n_steps} steps {teacher_fde:.1f}m", flush=True)

    def batch_loss(m, batch):
        obs, fut, t_rel = (batch[k].to(device) for k in ("obs", "fut", "t_rel"))
        t = sample_grid_time(obs.shape[0], args.n_steps, device)
        x_t, _, _ = forward_cfm(fut, t)
        with torch.no_grad():
            v_tgt = target_fn(obs, x_t, t, t_rel)
        sample_w = turn_weights(obs, fut, feat_mean_t, feat_std_t, args.turn_weight,
                                mode=args.turn_mode, threshold_deg=args.turn_threshold)
        return weighted_mse(m(obs, x_t, t, t_rel), v_tgt, sample_w,
                            feat_w=feature_weights(args.z_weight, device=device))

    run_info = {"base_ckpt": str(base_path), "split_seed": split_seed, "teacher_ckpt": str(teacher_ckpt),
                "start_val_fde": start_fde, "teacher_val_fde": teacher_fde, "sizes_mb": sizes}
    for epoch in range(start_epoch, args.epochs):
        torch.manual_seed(args.seed + 31 * epoch)
        epoch_start, epoch_lr = time.time(), optimizer.param_groups[0]["lr"]
        model.train()
        total, n_batches = 0.0, 0
        for batch in train_loader:
            loss = batch_loss(fwd(model), batch)
            aux = model.moe_aux_loss()
            if aux is not None:                     # MoE-LoRA: keep the routers' load balanced
                loss = loss + args.moe_aux_weight * aux
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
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

        ema.shadow.eval()
        torch.manual_seed(args.seed)
        with torch.no_grad():
            vl = [batch_loss(fwd(ema.shadow), b).item() for _, b in zip(range(20), val_loader)]
        vloss = sum(vl) / len(vl)
        vfde = validate_fde(fwd(ema.shadow), val_loader, device, feat_std, args.seed, args.n_steps)
        metrics = {"epoch": epoch + 1, "lr": f"{epoch_lr:.3e}", "train_loss": f"{total / n_batches:.6f}",
                   "val_loss": f"{vloss:.6f}", "val_minfde": f"{vfde:.1f}",
                   "epoch_time_s": f"{time.time() - epoch_start:.1f}"}
        append_metrics(metrics_path, metrics, METRIC_FIELDS)
        ck = {"epoch": epoch, "model_state": model.state_dict(), "ema_state": ema.shadow.state_dict(),
              "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
              "scaler_state": scaler.state_dict(), "global_step": global_step, "best_fde": best_fde,
              "val_fde": vfde, "n_steps": args.n_steps, "method": "lora",
              "lora": {"base_quant": quant, "lora_dtype": lora_dtype, "target": args.target,
                       "base_scope": cfg.get("base_scope", "all"), "base_act_quant": cfg.get("base_act_quant"),
                       "half": args.half},
              "student_config": cfg, "train_config": {**vars(args), **run_info}, "metrics": metrics}
        mark = ""
        if vfde < best_fde:
            best_fde = ck["best_fde"] = vfde
            torch.save(ck, out_dir / "best.pt")
            mark = "  ✓ best"
        torch.save(ck, last_ckpt)
        print(f"  [LoRA {lora_dtype} on {quant or 'fp32'} base] epoch {epoch + 1:03d} | train "
              f"{metrics['train_loss']} | val {vloss:.6f} | minFDE {vfde:.1f}m (no LoRA {start_fde:.1f}m, "
              f"teacher {teacher_fde:.1f}m){mark}", flush=True)

    (out_dir / "done").write_text(f"{best_fde:.1f}\n")
    print(f"Done: best val minFDE {best_fde:.1f}m → {out_dir / 'best.pt'}")


def build_parser():
    p = argparse.ArgumentParser(description="LoRA fine-tuning on a frozen (optionally quantized) base")
    p.add_argument("--nc_path", default=None)
    p.add_argument("--config", required=True, help="configs/LoRAs/*.json template (base arch + LoRA shape)")
    p.add_argument("--base", default=None, help="base checkpoint folder / .pt (default: the config's)")
    p.add_argument("--base_quant", choices=("none", "fp16", "bf16", "int8", "int4", "fp8"), default=None,
                   help="round the frozen base to this once (default: the config's base_quant); "
                        "none = fp32 base")
    p.add_argument("--group_size", type=int, default=64, help="int4 base: inputs per scale (match QAT)")
    p.add_argument("--half", action="store_true",
                   help="train with the forward (frozen rounded base + adapter) under fp16 autocast: a W8A16 / "
                        "W4A16 base trained in the precision it runs in (score it on the fp16 eval row)")
    p.add_argument("--base_scope", choices=("all", "mixed"), default=None,
                   help="mixed: keep the base's adaLN / time MLPs / input / output layers unrounded (match QAT)")
    p.add_argument("--base_act_quant", action="store_true",
                   help="also quantize the base's activations at --base_quant (W8A8 / W4A4 base; match QAT)")
    p.add_argument("--base_act_prec", choices=("int8", "int4", "fp8"), default=None,
                   help="--base_act_quant: activation precision (default --base_quant; int8 with an int4 base = W4A8)")
    p.add_argument("--lora_dtype", choices=("fp32", "fp16", "bf16"), default=None)
    p.add_argument("--lora_rank", type=int, default=None)
    p.add_argument("--lora_alpha", type=float, default=None)
    p.add_argument("--lora_experts", type=int, default=None, help="MoE-LoRA: experts per FFN")
    p.add_argument("--lora_top_k", type=int, default=None, help="MoE-LoRA: experts per token")
    p.add_argument("--moe_aux_weight", type=float, default=0.01, help="MoE-LoRA load-balancing loss weight")
    p.add_argument("--target", choices=("two_step", "match"), default="two_step")
    p.add_argument("--teacher", required=True,
                   help="two_step: the 2N-step model (…/steps_08); match: the fp32 N-step model")
    p.add_argument("--n_steps", type=int, default=None, help="Euler steps (default: stored in the base ckpt)")
    p.add_argument("--ckpt_name", default="best.pt")
    p.add_argument("--output_dir", default=None,
                   help="default: finished_ckpt/7_lora/lora_<dtype>_<base>/model")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA takes a higher lr than full fine-tuning")
    p.add_argument("--min_lr_frac", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=0.0)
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
    p.add_argument("--print_out_dir", action="store_true", help="print the output folder and exit")
    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
