"""
Extraneous sweep: distill the 4_256 SWI_DiT base (20 steps) with a chosen FFN init and
optimizer, logging full validation metrics every epoch. Runs training/train_distill.py's
train() unchanged, with five of its module-level names swapped:

    build_model     student only: apply the FFN init (extraneous/inits.py), keep a handle
    AdamW           -> the chosen optimizer (extraneous/optim.py)
    load_teacher    keep a handle on the frozen teacher (for the val kd loss)
    validate_losses keep the current loss scales (for the val total loss)
    validate        the once-per-epoch quick check (max_batches=5) also scores the fixed
                    validation subset and appends a row to <output_dir>/val_metrics.csv
                    (extraneous/val_metrics.py). The teacher check and the every-5-epochs
                    best.pt check (max_batches=20) are passed through untouched.

Everything else (loss, alpha, EMA, warmup, cosine schedule, checkpoints, metrics.csv, resume
from last.pt) is the trainer's own. Settings of a run are saved to
<output_dir>/extraneous_config.json; a resume with different settings is refused.

    python extraneous/train.py --init xavier --optim muon --nc_path ... \
        --output_dir extraneous/runs/xavier_muon/model
Exits 0 at once if the run already finished (so chained Slurm jobs are no-ops); writes\n<output_dir>/done when training completes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch                                        # noqa: E402

import training.train_distill as td                 # noqa: E402
from extraneous import val_metrics as vm            # noqa: E402
from extraneous.inits import INITS, apply_ffn_init  # noqa: E402
from extraneous.optim import OPTIMS, make_optimizer  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", choices=INITS, required=True)
    p.add_argument("--optim", choices=OPTIMS, required=True)
    p.add_argument("--mars_gamma", type=float, default=0.025)
    p.add_argument("--nc_path", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--teacher_config", default="configs/teacher_dit_cfm_20M.json")
    p.add_argument("--teacher_ckpt", default=None)
    p.add_argument("--student_config", default="configs/students/swi_dit_4L_256.json")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=None)
    p.add_argument("--log_every", type=int, default=500)
    p.add_argument("--subset", type=int, default=None, help="limit the dataset (smoke tests)")
    p.add_argument("--device", default="cuda")
    # per-epoch validation
    p.add_argument("--val_windows", type=int, default=2048)
    p.add_argument("--val_subset_seed", type=int, default=1234)
    p.add_argument("--val_subset_file", default=None,
                   help="default extraneous/val_subset_<val_windows>.json")
    p.add_argument("--val_k", type=int, default=20, help="futures sampled per window")
    p.add_argument("--val_steps", type=int, default=20, help="Euler steps")
    p.add_argument("--val_loss_draws", type=int, default=4, help="(t, noise) draws per window for the loss")
    p.add_argument("--val_seed", type=int, default=0)
    args = p.parse_args()

    out = Path(args.output_dir)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    subset_file = Path(args.val_subset_file) if args.val_subset_file else HERE / f"val_subset_{args.val_windows}.json"

    # ── settings record / resume check ───────────────────────────────────────
    if args.optim != "adamw":
        from extraneous.optim import lib_version
        args.pytorch_optimizer = lib_version()
    else:
        args.pytorch_optimizer = None
    settings = {k: getattr(args, k) for k in ("pytorch_optimizer",
        "init", "optim", "mars_gamma", "teacher_config", "student_config", "epochs",
        "batch_size", "alpha", "seed", "split_seed", "subset", "val_windows", "val_subset_seed",
        "val_k", "val_steps", "val_loss_draws", "val_seed")}
    cfg_path = out / "extraneous_config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        diff = {k: (old.get(k), v) for k, v in settings.items() if old.get(k) != v}
        if diff:
            sys.exit(f"{out} was started with other settings: {diff}. Use a new --output_dir.")
    else:
        cfg_path.write_text(json.dumps(settings, indent=2))

    start_epoch = 0
    last = out / "last.pt"
    if last.exists():
        start_epoch = torch.load(last, map_location="cpu", weights_only=False)["epoch"] + 1
    if start_epoch >= args.epochs:
        (out / "done").touch()
        print(f"{out}: already finished ({start_epoch}/{args.epochs} epochs). Nothing to do.")
        return

    student_cfg = json.loads(td.resolve_path(args.student_config).read_text())
    S = {"model": None, "teacher": None, "scale_gt": None, "scale_kd": None,
         "epoch": start_epoch, "loader": None}

    # ── patches ─────────────────────────────────────────────────────────────
    orig_build = td.build_model

    def build_model(cfg):
        m = orig_build(cfg)
        if cfg == student_cfg and S["model"] is None:
            n = apply_ffn_init(m, args.init)
            print(f"[extraneous] FFN init: {args.init} ({n} layers re-initialised)", flush=True)
            S["model"] = m
        return m

    def optimizer_factory(params, lr, weight_decay):
        opt, desc = make_optimizer(S["model"], args.optim, lr, weight_decay, mars_gamma=args.mars_gamma)
        print(f"[extraneous] optimizer: {desc}, lr {lr}, weight decay {weight_decay}", flush=True)
        return opt

    orig_load_teacher = td.load_teacher

    def load_teacher(*a, **k):
        res = orig_load_teacher(*a, **k)
        S["teacher"] = res[0]
        return res

    orig_val_losses = td.validate_losses

    def validate_losses(student, teacher, val_loader, device, alpha, gt_scale, kd_scale, *a, **k):
        S["scale_gt"], S["scale_kd"] = float(gt_scale), float(kd_scale)
        return orig_val_losses(student, teacher, val_loader, device, alpha, gt_scale, kd_scale, *a, **k)

    orig_validate = td.validate

    def validate(model, val_loader, device, feat_std, seed, max_batches=20):
        res = orig_validate(model, val_loader, device, feat_std, seed, max_batches=max_batches)
        if max_batches != 5:            # teacher check / every-5-epochs best.pt check
            return res
        t0 = time.time()
        ds = val_loader.dataset
        if S["loader"] is None:
            idx = vm.load_or_make_subset(ds, args.val_windows, args.val_subset_seed, subset_file)
            S["loader"] = vm.subset_loader(ds, idx)
        arrays = vm.per_window(model, S["loader"], device, ds.stats["feature_mean"], feat_std,
                               k=args.val_k, n_steps=args.val_steps, seed=args.val_seed,
                               teacher=S["teacher"], loss_draws=args.val_loss_draws)
        summ = vm.summarise(arrays, args.alpha, S["scale_gt"], S["scale_kd"])
        S["epoch"] += 1
        vm.write_row(out / "val_metrics.csv",
                     vm.flat_row(summ, S["epoch"], time.time() - t0, S["scale_gt"], S["scale_kd"]))
        g = lambda m: f"{summ[m]['mean']:.1f}±{summ[m]['std']:.0f}"
        print(f"[extraneous] epoch {S['epoch']:03d} val ({summ['n_windows']} windows, "
              f"{time.time() - t0:.0f}s): loss {summ['loss']['mean']:.4f}±{summ['loss']['std']:.4f} | "
              f"minADE {g('minADE')} minFDE {g('minFDE')} | avgADE {g('avgADE')} avgFDE {g('avgFDE')} | "
              f"maxADE {g('maxADE')} maxFDE {g('maxFDE')} | minFDE_turn {g('minFDE_turn')} "
              f"(n={summ['n_turn']})", flush=True)
        return res

    td.build_model, td.AdamW, td.load_teacher = build_model, optimizer_factory, load_teacher
    td.validate_losses, td.validate = validate_losses, validate

    print(f"[extraneous] {args.init} × {args.optim} → {out} (from epoch {start_epoch})", flush=True)
    td.train(
        nc_path=args.nc_path, teacher_config=str(td.resolve_path(args.teacher_config)),
        student_config=str(td.resolve_path(args.student_config)), teacher_ckpt=args.teacher_ckpt,
        output_dir=str(out), epochs=args.epochs, batch_size=args.batch_size, alpha=args.alpha,
        seed=args.seed, split_seed=args.split_seed, num_workers=args.num_workers,
        log_every=args.log_every, subset=args.subset, device=args.device,
    )
    (out / "done").touch()    # submit.sh skips training for runs that have this


if __name__ == "__main__":
    main()
