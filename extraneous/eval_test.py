"""
Test-set evaluation of one extraneous run (or the reference run): 20 Euler steps, K = 20,
every test window (aircraft-level split, split_seed 42), the EMA weights of best.pt.
Same per-window metrics as the per-epoch validation (extraneous/val_metrics.py), plus p1/p99.

    python extraneous/eval_test.py extraneous/runs/xavier_muon/model --name xavier_muon
    python extraneous/eval_test.py finished_ckpt/alpha/distill_4_256_a0.5/model --name reference

Writes extraneous/results/<name>.json (summary) and <name>.npz (per-window arrays, for the
paired comparisons in collect.py). Skips if the JSON exists for the same checkpoint
(path + mtime), unless --redo.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np                                   # noqa: E402
import torch                                         # noqa: E402

from DataLoaders.ADSBdataset import get_dataloaders  # noqa: E402
from extraneous import val_metrics as vm             # noqa: E402
from models.registry import build_model, model_weights  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", help="run folder holding best.pt and student_config.json")
    p.add_argument("--name", required=True)
    p.add_argument("--nc_path", required=True)
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--n_steps", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default=str(Path(__file__).resolve().parent / "results"))
    p.add_argument("--redo", action="store_true")
    p.add_argument("--max_batches", type=int, default=None, help="quick check only")
    args = p.parse_args()

    folder = Path(args.folder) if Path(args.folder).is_absolute() else ROOT / args.folder
    ckpt_path = folder / args.ckpt
    if not ckpt_path.exists():
        sys.exit(f"{ckpt_path} not found (run not finished?)")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.name}.json"
    ckpt_id = {"path": str(ckpt_path), "mtime": ckpt_path.stat().st_mtime}
    if out_json.exists() and not args.redo and json.loads(out_json.read_text()).get("checkpoint") == ckpt_id:
        print(f"{out_json} is up to date; skipping (--redo to re-evaluate)")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((folder / "student_config.json").read_text())
    model = build_model(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(model_weights(ckpt))
    model.to(device).eval()

    _, _, test_loader = get_dataloaders(args.nc_path, batch_size=args.batch_size,
                                        seed=args.split_seed, num_workers=args.num_workers)
    stats = test_loader.dataset.stats
    loader = test_loader
    if args.max_batches:
        idx = list(range(min(len(test_loader.dataset), args.max_batches * args.batch_size)))
        loader = vm.subset_loader(test_loader.dataset, idx, args.batch_size)

    t0 = time.time()
    arrays = vm.per_window(model, loader, device, stats["feature_mean"], stats["feature_std"],
                           k=args.k, n_steps=args.n_steps, seed=args.seed)
    summ = vm.summarise(arrays, with_pct=True)
    res = {"name": args.name, "folder": str(folder), "checkpoint": ckpt_id,
           "epoch": None if ckpt.get("epoch") is None else ckpt["epoch"] + 1, "val_fde_ckpt": ckpt.get("val_fde"),
           "params": sum(p.numel() for p in model.parameters()),
           "settings": {k: getattr(args, k) for k in ("k", "n_steps", "split_seed", "seed", "max_batches")},
           "eval_time_s": round(time.time() - t0, 1), "test": summ}
    if (folder / "extraneous_config.json").exists():
        res["extraneous_config"] = json.loads((folder / "extraneous_config.json").read_text())
    np.savez_compressed(out_dir / f"{args.name}.npz", **{k: v for k, v in arrays.items()})
    out_json.write_text(json.dumps(res, indent=2))
    print(f"{args.name}: " + " | ".join(f"{m} {summ[m]['mean']:.1f}±{summ[m]['ci95']:.1f}"
                                         for m in ("minADE", "minFDE", "avgADE", "avgFDE", "maxFDE", "minFDE_turn")))
    print(f"→ {out_json} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
