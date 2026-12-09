"""
Collect the PTQ + LoRA test evals into one file per (architecture, LoRA type):

    results/eval/stage_7_lora_ptq/<arch>_<split|shared>[_match].json      4 files per target

Each file holds the 4 precision configurations (int8 / int4 PTQ base x fp32 / fp16 LoRA) plus the
no-LoRA references from the base model's precision sweep (fp32, PTQ int8, PTQ int4), all on the
test split against the ground-truth trajectories.

Inputs (written by savio/stage7_lora.sh, one per training run):
    finished_ckpt/7_lora/lora[_shared]_<fp32|fp16>_<base>_4step_<int8|int4>base[_match]/model
    results/eval/stage_6_precision/<that run name>_4step.json

Usage (from the repo root):
    python eval/collect_lora_ptq.py                          # two_step runs, all 4 files
    python eval/collect_lora_ptq.py --target match           # the TARGET=match runs
    python eval/collect_lora_ptq.py --run_missing --nc_path …  # first eval finished runs that have no JSON (GPU)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LORA_DIR = ROOT / "finished_ckpt" / "7_lora"
PREC_DIR = ROOT / "results" / "eval" / "stage_6_precision"

ARCHS = {"4_256": "progressive_4_256_a0.5", "gru3": "progressive_gru3_1L_256_a0.5_e20"}
KINDS = {"split": "lora", "shared": "lora_shared"}       # split = one adapter per FFN
CONFIGS = [(q, d) for q in ("int8", "int4") for d in ("fp32", "fp16")]
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE", "minFDE_turn", "avgFDE_turn")


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def run_name(kind, dtype, base, quant, target):
    return f"{KINDS[kind]}_{dtype}_{base}_4step_{quant}base" + ("" if target == "two_step" else f"_{target}")


def train_info(folder):
    """Deployed size and val minFDE from the checkpoint (needs torch; skipped if unavailable)."""
    try:
        import torch
        ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    except Exception:
        return {}
    tc = ck.get("train_config", {})
    sizes = tc.get("sizes_mb", {})
    return {"epoch": ck.get("epoch"), "deployed_mb": sizes.get("base_mb", 0) + sizes.get("lora_mb", 0) or None,
            "lora_mb": sizes.get("lora_mb"), "val_minFDE_best": ck.get("best_fde"),
            "val_minFDE_no_lora": tc.get("start_val_fde"), "val_minFDE_teacher": tc.get("teacher_val_fde")}


def references(base, prec_dir):
    """No-LoRA rows from the base model's precision sweep (eval/precision_eval.py on …/steps_04)."""
    f = prec_dir / f"{base}_4step.json"
    if not f.exists():
        return {}, f
    res = json.loads(f.read_text())["results"]
    names = {"fp32": "fp32 (no LoRA)", "int8": "int8 PTQ (no LoRA)", "int4": "int4 PTQ (no LoRA)"}
    return {names[p]: {"size_mb": res[p].get("size_mb"), **{m: res[p]["accuracy"][m] for m in METRICS}}
            for p in names if p in res and "accuracy" in res[p]}, f


def main(args):
    lora_dir, prec_dir, out_dir = Path(args.lora_dir), Path(args.prec_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    missing_all = []
    for arch, base in ARCHS.items():
        refs, ref_file = references(base, prec_dir)
        for kind in KINDS:
            rows, missing = {}, []
            for quant, dtype in CONFIGS:
                name = run_name(kind, dtype, base, quant, args.target)
                folder = lora_dir / name / "model"
                res_file = prec_dir / f"{name}_4step.json"
                if not res_file.exists() and args.run_missing and (folder / "done").exists():
                    print(f"evaluating {rel(folder)}")
                    subprocess.run([sys.executable, "-u", str(ROOT / "eval" / "precision_eval.py"), str(folder),
                                    "--precisions", "fp32", "--no_latency", "--nc_path", args.nc_path,
                                    "--num_workers", str(args.num_workers), "--out_dir", str(prec_dir)],
                                   check=True)
                key = f"{quant}_base+{dtype}_lora"
                if not res_file.exists():
                    state = "training done, not evaluated" if (folder / "done").exists() else \
                            "training not finished" if folder.exists() else "no run folder"
                    missing.append(f"{key}: {name} ({state})")
                    continue
                acc = json.loads(res_file.read_text())["results"]["fp32"]["accuracy"]
                rows[key] = {"run": name, **{m: acc[m] for m in METRICS}, **train_info(folder)}
            out = Path(str(out_dir / f"{arch}_{kind}") + ("" if args.target == "two_step" else f"_{args.target}") + ".json")
            out.write_text(json.dumps({"arch": arch, "base": base, "lora": kind, "target": args.target,
                                       "split": "test (ground truth)", "references": refs,
                                       "reference_file": rel(ref_file),
                                       "configs": rows, "missing": missing}, indent=2))
            print(f"\n== {rel(out)}  ({len(rows)}/4 configs)")
            print(f"  {'config':28} {'minADE':>8} {'minFDE':>8} {'minFDE_turn':>12} {'MB':>7}")
            for k, r in {**refs, **rows}.items():
                mb = r.get("deployed_mb") or r.get("size_mb")
                print(f"  {k:28} {r['minADE']:8.1f} {r['minFDE']:8.1f} {r['minFDE_turn']:12.1f} "
                      f"{mb if mb is None else round(mb, 2)!s:>7}")
            for m in missing:
                print(f"  MISSING {m}")
            missing_all += missing
    if missing_all:
        print(f"\n{len(missing_all)} configs missing (rerun with --run_missing to eval finished ones)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", choices=("two_step", "match"), default="two_step")
    p.add_argument("--out_dir", default=str(ROOT / "results" / "eval" / "stage_7_lora_ptq"))
    p.add_argument("--run_missing", action="store_true",
                   help="run eval/precision_eval.py on finished runs that have no test JSON yet (GPU)")
    p.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--lora_dir", default=str(LORA_DIR), help="where the LoRA run folders are")
    p.add_argument("--prec_dir", default=str(PREC_DIR), help="where the per-run test JSONs are")
    main(p.parse_args())
