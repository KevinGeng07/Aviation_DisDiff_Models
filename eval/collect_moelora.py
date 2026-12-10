"""
Collect the MoE-LoRA (PTQ base) sweep into one file per architecture, no GPU needed:

    results/eval/stage_7_moelora/{4_256,gru3}.json

Runs are found by walking finished_ckpt/7_moelora/<arch>/ptq/<run>/model/, run names
    moelora_n<experts>_k<top k>_r<rank>_<lora dtype>_ptq_<int8|int4>_<arch>_steps04_a0.5
and each run's eval (eval/precision_eval.py, "fp32" row = rounded base + MoE-LoRA, as deployed) is read
from results/eval/stage_7_moelora/runs/<run>_4step.json (where savio/stage7_lora.sh writes it with
EVAL_DIR=results/eval/stage_7_moelora/runs).

Each file holds, per base precision: the no-LoRA references (fp32, PTQ), the single-LoRA r16 run from
results/eval/stage_7_lora/runs/split/ for comparison, every sweep config (all metrics, epochs, best
epoch), and the best config by test minFDE.
 All numbers: test split, ground truth.

Usage (from the repo root):
    python eval/collect_moelora.py
    python eval/collect_moelora.py --ckpt_dir finished_ckpt/7_moelora/smoke_e3 \
        --eval_dir results/eval/stage_7_moelora/smoke_e3/runs --out_dir results/eval/stage_7_moelora/smoke_e3
"""
import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "finished_ckpt" / "7_moelora"
EVALS = "results/eval/stage_7_moelora/runs"
S6 = "results/eval/stage_6_precision"
ARCHS = ("4_256", "gru3")
PTQ_REF = {"4_256": "progressive_4_256_a0.5_4step.json", "gru3": "progressive_gru3_1L_256_a0.5_e20_4step.json"}
NAME = re.compile(r"^moelora_n(?P<n>\d+)_k(?P<k>\d+)_r(?P<r>\d+)_(?P<dtype>fp16|fp32)_ptq_"
                  r"(?P<prec>int8|int4)_(?P<arch>4_256|gru3)_steps04_a0\.5$")
COLS = ("minADE", "minFDE", "avgFDE", "minFDE_turn")


def row(path, variant="fp32"):
    path = ROOT / path
    if not path.exists():
        return None
    res = json.loads(path.read_text())["results"].get(variant, {})
    return {"file": str(path.relative_to(ROOT)), "size_mb": res.get("size_mb"), **res["accuracy"]} \
        if "accuracy" in res else None


def run_info(model_dir):
    """(epochs, best epoch by val minFDE) from the run's metrics.csv."""
    f = model_dir / "metrics.csv"
    rows = {int(x["epoch"]): float(x["val_minfde"]) for x in csv.DictReader(f.open())} if f.exists() else {}
    return (len(rows), min(rows, key=rows.get)) if rows else (None, None)


def collect(arch, ckpt=CKPT, evals=EVALS):
    out = {}
    refs = {}
    for d in (f"{S6}/runs", S6):
        if (r := row(f"{d}/{PTQ_REF[arch]}")):
            refs["fp32"] = r
            break
    for prec in ("int8", "int4"):
        block = {"references": {}, "configs": {}, "missing": {}, "best": None}
        if refs:
            block["references"]["fp32 (no LoRA)"] = refs["fp32"]
            src = refs["fp32"]["file"]
            if (r := row(src, prec)):
                block["references"][f"{prec} PTQ (no LoRA)"] = r
        if (r := row(f"results/eval/stage_7_lora/runs/split/lora_fp32_ptq_{prec}_{arch}_steps04_a0.5_4step.json")):
            block["references"][f"{prec} PTQ + LoRA r16 (split)"] = r
        for run in sorted((ckpt / arch / "ptq").glob("moelora_*")):
            m = NAME.match(run.name)
            if not m or m["arch"] != arch or m["prec"] != prec:
                continue
            key = f"n{m['n']}_k{m['k']}_r{m['r']}" + ("" if m["dtype"] == "fp32" else f"_{m['dtype']}")
            ev = f"{evals}/{run.name}_4step.json"
            r = row(ev)
            if r is None:
                block["missing"][key] = {"folder": str(run.relative_to(ROOT)), "expected_eval": ev,
                                         "trained": (run / "model" / "done").exists()}
                continue
            epochs, best = run_info(run / "model")
            block["configs"][key] = {"experts": int(m["n"]), "top_k": int(m["k"]), "rank": int(m["r"]),
                                     "lora_dtype": m["dtype"], "epochs": epochs, "best_epoch": best, **r}
        if block["configs"]:
            block["best"] = min(block["configs"], key=lambda k: block["configs"][k]["minFDE"])
        out[prec] = block
    return out


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for arch in ARCHS:
        data = collect(arch, ROOT / args.ckpt_dir, args.eval_dir)
        f = out_dir / f"{arch}.json"
        f.write_text(json.dumps({"arch": arch, "method": "ptq", "lora": "moe", "steps": 4,
                                 "split": "test (ground truth)", "bases": data}, indent=2) + "\n")
        print(f"\n== {f}")
        for prec, b in data.items():
            print(f"  [{prec}] {len(b['configs'])} evaluated, {len(b['missing'])} missing | best {b['best']}")
            print(f"  {'config':32} {'ep':>4} " + " ".join(f"{c:>11}" for c in COLS))
            for k, r in {**b["references"], **b["configs"]}.items():
                ep = f"{r['best_epoch']}/{r['epochs']}" if r.get("epochs") else ""
                print(f"  {k:32} {ep:>4} " + " ".join(f"{r[c]:11.1f}" for c in COLS))
            for k, v in b["missing"].items():
                print(f"  MISSING {k} ({'trained, no eval' if v['trained'] else 'not trained'})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default="finished_ckpt/7_moelora", help="holds <arch>/ptq/moelora_*")
    p.add_argument("--eval_dir", default=EVALS, help="holds the runs' <run>_4step.json evals")
    p.add_argument("--out_dir", default=str(ROOT / "results" / "eval" / "stage_7_moelora"))
    main(p.parse_args())
