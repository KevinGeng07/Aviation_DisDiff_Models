"""
Collect the full MoE-LoRA runs (PTQ base, savio/stage7_moelora_full.sh) into one file per MoE type,
no GPU needed:

    results/eval/stage_7_moelora/{split,shared}.json

    split   one MoE (router + experts) per adapted FFN   run name moelora_n<n>_k<k>_r<r>_…
    shared  ONE MoE reused by every adapted FFN           run name sharedmoelora_n<n>_k<k>_r<r>_…

Runs are found by walking finished_ckpt/7_moelora/<kind>/<arch>/ptq/<run>/model/, with
    run = [shared]moelora_n<n>_k<k>_r<r>_<lora dtype>_ptq_<int8|int4>_<arch>_steps04_a0.5
and each run's eval (eval/precision_eval.py, "fp32" row = rounded base + MoE-LoRA, as deployed) is read
from results/eval/stage_7_moelora/runs/<kind>/<run>_4step.json.

Each file holds both architectures, each with its configs keyed like stage_7_lora
(int8_base+fp32_lora, ...), plus references: fp32 / PTQ int8 / PTQ int4 without LoRA and the plain
r16 LoRA of the same kind (split or shared) on the same base + dtype (results/eval/stage_7_lora/runs).
Every run's student_config.json is checked against its name; mismatches go under "invalid".
All numbers: test split, ground truth.

Usage (from the repo root):
    python eval/collect_moelora_full.py
"""
import argparse
import os
import json
import re
from pathlib import Path

from collect_moelora import ROOT, S6, PTQ_REF, row, run_info

CKPT = "finished_ckpt/7_moelora"
EVALS = "results/eval/stage_7_moelora/runs"
LORA_EVALS = "results/eval/stage_7_lora/runs"
ARCHS = ("4_256", "gru3")
KINDS = {"split": "moelora", "shared": "sharedmoelora"}
PLAIN = {"split": "lora", "shared": "sharedlora"}          # stage 7 plain r16 LoRA run prefixes
BASE_ARCH = {"4_256": "swi_dit", "gru3": "gru_swi_dit_3"}
NAME = re.compile(r"^(?P<pre>moelora|sharedmoelora)_n(?P<n>\d+)_k(?P<k>\d+)_r(?P<r>\d+)_(?P<dtype>fp16|fp32)_ptq_"
                  r"(?P<prec>int8|int4)_(?P<arch>4_256|gru3)_steps04_a0\.5$")
COLS = ("minADE", "minFDE", "avgADE", "avgFDE")
N_FFN, D = 4, 256


def n_params(kind, n, k, r, d=D):
    """(total, active per token) deployed adapter weights: experts + router (the noise router is
    training-only). Split has one MoE per FFN; shared has one MoE in all."""
    copies = N_FFN if kind == "split" else 1
    return copies * (n * 2 * d * r + d * n), copies * (k * 2 * d * r + d * n)


def check(cfg, m, kind):
    """Problems between a run's student_config.json and its folder name ([] if none)."""
    mm = cfg.get("model", {})
    want = {"base_arch": BASE_ARCH[m["arch"]], "lora_experts": int(m["n"]), "lora_top_k": int(m["k"]),
            "lora_rank": int(m["r"]), "lora_dtype": m["dtype"], "lora_shared": kind == "shared"}
    bad = [f"{k}={mm.get(k, False if k == 'lora_shared' else None)!r} (want {v!r})"
           for k, v in want.items() if mm.get(k, False if k == "lora_shared" else None) != v]
    if cfg.get("base_quant") != m["prec"]:
        bad.append(f"base_quant={cfg.get('base_quant')!r} (want {m['prec']!r})")
    return bad


def collect(kind, arch, ckpt, evals):
    out = {"references": {}, "configs": {}, "missing": {}, "invalid": {}}
    ref = next((r for d in (f"{S6}/runs", S6) if (r := row(f"{d}/{PTQ_REF[arch]}"))), None)
    if ref:
        out["references"]["fp32 (no LoRA)"] = ref
        for prec in ("int8", "int4"):
            if (r := row(ref["file"], prec)):
                out["references"][f"{prec} PTQ (no LoRA)"] = r
    for prec in ("int8", "int4"):
        for dt in ("fp32", "fp16"):
            f = f"{LORA_EVALS}/{kind}/{PLAIN[kind]}_{dt}_ptq_{prec}_{arch}_steps04_a0.5_4step.json"
            if (r := row(f)):
                out["references"][f"{prec}_base+{dt}_lora (plain LoRA r16, {kind})"] = r
    for run in sorted((ROOT / ckpt / kind / arch / "ptq").glob("*moelora_*")):
        m = NAME.match(run.name)
        if not m or m["pre"] != KINDS[kind] or m["arch"] != arch:
            continue
        key = f"{m['prec']}_base+{m['dtype']}_lora"
        cfg_f = run / "model" / "student_config.json"
        if cfg_f.exists() and (bad := check(json.loads(cfg_f.read_text()), m, kind)):
            out["invalid"][key] = {"folder": os.path.relpath(run, ROOT), "problems": bad}
            continue
        ev = f"{evals}/{kind}/{run.name}_4step.json"
        r = row(ev)
        if r is None:
            out["missing"][key] = {"folder": os.path.relpath(run, ROOT), "expected_eval": ev,
                                   "trained": (run / "model" / "done").exists()}
            continue
        n, k, rank = int(m["n"]), int(m["k"]), int(m["r"])
        total, active = n_params(kind, n, k, rank)
        epochs, best = run_info(run / "model")
        out["configs"][key] = {"run": run.name, "experts": n, "top_k": k, "rank": rank,
                               "base": f"{m['prec']} PTQ", "lora_dtype": m["dtype"],
                               "params_total": total, "params_active": active,
                               "epochs": epochs, "best_epoch": best, **r}
    return out


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        data = {a: collect(kind, a, args.ckpt_dir, args.eval_dir) for a in ARCHS}
        f = out_dir / f"{kind}.json"
        f.write_text(json.dumps({"lora": f"{kind} moe", "method": "ptq", "steps": 4,
                                 "split": "test (ground truth)", "archs": data}, indent=2) + "\n")
        print(f"\n== {f}")
        for arch, b in data.items():
            print(f"  [{arch}] {len(b['configs'])}/4 evaluated, {len(b['missing'])} missing, {len(b['invalid'])} invalid")
            print(f"  {'config':46} {'ep':>7} {'total':>8} {'active':>8} " + " ".join(f"{c:>8}" for c in COLS))
            for k, r in {**b["references"], **b["configs"]}.items():
                ep = f"{r['best_epoch']}/{r['epochs']}" if r.get("epochs") else ""
                tot, act = (f"{r['params_total']:,}", f"{r['params_active']:,}") if "params_total" in r else ("", "")
                print(f"  {k:46} {ep:>7} {tot:>8} {act:>8} " + " ".join(f"{r.get(c, float('nan')):8.1f}" for c in COLS))
            for k, v in b["missing"].items():
                print(f"  MISSING {k} ({'trained, no eval' if v['trained'] else 'not finished'}): {v['folder']}")
            for k, v in b["invalid"].items():
                print(f"  INVALID {k}: {v['folder']} {v['problems']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt_dir", default=CKPT, help="holds <kind>/<arch>/ptq/<run>")
    p.add_argument("--eval_dir", default=EVALS, help="holds <kind>/<run>_4step.json")
    p.add_argument("--out_dir", default=str(ROOT / "results" / "eval" / "stage_7_moelora"))
    main(p.parse_args())
