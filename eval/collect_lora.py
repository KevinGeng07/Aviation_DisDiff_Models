"""
Collect the stage 7 LoRA test evals into one file per (LoRA type, base method), no GPU needed:

    results/eval/stage_7_lora/{split,shared}_{ptq,qat}.json

Each file holds both architectures (4_256, gru3), each with its 4 configurations
(int8 / int4 base x fp32 / fp16 LoRA) and the no-LoRA references for that method
(ptq files: fp32, PTQ int8, PTQ int4; qat files: fp32, QAT int8, QAT int4).

Runs are found by walking the checkpoint tree (no hard-coded list):

    finished_ckpt/7_lora/<kind>/<arch>/<method>/<run>/model/
        kind    split  (one adapter per FFN, run name lora_…)  |  shared (one adapter for all FFNs, sharedlora_…)
        arch    4_256 | gru3
        method  ptq (LoRA on a PTQ-rounded base)  |  qat (LoRA on a QAT base)
        run     [shared]lora_<lora dtype>_<method>_<base prec>_<arch>_steps04_a0.5

and each run's eval JSON (eval/precision_eval.py, "fp32" row = rounded base + LoRA, as deployed) is
read from results/eval/stage_7_lora/runs/<kind>/<run>_4step.json (where the Savio command at the
bottom of this docstring writes it).

The references come from the base model's precision sweep (fp32, PTQ int8 / int4) and the stage 6
QAT runs (QAT int8 / int4), so each LoRA row can be read against the base it started from.
All numbers: test split, ground-truth trajectories.

Each run is checked before it is used: its student_config.json must match its name (base arch,
base_quant, lora_dtype, shared/split). Mismatches are reported under "invalid" and left out.

Usage (from the repo root, login node is fine):
    python eval/collect_lora.py

Evaluating the runs first (Savio, from the repo root; one GPU job per LoRA type, resumable):
    for K in split shared; do
      EVAL_ARGS="--precisions fp32 --no_latency --out_dir results/eval/stage_7_lora/runs/$K" \\
        sbatch --job-name=eval_lora_$K savio/stage6_precision.sh finished_ckpt/7_lora/$K/*/*/*
    done
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "finished_ckpt" / "7_lora"
OUT = ROOT / "results" / "eval" / "stage_7_lora"
S6 = "results/eval/stage_6_precision"

KINDS = ("split", "shared")
ARCHS = {"4_256": "swi_dit", "gru3": "gru_swi_dit_3"}          # folder name → base_arch in the config
NAME = re.compile(r"^(?P<shared>shared)?lora_(?P<dtype>fp16|fp32)_(?P<method>ptq|qat)_"
                  r"(?P<prec>int4|int8)_(?P<arch>4_256|gru3)_steps04_a0\.5$")

# no-LoRA references (stage 6), looked up in stage_6_precision/runs/ then stage_6_precision/
PTQ_REF = {"4_256": "progressive_4_256_a0.5_e20_4step.json",
           "gru3":  "progressive_gru3_1L_256_a0.5_e20_4step.json"}
QAT_REF = {"4_256": "qat_{p}_progressive_4_256_a0.5_e20_4step.json",
           "gru3":  "qat_{p}_progressive_gru3_1L_256_a0.5_e20_4step.json"}


def locate(name, dirs):
    return next((f"{d}/{name}" for d in dirs if (ROOT / d / name).exists()), None)


def row(path, variant="fp32"):
    """Every accuracy metric precision_eval saved for one variant, plus size and source file."""
    res = json.loads((ROOT / path).read_text())["results"].get(variant, {})
    if "accuracy" not in res:
        return None
    return {"file": path, "size_mb": res.get("size_mb"), **res["accuracy"]}


def references(arch):
    refs, dirs = {}, [f"{S6}/runs", S6]
    p = locate(PTQ_REF[arch], dirs)
    if p:
        for v, label in (("fp32", "fp32 (no LoRA)"), ("int8", "int8 PTQ (no LoRA)"), ("int4", "int4 PTQ (no LoRA)")):
            if (r := row(p, v)):
                refs[label] = r
    for prec in ("int8", "int4"):
        q = locate(QAT_REF[arch].format(p=prec), dirs)
        if q and (r := row(q, prec)):
            refs[f"{prec} QAT (no LoRA)"] = r
    return refs


def check(run_dir, m):
    """Problems with a run folder: missing files, or a config that does not match the name."""
    cfg_path = run_dir / "model" / "student_config.json"
    if not cfg_path.exists():
        return ["no student_config.json"]
    cfg, problems = json.loads(cfg_path.read_text()), []
    mod = cfg.get("model", {})
    if mod.get("base_arch") != ARCHS[m["arch"]]:
        problems.append(f"base_arch {mod.get('base_arch')} (want {ARCHS[m['arch']]})")
    if cfg.get("base_quant") != m["prec"]:
        problems.append(f"base_quant {cfg.get('base_quant')} (want {m['prec']})")
    if mod.get("lora_dtype", "fp32") != m["dtype"]:
        problems.append(f"lora_dtype {mod.get('lora_dtype')} (want {m['dtype']})")
    if bool(mod.get("lora_shared")) != bool(m["shared"]):
        problems.append(f"lora_shared {mod.get('lora_shared')} (want {bool(m['shared'])})")
    base = str(cfg.get("base_checkpoint", ""))
    if ("6_qat" in base) != (m["method"] == "qat"):
        problems.append(f"base_checkpoint {base} does not match method {m['method']}")
    ckpt = run_dir / "model" / "best.pt"
    if ckpt.exists():                       # weights must be the arch the name says (runs once collided)
        try:
            import torch
            state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"]
            has_gru = any("gru" in k.lower() for k in state)
            if has_gru != (m["arch"] == "gru3"):
                problems.append(f"best.pt holds {'GRU3' if has_gru else '4_256'} weights")
        except (ImportError, OSError):     # torch missing or broken: skip the weight check
            pass
    return problems


METHODS = ("ptq", "qat")


def collect(kind, arch, method):
    rows, missing, invalid = {}, {}, {}
    for run_dir in sorted((CKPT / kind / arch).glob("*/*")):
        if not run_dir.is_dir() or run_dir.parent.name.startswith("OLD_") or "_w8a8_" in run_dir.name or "_w4a8_" in run_dir.name:
            continue    # archived weight-only QAT runs / W8A8-W4A8 runs (eval/collect_stage7_wa.py)
        m = NAME.match(run_dir.name)
        rel = str(run_dir.relative_to(ROOT))
        if not m or m["arch"] != arch or bool(m["shared"]) != (kind == "shared") or m["method"] != run_dir.parent.name:
            invalid[rel] = ["name does not follow [shared]lora_<dtype>_<ptq|qat>_<prec>_<arch>_steps04_a0.5 "
                            "or sits in the wrong folder"]
            continue
        if m["method"] != method:
            continue
        key = f"{m['prec']}_base+{m['dtype']}_lora"
        if (problems := check(run_dir, m)):
            invalid[rel] = problems
            continue
        ev = f"results/eval/stage_7_lora/runs/{kind}/{run_dir.name}_4step.json"
        r = row(ev) if (ROOT / ev).exists() else None
        if r is None:
            missing[key] = {"folder": rel, "expected_eval": ev}
            continue
        folder = json.loads((ROOT / ev).read_text()).get("folder", "")
        if folder and not folder.startswith(rel):
            invalid[rel] = [f"eval file {ev} was made from {folder}"]
            continue
        rows[key] = {"folder": rel, **r}
    return rows, missing, invalid


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ("minADE", "minFDE", "avgFDE", "minFDE_turn")
    order = [f"{p}_base+{d}_lora" for p in ("int8", "int4") for d in ("fp32", "fp16")]
    refs_all = {arch: references(arch) for arch in ARCHS}
    for kind in KINDS:
        for method in METHODS:
            models, n_rows = {}, 0
            for arch in ARCHS:
                refs = {k: v for k, v in refs_all[arch].items()
                        if k.startswith("fp32") or method.upper() in k}
                rows, missing, invalid = collect(kind, arch, method)
                rows = {k: rows[k] for k in order if k in rows}
                n_rows += len(rows)
                models[arch] = {"references": refs, "configs": rows, "missing": missing, "invalid": invalid}
            out = out_dir / f"{kind}_{method}.json"
            out.write_text(json.dumps({"lora": kind, "method": method, "steps": 4,
                                       "split": "test (ground truth)", "models": models}, indent=2) + "\n")
            print(f"\n== {out}  ({n_rows}/{4 * len(ARCHS)} configs)")
            for arch, m in models.items():
                print(f"  [{arch}]  {'config':26} {'MB':>6} " + " ".join(f"{c:>11}" for c in cols))
                for k, r in {**m["references"], **m["configs"]}.items():
                    print(f"  {'':8} {k:26} {r.get('size_mb') or 0:6.2f} "
                          + " ".join(f"{r[c]:11.1f}" for c in cols))
                if not m["configs"] and not m["missing"]:
                    print(f"  {'':8} (no {kind} {method} runs in finished_ckpt/7_lora/{kind}/{arch}/{method}/)")
                for k, v in m["missing"].items():
                    print(f"  {'':8} MISSING  {k}: {v['expected_eval']}")
                for k, v in m["invalid"].items():
                    print(f"  {'':8} INVALID  {k}: {'; '.join(v)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(OUT))
    main(p.parse_args())
