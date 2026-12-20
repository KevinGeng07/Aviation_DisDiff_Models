"""
Collect the PTQ + LoRA test evals into one file per (architecture, LoRA type), no GPU needed:

    results/eval/stage_7_lora_ptq/{4_256,gru3}_{split,shared}.json

Each file holds the 4 precision configurations (int8 / int4 PTQ base x fp32 / fp16 LoRA) plus the
no-LoRA references from the base model's precision sweep (fp32, PTQ int8, PTQ int4). Every number
is the test split scored against the ground-truth trajectories (eval/precision_eval.py's "fp32" row
of the LoRA model = rounded base + LoRA, as deployed).

The input JSON of every configuration is listed in FILES below (file names, looked up in
results/eval/stage_7_lora_ptq/runs/, then results/eval/stage_6_precision/ where older runs wrote
them). Where several names are listed, the first found is used (the 4_256 split runs were saved
under the old `steps_04` names; either name works).

Usage (from the repo root, login node is fine):
    python eval/collect_lora_ptq.py
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = "results/eval/stage_6_precision"
LAT = "results/eval/stage_7_lora_ptq/runs_latency"  # re-evals with fp32 + fp16 rows and latency (preferred)
RUNS = "results/eval/stage_7_lora_ptq/runs"         # where savio/stage7_lora.sh writes each run's eval
SEARCH = [LAT, RUNS, E]                             # older runs wrote to stage_6_precision
REF_SEARCH = [f"{E}/runs", E]


def locate(name, dirs=SEARCH):
    """Repo-relative path of the first dir in `dirs` holding `name`, or None."""
    return next((f"{d}/{name}" for d in dirs if (ROOT / d / name).exists()), None)
BASES = {"4_256": "progressive_4_256_a0.5_e20", "gru3": "progressive_gru3_1L_256_a0.5_e20"}

# no-LoRA reference: the base model's precision sweep (fp32 / int8 / int4 rows)
REFERENCES = {
    "4_256": "progressive_4_256_a0.5_e20_4step.json",
    "gru3":  "progressive_gru3_1L_256_a0.5_e20_4step.json",
}

# (arch, LoRA type) -> config -> eval JSON(s) of that run, first existing one wins
FILES = {
    ("4_256", "split"): {
        "int8_base+fp32_lora": ["lora_fp32_progressive_4_256_a0.5_e20_4step_int8base_4step.json",
                                "lora_fp32_steps_04_int8base_4step.json"],
        "int8_base+fp16_lora": ["lora_fp16_progressive_4_256_a0.5_e20_4step_int8base_4step.json",
                                "lora_fp16_steps_04_int8base_4step.json"],
        "int4_base+fp32_lora": ["lora_fp32_progressive_4_256_a0.5_e20_4step_int4base_4step.json",
                                "lora_fp32_steps_04_int4base_4step.json"],
        "int4_base+fp16_lora": ["lora_fp16_progressive_4_256_a0.5_e20_4step_int4base_4step.json",
                                "lora_fp16_steps_04_int4base_4step.json"],
    },
    ("4_256", "shared"): {
        "int8_base+fp32_lora": ["lora_shared_fp32_progressive_4_256_a0.5_e20_4step_int8base_4step.json"],
        "int8_base+fp16_lora": ["lora_shared_fp16_progressive_4_256_a0.5_e20_4step_int8base_4step.json"],
        "int4_base+fp32_lora": ["lora_shared_fp32_progressive_4_256_a0.5_e20_4step_int4base_4step.json"],
        "int4_base+fp16_lora": ["lora_shared_fp16_progressive_4_256_a0.5_e20_4step_int4base_4step.json"],
    },
    ("gru3", "split"): {
        "int8_base+fp32_lora": ["lora_fp32_progressive_gru3_1L_256_a0.5_e20_4step_int8base_4step.json"],
        "int8_base+fp16_lora": ["lora_fp16_progressive_gru3_1L_256_a0.5_e20_4step_int8base_4step.json"],
        "int4_base+fp32_lora": ["lora_fp32_progressive_gru3_1L_256_a0.5_e20_4step_int4base_4step.json"],
        "int4_base+fp16_lora": ["lora_fp16_progressive_gru3_1L_256_a0.5_e20_4step_int4base_4step.json"],
    },
    ("gru3", "shared"): {
        "int8_base+fp32_lora": ["lora_shared_fp32_progressive_gru3_1L_256_a0.5_e20_4step_int8base_4step.json"],
        "int8_base+fp16_lora": ["lora_shared_fp16_progressive_gru3_1L_256_a0.5_e20_4step_int8base_4step.json"],
        "int4_base+fp32_lora": ["lora_shared_fp32_progressive_gru3_1L_256_a0.5_e20_4step_int4base_4step.json"],
        "int4_base+fp16_lora": ["lora_shared_fp16_progressive_gru3_1L_256_a0.5_e20_4step_int4base_4step.json"],
    },
}


def accuracy(path, row="fp32"):
    res = json.loads((ROOT / path).read_text())["results"][row]
    return dict(res["accuracy"]), res.get("size_mb")      # every metric precision_eval saved


def references(arch):
    path = locate(REFERENCES[arch], REF_SEARCH)
    if path is None:
        return {}
    res = json.loads((ROOT / path).read_text())["results"]
    names = {"fp32": "fp32 (no LoRA)", "int8": "int8 PTQ (no LoRA)", "int4": "int4 PTQ (no LoRA)"}
    out = {}
    for p, label in names.items():
        if p in res and "accuracy" in res[p]:
            acc, mb = accuracy(path, p)
            out[label] = {"file": path, "size_mb": mb, **acc}
    return out


def main(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_missing = 0
    for (arch, kind), configs in FILES.items():
        refs, rows, missing = references(arch), {}, {}
        for key, paths in configs.items():
            found = next((f for f in map(locate, paths) if f), None)
            if found is None:
                missing[key] = paths
                continue
            res = json.loads((ROOT / found).read_text())["results"]
            row = {"file": found, **res["fp32"]["accuracy"]}         # deployed: rounded base + LoRA
            if res["fp32"].get("latency"):
                row["latency"] = res["fp32"]["latency"]
            if "fp16" in res and "accuracy" in res["fp16"]:              # same model cast to fp16
                row["fp16_cast"] = {k: res["fp16"][k] for k in ("size_mb", "accuracy", "latency")
                                    if k in res["fp16"]}
            rows[key] = row
        out = out_dir / f"{arch}_{kind}.json"
        out.write_text(json.dumps({"arch": arch, "base": BASES[arch], "lora": kind,
                                   "split": "test (ground truth)", "references": refs,
                                   "configs": rows, "missing": missing}, indent=2))
        n_missing += len(missing)
        print(f"\n== {out}  ({len(rows)}/4 configs)")
        print(f"  {'config':22} {'minADE':>8} {'minFDE':>8} {'avgFDE':>8} {'minFDE_turn':>12} {'ms/win':>7}"
              f" {'fp16 minADE':>12} {'fp16 ms':>8}")
        for k, r in {**refs, **rows}.items():
            lat = (r.get("latency") or {}).get("ms_per_window")
            f16 = r.get("fp16_cast") or {}
            f16_ade = (f16.get("accuracy") or {}).get("minADE")
            f16_lat = (f16.get("latency") or {}).get("ms_per_window")
            fmt = lambda x, n: "" if x is None else f"{x:.{n}f}"
            print(f"  {k:22} {r['minADE']:8.1f} {r['minFDE']:8.1f} {r['avgFDE']:8.1f} {r['minFDE_turn']:12.1f} "
                  f"{fmt(lat, 3):>7} {fmt(f16_ade, 1):>12} {fmt(f16_lat, 3):>8}")
        for k, paths in missing.items():
            print(f"  MISSING {k}: {paths[0]}")
    if n_missing:
        print(f"\n{n_missing} configs have no eval file yet (listed under 'missing' in each JSON)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(ROOT / "results" / "eval" / "stage_7_lora_ptq"))
    main(p.parse_args())
