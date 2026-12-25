"""
Collect every stage 7 adapter run on the weight + activation bases into one folder, no GPU:

    results/eval/stage_7_quant/summary.json   per arch: references (no adapter) + every adapter run, both rows
    results/eval/stage_7_quant/summary.md     one table per arch, deployed (fp16) row only
    results/eval/stage_7_quant/runs.csv       one line per run × eval row, for plotting

Bases (savio/stage7_a16.sh, savio/stage7_wa.sh), each as PTQ (stage 5 4-step student rounded at load) and QAT:
    w8a16 / w4a16   int8 / int4 weights, everything else fp16
    w8a8  / w4a8    int8 / int4 weights + int8 activations, 16-bit sensitive layers (mixed scope)
Runs: finished_ckpt/7_<lora|moelora>/<split|shared>/<arch>/<ptq|qat>/<run>/model with
    run = [sh]lora_<dtype>_<base>[_<ptq|qat>]_<arch>  |  [sh]moe_n<n>k<k>r<r>_<dtype>_<base>[_<ptq|qat>]_<arch>
(the older W8A8 / W4A8 QAT runs have no method tag) and evals in
results/eval/stage_7_<lora|moelora>/runs/<split|shared>/<run>_4step.json.

Rows: "fp16" = the model as deployed (all non-integer parts fp16); "fp32" = fp32 activations / adapter
compute (for W8A8 / W4A8 the activations are int8-rounded in both). "deployed MB" = the base's quantized size
+ the adapter's extra parameters at the adapter dtype (the size_mb in the run files counts the whole model
at one precision, which is not what is deployed). All accuracy numbers: test split, ground truth, metres, K = 20.

Usage:  python eval/collect_stage7_quant.py
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "eval" / "stage_7_quant"
A16, WA = "results/eval/stage_6_precision/a16", "results/eval/stage_6_precision/wa"
ARCHS = {"4_256": "progressive_4_256_a0.5_e20", "gru3": "progressive_gru3_1L_256_a0.5_e20"}
# base → (eval dir of its references, PTQ file pattern, QAT file pattern, deployed variant, fp32-activation variant)
BASES = {
    "w8a16": (A16, "{p}_4step.json", "qat_w8a16_{p}_4step.json", "int8_fp16", None),
    "w4a16": (A16, "{p}_4step.json", "qat_w4a16_{p}_4step.json", "int4_fp16", None),
    "w8a8":  (WA, "{p}_4step.json", "qat_w8a8_mixed_{p}_4step.json", "int8_mixed_wa_fp16", "int8_mixed_wa"),
    "w4a8":  (WA, "{p}_4step.json", "qat_w4a8_mixed_{p}_4step.json", "int4_mixed_a8_fp16", "int4_mixed_a8"),
}
NAME = re.compile(r"^(?P<sh>sh)?(?P<typ>lora|moe_n(?P<n>\d+)k(?P<k>\d+)r(?P<r>\d+))_(?P<dtype>fp32|fp16)_"
                  r"(?P<base>w8a16|w4a16|w8a8|w4a8)(?:_(?P<method>ptq|qat))?_(?P<arch>4_256|gru3)$")
COLS = ("minADE", "minFDE", "avgFDE", "minFDE_turn")
BYTES = {"fp32": 4, "fp16": 2}


def load(path):
    f = ROOT / path
    return json.loads(f.read_text()) if f.exists() else None


def row(doc, path, variant):
    res = (doc or {}).get("results", {}).get(variant, {})
    if "accuracy" not in res:
        return None
    return {"file": path, "variant": variant, "size_mb": res.get("size_mb"),
            **{k: v for k, v in res["accuracy"].items() if not isinstance(v, (dict, list))}}


def references(arch):
    prog, refs = ARCHS[arch], {}
    student = load(f"{A16}/{prog}_4step.json")
    for v in ("fp32", "fp16"):
        if (r := row(student, f"{A16}/{prog}_4step.json", v)):
            refs[v] = {**r, "params": student["params"]}
    for b, (d, ptq, qat, dep, _) in BASES.items():
        for method, pat in (("PTQ", ptq), ("QAT", qat)):
            path = f"{d}/{pat.format(p=prog)}"
            doc = load(path)
            if (r := row(doc, path, dep)):
                refs[f"{b} {method}"] = {**r, "params": doc["params"]}
    return refs


def main():
    data, missing, flat = {}, [], []
    for arch in ARCHS:
        refs, runs = references(arch), {}
        for t in ("lora", "moelora"):
            for kind in ("split", "shared"):
                for method in ("ptq", "qat"):
                    for d in sorted((ROOT / f"finished_ckpt/7_{t}/{kind}/{arch}/{method}").glob("*")):
                        m = NAME.match(d.name)
                        if not m or bool(m["sh"]) != (kind == "shared") or m["typ"].startswith("moe") != (t == "moelora") \
                                or (m["method"] or "qat") != method:
                            continue
                        ev = f"results/eval/stage_7_{t}/runs/{kind}/{d.name}_4step.json"
                        doc = load(ev)
                        rows = {v: r for v in ("fp16", "fp32") if (r := row(doc, ev, v))}
                        state = "trained" if (d / "model/done").exists() else "not finished"
                        if "fp16" not in rows:
                            missing.append(f"{d.relative_to(ROOT)} ({state}; "
                                           f"{'fp16 row missing' if rows else 'no eval'})")
                        if not rows:
                            continue
                        adapter = f"{'moe' if t == 'moelora' else 'lora'} {kind}"
                        if m["n"]:
                            adapter += f" n{m['n']}k{m['k']}r{m['r']}"
                        ref = refs.get(f"{m['base']} {method.upper()}")
                        dep_mb = None
                        if ref and ref.get("size_mb") is not None and doc.get("params"):
                            extra = doc["params"] - ref["params"]
                            dep_mb = ref["size_mb"] + extra * BYTES[m["dtype"]] / 2**20
                        key = f"{m['base']} {method.upper()} + {adapter} ({m['dtype']})"
                        runs[key] = {"run": d.name, "folder": str(d.relative_to(ROOT)), "base": m["base"],
                                     "method": method, "adapter": adapter, "lora_dtype": m["dtype"],
                                     "deployed_mb": dep_mb, "rows": rows}
                        for v, r in rows.items():
                            flat.append({"arch": arch, "base": m["base"], "method": method, "adapter": adapter,
                                         "lora_dtype": m["dtype"], "row": v, "deployed_mb": dep_mb,
                                         **{c: r.get(c) for c in COLS}, "run": d.name})
        for k, r in refs.items():
            b, _, method = k.partition(" ")
            flat.append({"arch": arch, "base": b, "method": method.lower() or "-", "adapter": "none",
                         "lora_dtype": "-", "row": r["variant"], "deployed_mb": r["size_mb"],
                         **{c: r.get(c) for c in COLS}, "run": Path(r["file"]).stem})
        data[arch] = {"references": refs, "runs": dict(sorted(runs.items()))}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"steps": 4, "split": "test (ground truth)", "models": data,
                                                  "missing": missing}, indent=2) + "\n")
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]) if flat else ["arch"])
        w.writeheader()
        w.writerows(flat)

    fmt = lambda r: " | ".join(f"{r.get(c, float('nan')):.1f}" for c in COLS)
    lines = ["# Stage 7 adapters on quantized bases (4 steps, test split, K = 20, metres)", "",
             "Deployed rows only (int weights, everything else fp16; W·A8 also int8 activations). "
             "References have no adapter. Deployed MB = quantized base + adapter.", ""]
    for arch, d in data.items():
        lines += [f"## {arch}", "", "| model | MB | " + " | ".join(COLS) + " |", "|---|---:|" + "---:|" * len(COLS)]
        for k, r in d["references"].items():
            lines.append(f"| **{k}** (no adapter) | {r['size_mb'] or 0:.2f} | {fmt(r)} |")
        for k, e in d["runs"].items():
            if (r := e["rows"].get("fp16")):
                lines.append(f"| {k} | {e['deployed_mb'] or 0:.2f} | {fmt(r)} |")
        lines.append("")
    if missing:
        lines += [f"Missing deployed (fp16) rows ({len(missing)}):", *[f"- {x}" for x in missing]]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n→ {OUT}/summary.json, summary.md, runs.csv")


if __name__ == "__main__":
    main()
