"""
Collect the stage 7 adapters on the W8A16 / W4A16 bases (savio/stage7_a16.sh) into one table, no GPU:

    results/eval/stage_7_a16/summary.json    per arch: references + every adapter run, both eval rows
    results/eval/stage_7_a16/summary.md      the table; the fp16 row is the model as deployed

Runs: finished_ckpt/7_<lora|moelora>/<split|shared>/<arch>/<ptq|qat>/<run>/model, with
    run = [sh]lora_<dtype>_<w8a16|w4a16>_<ptq|qat>_<arch>  |  [sh]moe_n<n>k<k>r<r>_<dtype>_<w8a16|w4a16>_<ptq|qat>_<arch>
and evals in results/eval/stage_7_<lora|moelora>/runs/<split|shared>/<run>_4step.json (rows fp32, fp16).

References (results/eval/stage_6_precision/a16/, no adapter): fp32 and fp16 student; PTQ W8A16 / W4A16
(int8_fp16 / int4_fp16 rows of the student's file); QAT W8A16 / W4A16 bases (savio/stage6_qat.sh HALF=1).
All numbers: test split, ground truth, metres.

Usage:  python eval/collect_stage7_a16.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A16 = "results/eval/stage_6_precision/a16"
OUT = ROOT / "results" / "eval" / "stage_7_a16"
ARCHS = {"4_256": "progressive_4_256_a0.5_e20", "gru3": "progressive_gru3_1L_256_a0.5_e20"}
BASES = {"w8a16": "int8_fp16", "w4a16": "int4_fp16"}         # precision_eval variant of each base
NAME = re.compile(r"^(?P<sh>sh)?(?P<typ>lora|moe_n(?P<n>\d+)k(?P<k>\d+)r(?P<r>\d+))_(?P<dtype>fp32|fp16)_"
                  r"(?P<base>w8a16|w4a16)_(?P<method>ptq|qat)_(?P<arch>4_256|gru3)$")
COLS = ("minADE", "minFDE", "avgFDE", "minFDE_turn")


def row(path, variant):
    f = ROOT / path
    if not f.exists():
        return None
    res = json.loads(f.read_text())["results"].get(variant, {})
    if "accuracy" not in res:
        return None
    return {"file": path, "variant": variant, "size_mb": res.get("size_mb"),
            **{k: v for k, v in res["accuracy"].items() if not isinstance(v, (dict, list))}}


def references(arch):
    prog, refs = ARCHS[arch], {}
    for v in ("fp32", "fp16"):
        if (r := row(f"{A16}/{prog}_4step.json", v)):
            refs[v] = r
    for b, v in BASES.items():
        if (r := row(f"{A16}/{prog}_4step.json", v)):
            refs[f"{b} PTQ"] = r
        if (r := row(f"{A16}/qat_{b}_{prog}_4step.json", v)):
            refs[f"{b} QAT"] = r
    return refs


def main():
    data, missing = {}, []
    for arch in ARCHS:
        runs = {}
        for t in ("lora", "moelora"):
            for kind in ("split", "shared"):
                for method in ("ptq", "qat"):
                    for d in sorted((ROOT / f"finished_ckpt/7_{t}/{kind}/{arch}/{method}").glob("*")):
                        m = NAME.match(d.name)
                        if not m or bool(m["sh"]) != (kind == "shared") or m["typ"].startswith("moe") != (t == "moelora") \
                                or m["method"] != method:
                            continue
                        ev = f"results/eval/stage_7_{t}/runs/{kind}/{d.name}_4step.json"
                        rows = {v: r for v in ("fp16", "fp32") if (r := row(ev, v))}
                        if not rows:
                            missing.append(f"{d.relative_to(ROOT)} "
                                           f"({'trained, no eval' if (d / 'model/done').exists() else 'not finished'})")
                            continue
                        adapter = f"{'moe' if t == 'moelora' else 'lora'} {kind}"
                        if m["n"]:
                            adapter += f" n{m['n']}k{m['k']}r{m['r']}"
                        runs[f"{m['base']} {method.upper()} + {adapter} ({m['dtype']})"] = {
                            "run": d.name, "folder": str(d.relative_to(ROOT)), "base": m["base"], "method": method,
                            "adapter": adapter, "lora_dtype": m["dtype"], "rows": rows}
        data[arch] = {"references": references(arch), "runs": dict(sorted(runs.items()))}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"steps": 4, "split": "test (ground truth)", "models": data,
                                                  "missing": missing}, indent=2) + "\n")
    lines = ["# Stage 7 adapters on W8A16 / W4A16 bases (4 steps, test split, metres)", "",
             "fp16 row = as deployed (int8 / int4 weights, everything else fp16). References have no adapter.", ""]
    for arch, d in data.items():
        lines += [f"## {arch}", "", "| model | row | MB | " + " | ".join(COLS) + " |", "|---|---|---|" + "---|" * len(COLS)]
        for k, r in d["references"].items():
            lines.append(f"| {k} | {r['variant']} | {r['size_mb'] or 0:.2f} | " +
                         " | ".join(f"{r.get(c, float('nan')):.1f}" for c in COLS) + " |")
        for k, e in d["runs"].items():
            for v, r in e["rows"].items():
                lines.append(f"| {k} | {v} | {r['size_mb'] or 0:.2f} | " +
                             " | ".join(f"{r.get(c, float('nan')):.1f}" for c in COLS) + " |")
        lines.append("")
    if missing:
        lines += ["Missing evals:", *[f"- {x}" for x in missing]]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n→ {OUT / 'summary.json'}\n→ {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
