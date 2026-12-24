"""
Collect the stage 7 adapters on the W8A8 / W4A8 QAT bases (savio/stage7_wa.sh) into one table, no GPU:

    results/eval/stage_7_wa/summary.json    per arch: references + every adapter run, both eval rows
    results/eval/stage_7_wa/summary.md      the table (fp16 row = as deployed: non-int parts in fp16)

Runs: finished_ckpt/7_<lora|moelora>/<split|shared>/<arch>/qat/<run>/model, with
    run = [sh]lora_<dtype>_<w8a8|w4a8>_<arch>  |  [sh]moe_n<n>k<k>r<r>_<dtype>_<w8a8|w4a8>_<arch>
and evals in results/eval/stage_7_<lora|moelora>/runs/<split|shared>/<run>_4step.json (rows fp32, fp16).

References (results/eval/stage_6_precision/wa/): fp32 student; PTQ W8A8 / W4A8 (16-bit sensitive layers);
QAT W8A8 / W4A8 bases without an adapter. All numbers: test split, ground truth, metres.

Usage:  python eval/collect_stage7_wa.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WA = "results/eval/stage_6_precision/wa"
OUT = ROOT / "results" / "eval" / "stage_7_wa"
ARCHS = {"4_256": "progressive_4_256_a0.5_e20", "gru3": "progressive_gru3_1L_256_a0.5_e20"}
BASES = {"w8a8": "int8_mixed_wa", "w4a8": "int4_mixed_a8"}      # precision_eval variant of each base
NAME = re.compile(r"^(?P<sh>sh)?(?P<typ>lora|moe_n(?P<n>\d+)k(?P<k>\d+)r(?P<r>\d+))_(?P<dtype>fp32|fp16)_"
                  r"(?P<base>w8a8|w4a8)_(?P<arch>4_256|gru3)$")
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE", "minFDE_turn", "avgFDE_turn")
ADAPTERS = ("lora split", "lora shared", "moe split", "moe shared")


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
    if (r := row(f"{WA}/{prog}_4step.json", "fp32")):
        refs["fp32"] = r
    for b, v in BASES.items():
        for suf, lab in (("", ""), ("_fp16", ", fp16")):
            if (r := row(f"{WA}/{prog}_4step.json", v + suf)):
                refs[f"{b} PTQ{lab}"] = r
            if (r := row(f"{WA}/qat_{b}_mixed_{prog}_4step.json", v + suf)):
                refs[f"{b} QAT{lab}"] = r
    return refs


def main():
    data, missing = {}, []
    for arch in ARCHS:
        runs = {}
        for t in ("lora", "moelora"):
            for kind in ("split", "shared"):
                for d in sorted((ROOT / f"finished_ckpt/7_{t}/{kind}/{arch}/qat").glob("*")):
                    m = NAME.match(d.name)
                    if not m or bool(m["sh"]) != (kind == "shared") or m["typ"].startswith("moe") != (t == "moelora"):
                        continue
                    ev = f"results/eval/stage_7_{t}/runs/{kind}/{d.name}_4step.json"
                    rows = {v: r for v in ("fp32", "fp16") if (r := row(ev, v))}
                    if not rows:
                        missing.append(f"{d.relative_to(ROOT)} ({'trained, no eval' if (d / 'model/done').exists() else 'not finished'})")
                        continue
                    adapter = f"{'moe' if t == 'moelora' else 'lora'} {kind}"
                    if m["n"]:
                        adapter += f" n{m['n']}k{m['k']}r{m['r']}"
                    runs[f"{m['base']} + {adapter} ({m['dtype']})"] = {"run": d.name, "folder": str(d.relative_to(ROOT)),
                                                                       "base": m["base"], "adapter": adapter,
                                                                       "lora_dtype": m["dtype"], "rows": rows}
        data[arch] = {"references": references(arch), "runs": dict(sorted(runs.items()))}

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"steps": 4, "split": "test (ground truth)", "models": data,
                                                  "missing": missing}, indent=2) + "\n")
    cols = ("minADE", "minFDE", "avgFDE", "minFDE_turn")
    lines = ["# Stage 7 adapters on W8A8 / W4A8 QAT bases (4 steps, test split, metres)", "",
             "fp16 row: everything not int8/int4 in fp16 (as deployed). References have no adapter.", ""]
    for arch, d in data.items():
        lines += [f"## {arch}", "", "| model | row | MB | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
        for k, r in d["references"].items():
            lines.append(f"| {k} | {r['variant']} | {r['size_mb'] or 0:.2f} | " + " | ".join(f"{r.get(c, float('nan')):.1f}" for c in cols) + " |")
        for k, e in d["runs"].items():
            for v, r in e["rows"].items():
                lines.append(f"| {k} | {v} | {r['size_mb'] or 0:.2f} | " + " | ".join(f"{r.get(c, float('nan')):.1f}" for c in cols) + " |")
        lines.append("")
    if missing:
        lines += ["Missing evals:", *[f"- {x}" for x in missing]]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n→ {OUT / 'summary.json'}\n→ {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
