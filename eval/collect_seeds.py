"""Mean ± std over training seeds, from the per-seed eval JSONs that savio/multiseed.sh writes.

Reads results/eval/seeds/*.json (eval/evaluate.py output; summary.json is skipped), groups models
by their name without the seed suffix (distill_4_256_a0.5_s43 → distill_4_256_a0.5, and
progressive_4_256_a0.5_e20_s43_4step → progressive_4_256_a0.5_e20_4step; no suffix = seed 42), and
writes
  results/eval/seeds/summary.json   per model: per-seed values and mean / std (ddof 1) / n per metric,
                                    plus each seed's test-set CI half-width (1.96·std/√n_windows)
  results/eval/seeds/summary.md     the table: mean ± std over seeds (n seeds)

Usage:  python eval/collect_seeds.py [--dir results/eval/seeds]
"""
import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ["minADE", "minFDE", "avgADE", "avgFDE", "minFDE_turn", "avgFDE_turn"]
NAME = re.compile(r"^(?P<model>.*?)(?:_s(?P<seed>\d+))?(?P<steps>_\d+step)?$")


def split_name(name):
    m = NAME.match(name)
    return m["model"] + (m["steps"] or ""), int(m["seed"] or 42)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "results" / "eval" / "seeds"))
    args = ap.parse_args()
    d = Path(args.dir)

    runs, settings = {}, None   # model → seed → {metric: value, metric_ci: half-width}
    for f in sorted(d.glob("*.json")):
        if f.name == "summary.json":
            continue
        data = json.loads(f.read_text())
        if settings is None:
            settings = data["settings"]
        elif data["settings"] != settings:
            print(f"WARNING: {f.name} was made with other eval settings: {data['settings']}")
        n = data.get("n_windows") or 0
        for name, res in data.get("results_m", data.get("results", {})).items():
            res = res.get("accuracy", res)
            model, seed = split_name(name)
            if seed in runs.get(model, {}):
                print(f"WARNING: {model} seed {seed} appears twice; keeping {f.name}")
            row = {k: res[k] for k in METRICS if k in res}
            for k in METRICS:
                if f"{k}_std" in res and n:
                    row[f"{k}_ci95"] = 1.96 * res[f"{k}_std"] / math.sqrt(n)
            runs.setdefault(model, {})[seed] = row
    if not runs:
        raise SystemExit(f"No eval JSONs in {d}")

    summary = {}
    for model, seeds in runs.items():
        entry = {"seeds": sorted(seeds), "per_seed": {str(s): seeds[s] for s in sorted(seeds)}}
        for k in METRICS:
            vals = [seeds[s][k] for s in sorted(seeds) if k in seeds[s]]
            if not vals:
                continue
            mean = sum(vals) / len(vals)
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else None
            entry[k] = {"mean": mean, "std": std, "n": len(vals)}
        summary[model] = entry

    def order(m):   # bases first, then each progressive chain by step count
        steps = re.search(r"_(\d+)step$", m)
        return (m.startswith("progressive"), re.sub(r"_\d+step$", "", m), -int(steps[1]) if steps else 0)

    models = sorted(summary, key=order)
    (d / "summary.json").write_text(json.dumps({"eval_settings": settings, "models": summary}, indent=2))

    cols = [k for k in METRICS if any(k in summary[m] for m in models)]
    lines = ["# Test-set metrics over training seeds (metres): mean ± std over seeds (n seeds)", "",
             "| model | seeds | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for m in models:
        e = summary[m]
        cells = []
        for k in cols:
            if k not in e:
                cells.append("–")
            elif e[k]["std"] is None:
                cells.append(f"{e[k]['mean']:.1f} (1)")
            else:
                cells.append(f"{e[k]['mean']:.1f} ± {e[k]['std']:.1f} ({e[k]['n']})")
        lines.append(f"| {m} | {','.join(map(str, e['seeds']))} | " + " | ".join(cells) + " |")
    lines += ["", f"Eval settings: {settings}",
              "std is across training seeds (run-to-run variance); each seed's test-set CI half-width is in summary.json."]
    (d / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n→ {d / 'summary.json'}\n→ {d / 'summary.md'}")


if __name__ == "__main__":
    main()
