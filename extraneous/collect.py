"""
Collect the extraneous sweep: test results (extraneous/results/<name>.json/.npz from
eval_test.py) and the per-epoch validation curves (extraneous/runs/<name>/model/val_metrics.csv).

Writes extraneous/results/summary.json and summary.md (also printed):
  1. test metrics per run (mean ± 95% CI over windows, std)
  2. paired differences vs. the reference run (same test windows, same sampling noise),
     with 95% bootstrap CIs; * = CI excludes 0
  3. validation summary: final-epoch val loss / minADE / minFDE (± std), best val minFDE and
     its epoch, first epoch within 1% of that run's best val minFDE

No GPU needed:  python extraneous/collect.py
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE", "maxADE", "maxFDE", "minFDE_turn", "avgFDE_turn")


def paired(a, b, n_boot, rng, chunk=50):
    """mean(a - b) and its 95% bootstrap CI (resampling windows)."""
    d = (a.astype(np.float64) - b.astype(np.float64))
    means = []
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, d.size, size=(min(chunk, n_boot - s), d.size))
        means.append(d[idx].mean(1))
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(d.mean()), [float(lo), float(hi)]


def series(arrays, m):
    if m.endswith("_turn"):
        return arrays[m.replace("_turn", "")][arrays["turning"].astype(bool)]
    return arrays[m]


def val_summary(csv_path):
    with open(csv_path, newline="") as f:
        rows = [r for r in csv.DictReader(f)]
    if not rows:
        return None
    fl = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else float("nan")
    last = rows[-1]
    fde = np.array([fl(r, "minFDE") for r in rows])
    best = int(np.nanargmin(fde))
    within = int(np.argmax(fde <= fde[best] * 1.01))
    return {"epochs": len(rows), "final_epoch": int(last["epoch"]),
            **{f"final_{m}": fl(last, m) for m in ("loss", "loss_gt", "loss_kd", "minADE", "minFDE", "avgFDE", "maxFDE")},
            **{f"final_{m}_std": fl(last, f"{m}_std") for m in ("loss", "minADE", "minFDE")},
            "best_val_minFDE": float(fde[best]), "best_epoch": int(rows[best]["epoch"]),
            "epoch_within_1pct": int(rows[within]["epoch"])}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default=str(HERE / "results"))
    p.add_argument("--runs", default=str(HERE / "runs"))
    p.add_argument("--ref", default="reference")
    p.add_argument("--n_boot", type=int, default=1000)
    args = p.parse_args()
    res_dir, runs_dir = Path(args.results), Path(args.runs)

    results = {}
    for j in sorted(res_dir.glob("*.json")):
        if j.name == "summary.json":
            continue
        d = json.loads(j.read_text())
        if "test" in d:
            results[d["name"]] = d
    names = sorted(results, key=lambda n: (n != args.ref, n))
    vals = {d.name: val_summary(d / "model" / "val_metrics.csv")
            for d in sorted(runs_dir.glob("*")) if (d / "model" / "val_metrics.csv").exists()}

    rng = np.random.default_rng(0)
    diffs = {}
    if args.ref in results and (res_dir / f"{args.ref}.npz").exists():
        ref = np.load(res_dir / f"{args.ref}.npz")
        for n in names:
            if n == args.ref or not (res_dir / f"{n}.npz").exists():
                continue
            a = np.load(res_dir / f"{n}.npz")
            if a["minFDE"].shape != ref["minFDE"].shape or (a["turning"] != ref["turning"]).any():
                print(f"WARNING: {n} was scored on other windows than {args.ref}; no paired test")
                continue
            diffs[n] = {}
            for m in METRICS:
                d, ci = paired(series(a, m), series(ref, m), args.n_boot, rng)
                diffs[n][m] = {"diff": d, "ci95": ci, "sig": bool(ci[0] > 0 or ci[1] < 0)}

    md = ["# Extraneous sweep: FFN init × optimizer (4_256, 20 steps, K = 20)", ""]
    if results:
        any_r = results[names[0]]["test"]
        md += [f"Test set: {any_r['n_windows']:,} windows ({any_r['n_turn']:,} turning). "
               "Mean ± 95% CI half-width, metres.", "",
               "| Run | epoch | " + " | ".join(METRICS) + " |",
               "|---|---:|" + "---:|" * len(METRICS)]
        for n in names:
            t = results[n]["test"]
            md.append(f"| {n} | {results[n].get('epoch')} | "
                      + " | ".join(f"{t[m]['mean']:.1f} ± {t[m]['ci95']:.1f}" for m in METRICS) + " |")
        md += ["", "Std over windows:", "", "| Run | " + " | ".join(METRICS) + " |",
               "|---|" + "---:|" * len(METRICS)]
        for n in names:
            t = results[n]["test"]
            md.append(f"| {n} | " + " | ".join(f"{t[m]['std']:.0f}" for m in METRICS) + " |")
    if diffs:
        md += ["", f"## Paired Δ vs {args.ref} (test, 95% bootstrap CI; * = significant)", "",
               "| Run | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
        for n, dd in diffs.items():
            md.append(f"| {n} | " + " | ".join(
                f"{dd[m]['diff']:+.1f} [{dd[m]['ci95'][0]:+.1f}, {dd[m]['ci95'][1]:+.1f}]{'*' if dd[m]['sig'] else ''}"
                for m in METRICS) + " |")
    if vals:
        md += ["", "## Validation (2,048 fixed windows, per epoch)", "",
               "| Run | epochs | final loss ± std | final minADE ± std | final minFDE ± std | final avgFDE | final maxFDE | best minFDE (epoch) | within 1% at |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for n, v in vals.items():
            if v is None:
                continue
            md.append(f"| {n} | {v['epochs']} | {v['final_loss']:.4f} ± {v['final_loss_std']:.4f} | "
                      f"{v['final_minADE']:.1f} ± {v['final_minADE_std']:.0f} | {v['final_minFDE']:.1f} ± {v['final_minFDE_std']:.0f} | "
                      f"{v['final_avgFDE']:.1f} | {v['final_maxFDE']:.1f} | {v['best_val_minFDE']:.1f} ({v['best_epoch']}) | "
                      f"{v['epoch_within_1pct']} |")
    if not (results or vals):
        md.append("No results yet.")

    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "summary.json").write_text(json.dumps(
        {"ref": args.ref, "test": {n: results[n]["test"] for n in names}, "paired_vs_ref": diffs,
         "val": vals}, indent=2))
    (res_dir / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\n→ {res_dir / 'summary.json'}, {res_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
