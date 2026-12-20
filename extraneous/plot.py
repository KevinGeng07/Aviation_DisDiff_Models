"""
Per-epoch validation curves of the extraneous sweep, from extraneous/runs/*/model/val_metrics.csv.
One panel per metric (val loss, loss_gt, loss_kd, min/avg/max ADE/FDE, minFDE_turn): one
line per run (colour = optimizer, line style = init) with its 95% CI band.

    python extraneous/plot.py                       # → extraneous/results/val_curves.png
    python extraneous/plot.py --from_epoch 10       # zoom in past the first epochs
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

HERE = Path(__file__).resolve().parent
PANELS = ("loss", "loss_gt", "loss_kd", "minADE", "minFDE", "minFDE_turn",
          "avgADE", "avgFDE", "maxADE", "maxFDE")
COLORS = {"adamw": "#2a6fdb", "muon": "#d9480f", "mars": "#2b8a3e"}
STYLES = {"default": ":", "xavier": "-", "kaiming": "--", "orthogonal": "-."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default=str(HERE / "runs"))
    p.add_argument("--out", default=str(HERE / "results" / "val_curves.png"))
    p.add_argument("--from_epoch", type=int, default=1)
    args = p.parse_args()

    runs = {}
    for f in sorted(Path(args.runs).glob("*/model/val_metrics.csv")):
        with open(f, newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if int(r["epoch"]) >= args.from_epoch]
        if rows:
            runs[f.parent.parent.name] = rows
    if not runs:
        raise SystemExit(f"no val_metrics.csv under {args.runs}")

    ncol = 5
    fig, axes = plt.subplots(2, ncol, figsize=(4 * ncol, 7), sharex=True)
    for ax, m in zip(axes.flat, PANELS):
        for name, rows in runs.items():
            init, _, opt = name.partition("_")
            ep = [int(r["epoch"]) for r in rows]
            y = [float(r[m]) if r.get(m) else float("nan") for r in rows]
            ci = [float(r[f"{m}_ci95"]) if r.get(f"{m}_ci95") else 0.0 for r in rows]
            c = COLORS.get(opt, "gray")
            ax.plot(ep, y, STYLES.get(init, "-"), color=c, lw=1.3, label=name)
            ax.fill_between(ep, [a - b for a, b in zip(y, ci)], [a + b for a, b in zip(y, ci)],
                            color=c, alpha=0.08, lw=0)
        ax.set_title(m + (" (m)" if not m.startswith("loss") else ""), fontsize=10)
        ax.grid(alpha=0.25)
    for ax in axes[-1]:
        ax.set_xlabel("epoch")
    axes.flat[0].legend(fontsize=7, ncol=1)
    fig.suptitle("Extraneous sweep: validation (2,048 fixed windows, K = 20, 20 steps), mean ± 95% CI")
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
