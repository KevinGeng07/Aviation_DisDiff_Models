"""
Aggregate the PTQ and QAT test evals of the 4-step base models (4_256 and GRU3) into two files,
no GPU needed:

    results/eval/stage_6_precision/ptq_4step.json   each model's PTQ sweep (fp32, fp16, bf16, fp8, int8, int4)
    results/eval/stage_6_precision/qat_4step.json   the QAT runs (int8, int4), only those with exactly
                                                    --epochs (default 20) epochs of QAT fine-tuning

Every entry keeps everything eval/precision_eval.py saved for that variant (size_mb, all accuracy
metrics, latency where measured), scored on the test split against the ground-truth trajectories.
QAT entries hold two rows: "qat_weights_fp32" (the QAT weights unrounded) and the deployed
"int8"/"int4" row. The input files (per-run JSONs from eval/precision_eval.py) are listed in PTQ_FILES / QAT_FILES
below and looked up in results/eval/stage_6_precision/runs/, then stage_6_precision/ itself.

Usage (from the repo root, login node is fine):
    python eval/collect_precision.py
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
E = "results/eval/stage_6_precision"

PTQ_FILES = {
    "4_256": "progressive_4_256_a0.5_e20_4step.json",
    "gru3":  "progressive_gru3_1L_256_a0.5_e20_4step.json",
}
QAT_FILES = {
    ("4_256", "int8"): "qat_int8_progressive_4_256_a0.5_e20_4step.json",
    ("4_256", "int4"): "qat_int4_progressive_4_256_a0.5_e20_4step.json",
    ("gru3", "int8"):  "qat_int8_progressive_gru3_1L_256_a0.5_e20_4step.json",
    ("gru3", "int4"):  "qat_int4_progressive_gru3_1L_256_a0.5_e20_4step.json",
}


SEARCH = [f"{E}/runs", E]       # per-run JSONs live in runs/; older ones may still be in E itself


def locate(name):
    """Repo-relative path of the first SEARCH dir holding `name`, or None."""
    return next((f"{d}/{name}" for d in SEARCH if (ROOT / d / name).exists()), None)


def load(path):
    return json.loads((ROOT / path).read_text())


def qat_epochs(folder):
    """(number of distinct epochs, best epoch) from the run's metrics.csv; a run trained twice
    into one folder repeats its rows, so epochs are counted once each."""
    f = ROOT / folder / "metrics.csv"
    if not f.exists():
        return None, None
    rows = {int(r["epoch"]): float(r["val_minfde"]) for r in csv.DictReader(f.open())}
    return len(rows), min(rows, key=rows.get)


def main(args):
    out_dir = ROOT / E

    ptq = {}
    for arch, name in PTQ_FILES.items():
        path = locate(name)
        if path is None:
            print(f"PTQ {arch}: missing {name}")
            continue
        d = load(path)
        ptq[arch] = {"file": path, "folder": d["folder"], "steps": d["steps"], "params": d["params"],
                     "n_windows": d["n_windows"], "n_turning": d["n_turning"], "results": d["results"]}
    (out_dir / "ptq_4step.json").write_text(json.dumps(
        {"split": "test (ground truth)", "steps": 4, "models": ptq}, indent=2))

    qat, skipped = {}, {}
    for (arch, prec), name in QAT_FILES.items():
        path = locate(name)
        if path is None:
            skipped[f"{arch}/{prec}"] = f"missing {name}"
            continue
        d = load(path)
        n_ep, best_ep = qat_epochs(d["folder"])
        if n_ep != args.epochs:
            skipped[f"{arch}/{prec}"] = f"{n_ep} epochs (want {args.epochs}): {d['folder']}"
            continue
        res = d["results"]
        qat.setdefault(arch, {})[prec] = {
            "file": path, "folder": d["folder"], "epochs": n_ep, "best_epoch": best_ep, "steps": d["steps"],
            "results": {"qat_weights_fp32": res.get("fp32"), prec: res.get(prec)}}
    (out_dir / "qat_4step.json").write_text(json.dumps(
        {"split": "test (ground truth)", "steps": 4, "qat_epochs": args.epochs, "models": qat,
         "skipped": skipped}, indent=2))

    print(f"{'':6} {'variant':18} {'MB':>6} {'minADE':>8} {'minFDE':>8} {'minFDE_turn':>12} {'ms/win':>7}")
    for arch, m in ptq.items():
        for v, r in m["results"].items():
            show(f"PTQ {arch}", v, r)
    for arch, precs in qat.items():
        for prec, m in precs.items():
            for v, r in m["results"].items():
                show(f"QAT {arch}", f"{v} (e{m['epochs']})", r)
    for k, why in skipped.items():
        print(f"SKIPPED QAT {k}: {why}")
    print(f"\nwrote {E}/ptq_4step.json and {E}/qat_4step.json")


def show(model, variant, r):
    if not r or "accuracy" not in r:
        return
    a, lat = r["accuracy"], (r.get("latency") or {}).get("ms_per_window")
    print(f"{model:10} {variant:18} {r.get('size_mb', 0):6.2f} {a['minADE']:8.1f} {a['minFDE']:8.1f} "
          f"{a['minFDE_turn']:12.1f} {'' if lat is None else f'{lat:.3f}':>7}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=20, help="keep only QAT runs with this many epochs")
    main(p.parse_args())
