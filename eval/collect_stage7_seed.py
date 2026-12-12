"""
Collect a repeat-seed run of the stage 7 adapters (savio/stage7_seed.sh), no GPU needed:

    results/eval/stage_7_seed<SEED>/{split,shared}_{lora,moelora}.json        PTQ base (--method ptq, default)
    results/eval/stage_7_seed<SEED>/{split,shared}_{lora,moelora}_qat.json    QAT base (--method qat)

Runs are found by walking finished_ckpt/7_seed<SEED>/<lora|moelora>/<split|shared>/<arch>/<method>/<run>/model/:
    lora    split   lora_<dtype>_<ptq|qat>_<int8|int4>_<arch>_steps04_a0.5
    lora    shared  sharedlora_<dtype>_<ptq|qat>_…
    moelora split   moelora_n<n>_k<k>_r<r>_<dtype>_<ptq|qat>_…
    moelora shared  sharedmoelora_n<n>_k<k>_r<r>_<dtype>_<ptq|qat>_…
and each run's eval (eval/precision_eval.py, "fp32" row = rounded base + adapter, as deployed) is read
from results/eval/stage_7_seed<SEED>/runs/<lora|moelora>/<split|shared>/<run>_4step.json.

Every config row holds this seed's metrics, the seed 42 run of the same config (same run name, from
results/eval/stage_7_lora/runs or stage_7_moelora/runs) under "seed42", and their mean under "mean".
Each file also has the no-adapter references (fp32, int8 / int4 PTQ or QAT base). Each run's
student_config.json is checked against its name (and the seed in its last.pt is not needed: the
folder tree is per seed); mismatches go under "invalid". All numbers: test split, ground truth.

Usage (from the repo root):
    python eval/collect_stage7_seed.py            # seed 43
    python eval/collect_stage7_seed.py --seed 44
    python eval/collect_stage7_seed.py --seed 43 --method qat
"""
import argparse
import json
import os
import re
from pathlib import Path

from collect_moelora import ROOT, row, run_info
from collect_moelora_full import references

TYPES, KINDS, ARCHS = ("lora", "moelora"), ("split", "shared"), ("4_256", "gru3")
SEED42 = {"lora": "results/eval/stage_7_lora/runs", "moelora": "results/eval/stage_7_moelora/runs"}
BASE_ARCH = {"4_256": "swi_dit", "gru3": "gru_swi_dit_3"}
NAME = re.compile(r"^(?P<shared>shared)?(?P<type>moelora|lora)(?:_n(?P<n>\d+)_k(?P<k>\d+)_r(?P<r>\d+))?"
                  r"_(?P<dtype>fp16|fp32)_(?P<method>ptq|qat)_(?P<prec>int8|int4)_(?P<arch>4_256|gru3)_steps04_a0\.5$")
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE", "minFDE_turn", "avgFDE_turn")
COLS = ("minADE", "minFDE", "avgADE", "avgFDE")
N_FFN, D = 4, 256


def n_params(kind, n, k, r):
    """(total, active per token) deployed adapter weights (MoE: experts + router; LoRA: A + B, rank 16)."""
    copies = N_FFN if kind == "split" else 1
    if n is None:
        return copies * 2 * D * r, copies * 2 * D * r
    return copies * (n * 2 * D * r + D * n), copies * (k * 2 * D * r + D * n)


def check(cfg, m, kind):
    mm = cfg.get("model", {})
    want = {"base_arch": BASE_ARCH[m["arch"]], "lora_dtype": m["dtype"], "lora_shared": kind == "shared",
            "lora_experts": int(m["n"]) if m["n"] else None, "lora_rank": int(m["r"]) if m["r"] else 16}
    if m["k"]:
        want["lora_top_k"] = int(m["k"])
    got = lambda k: mm.get(k, False if k == "lora_shared" else None)
    bad = [f"{k}={got(k)!r} (want {v!r})" for k, v in want.items() if got(k) != v]
    if cfg.get("base_quant") != m["prec"]:
        bad.append(f"base_quant={cfg.get('base_quant')!r} (want {m['prec']!r})")
    if ("6_qat" in str(cfg.get("base_checkpoint", ""))) != (m["method"] == "qat"):
        bad.append(f"base_checkpoint {cfg.get('base_checkpoint')} does not match method {m['method']}")
    return bad


def collect(typ, kind, arch, ckpt, evals, method="ptq"):
    out = {"references": references(arch, method), "configs": {}, "missing": {}, "invalid": {}}
    for run in sorted((ROOT / ckpt / typ / kind / arch / method).glob("*lora_*")):
        m = NAME.match(run.name)
        if (not m or m["type"] != typ or bool(m["shared"]) != (kind == "shared") or m["arch"] != arch
                or m["method"] != method):
            continue
        key = f"{m['prec']}_base+{m['dtype']}_lora"
        cfg_f = run / "model" / "student_config.json"
        if cfg_f.exists() and (bad := check(json.loads(cfg_f.read_text()), m, kind)):
            out["invalid"][key] = {"folder": os.path.relpath(run, ROOT), "problems": bad}
            continue
        ev = f"{evals}/{typ}/{kind}/{run.name}_4step.json"
        r = row(ev)
        if r is None:
            out["missing"][key] = {"folder": os.path.relpath(run, ROOT), "expected_eval": ev,
                                   "trained": (run / "model" / "done").exists()}
            continue
        n, k = (int(m["n"]), int(m["k"])) if m["n"] else (None, None)
        rank = int(m["r"]) if m["r"] else 16
        total, active = n_params(kind, n, k, rank)
        epochs, best = run_info(run / "model")
        cfg = {"run": run.name, "experts": n, "top_k": k, "rank": rank, "lora_dtype": m["dtype"],
               "params_total": total, "params_active": active, "epochs": epochs, "best_epoch": best, **r}
        s42 = row(f"{SEED42[typ]}/{kind}/{run.name}_4step.json")
        if s42:
            cfg["seed42"] = s42
            cfg["mean"] = {c: (r[c] + s42[c]) / 2 for c in METRICS if c in r and c in s42}
        out["configs"][key] = cfg
    return out


def main(args):
    ckpt = args.ckpt_dir or f"finished_ckpt/7_seed{args.seed}"
    evals = args.eval_dir or f"results/eval/stage_7_seed{args.seed}/runs"
    out_dir = Path(args.out_dir or ROOT / "results" / "eval" / f"stage_7_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    for typ in TYPES:
        for kind in KINDS:
            data = {a: collect(typ, kind, a, ckpt, evals, args.method) for a in ARCHS}
            f = out_dir / (f"{kind}_{typ}.json" if args.method == "ptq" else f"{kind}_{typ}_{args.method}.json")
            f.write_text(json.dumps({"seed": args.seed, "adapter": f"{kind} {typ}", "method": args.method, "steps": 4,
                                     "split": "test (ground truth)", "archs": data}, indent=2) + "\n")
            print(f"\n== {f}")
            for arch, b in data.items():
                print(f"  [{arch}] {len(b['configs'])}/4 evaluated, {len(b['missing'])} missing, "
                      f"{len(b['invalid'])} invalid")
                print(f"  {'config':22} {'ep':>6} {'params':>8} " + " ".join(f"{c:>8}" for c in COLS)
                      + f" {'s42 FDE':>8} {'mean FDE':>8}")
                for k, r in {**b["references"], **b["configs"]}.items():
                    ep = f"{r['best_epoch']}/{r['epochs']}" if r.get("epochs") else ""
                    par = f"{r['params_total']:,}" if "params_total" in r else ""
                    s42 = f"{r['seed42']['minFDE']:8.1f}" if "seed42" in r else ""
                    mean = f"{r['mean']['minFDE']:8.1f}" if "mean" in r else ""
                    print(f"  {k:22} {ep:>6} {par:>8} " + " ".join(f"{r[c]:8.1f}" for c in COLS)
                          + f" {s42:>8} {mean:>8}")
                for k, v in b["missing"].items():
                    print(f"  MISSING {k} ({'trained, no eval' if v['trained'] else 'not finished'}): {v['folder']}")
                for k, v in b["invalid"].items():
                    print(f"  INVALID {k}: {v['folder']} {v['problems']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--method", choices=("ptq", "qat"), default="ptq", help="base the adapters were trained on")
    p.add_argument("--ckpt_dir", default=None, help="default finished_ckpt/7_seed<seed>")
    p.add_argument("--eval_dir", default=None, help="default results/eval/stage_7_seed<seed>/runs")
    p.add_argument("--out_dir", default=None, help="default results/eval/stage_7_seed<seed>")
    main(p.parse_args())
