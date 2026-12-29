"""
CKA of the quantized 4-step students against the fp32 student, PTQ vs QAT, at each deployed precision.
Writes only data: results/eval/cka/cka_precision.json (cka_compression.json is not touched).

    precision  variant (precision_eval.build_variant, applied to both)   QAT checkpoint
    w8a16      int8_fp16             every weight matrix int8, rest fp16           6_qat/w8a16/qat_w8a16_<prog>
    w8a8       int8_mixed_wa_fp16    sensitive layers fp16, activations int8       6_qat/w8a8/qat_w8a8_mixed_<prog>
    w4a16      int4_fp16             every weight matrix int4, rest fp16           6_qat/w4a16/qat_w4a16_<prog>
    w4a8       int4_mixed_a8_fp16    sensitive layers fp16, activations int8       6_qat/w4a8/qat_w4a8_mixed_<prog>
    PTQ = the stage 5 4-step student (steps_04) with that variant; sensitive layers = adaLN, time MLPs, input / output.
    a16 and a8 therefore differ in scope as well as activation bits: compare PTQ vs QAT within a precision.

Per architecture and precision:
    fp32_vs_ptq, fp32_vs_qat   main result: which one stays closer to the fp32 features (x = fp32)
    ptq_vs_qat                 secondary: how much the two differ
    qat_minus_ptq              CKA(fp32, QAT) - CKA(fp32, PTQ) at matching sites, paired over window groups
    rel_l2                     ||h_q - h_fp32|| / ||h_fp32|| at matching sites (sums over windows, tokens, features).
                               CKA ignores a uniform scaling and any offset shared by a window's tokens; this doesn't.

Sites, shared inputs x_t (the fp32 model's own Euler trajectory), the CKA estimator and the group-based std / CI are
those of eval/cka_compression.py. Accuracy is copied from the stage 6 eval JSONs. Any missing checkpoint is an error.

Run (repo root, GPU; on Savio: sbatch savio/cka_precision.sh):
    python eval/cka_precision.py
    python eval/cka_precision.py --max_batches 4 --groups 2 --out /tmp/cka_test.json      # quick check
    python eval/cka_precision.py --precs w8a8 w4a8 --pairs qat_w4a8:qat_w8a8 ptq_w4a8:ptq_w8a8 \\
        --out results/eval/cka/cka_cross_precision.json                                   # across precisions
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from cka_compression import (ARCHS, EV, FC, Capture, Sums, accuracy, ffn_sites, gram,   # noqa: E402
                             summarize, t975, test_batches)
from evaluate import load_model, pick_device                                            # noqa: E402
from precision_eval import CastModel, build_variant                                     # noqa: E402

PRECS = {   # precision → (variant, QAT run prefix, stage 6 eval subfolder)
    "w8a16": ("int8_fp16", "qat_w8a16", "a16"),
    "w8a8":  ("int8_mixed_wa_fp16", "qat_w8a8_mixed", "wa"),
    "w4a16": ("int4_fp16", "qat_w4a16", "a16"),
    "w4a8":  ("int4_mixed_a8_fp16", "qat_w4a8_mixed", "wa"),
}


def specs_for(a, precs):
    prog = ARCHS[a]["prog"]
    base = f"{FC}/5_stepwise_distillation/{prog}/model/steps_04"
    s = {"fp32": {"folder": base, "variant": "fp32", "acc": f"{EV}/stage_6_precision/wa/{prog}_4step.json"}}
    for p in precs:
        variant, run, sub = PRECS[p]
        s[f"ptq_{p}"] = {"folder": base, "variant": variant, "acc": f"{EV}/stage_6_precision/{sub}/{prog}_4step.json"}
        s[f"qat_{p}"] = {"folder": f"{FC}/6_qat/{p}/{run}_{prog}/model", "variant": variant,
                         "acc": f"{EV}/stage_6_precision/{sub}/{run}_{prog}_4step.json"}
    return s


def inner(m):
    return m.model if isinstance(m, CastModel) else m


def group_stat(full, g):
    """Full-set value + std / se / t 95% CI over the groups (g: (G, ...))."""
    n = len(g)
    mu = g.mean(0)
    sd = g.std(0, ddof=1) if n > 1 else np.full_like(mu, np.nan)
    h = t975(n) * sd / math.sqrt(n)
    return {"value": full.tolist(), "group_mean": mu.tolist(), "std": sd.tolist(), "se": (sd / math.sqrt(n)).tolist(),
            "ci95_low": (mu - h).tolist(), "ci95_high": (mu + h).tolist()}


def step_stat(full, g):
    """full: (steps, sites), g: (G, steps, sites)."""
    return {"per_step": [group_stat(full[s], g[:, s]) for s in range(len(full))],
            "mean_over_steps": group_stat(full.mean(0), g.mean(1))}


def run_arch(a, args, device):
    specs = specs_for(a, args.precs)
    print(f"\n=== {ARCHS[a]['label']}: {', '.join(args.precs)}", flush=True)
    ref, seed, steps = load_model(ROOT / specs["fp32"]["folder"], "best.pt", device)
    if steps not in (None, 4):
        sys.exit(f"{specs['fp32']['folder']}: expected the 4-step round, got {steps}")
    models = {"fp32": ref}
    for k, s in specs.items():
        if k != "fp32":
            src = ref if k.startswith("ptq_") else load_model(ROOT / s["folder"], "best.pt", device)[0]
            models[k] = build_variant(src, s["variant"], args.group_size)[0].eval()
    sites = ffn_sites(ref)
    for k, m in models.items():
        if ffn_sites(inner(m)) != sites:
            sys.exit(f"{k}: FFN sites {ffn_sites(inner(m))} differ from the reference's {sites}")
    caps = {k: Capture(inner(m), sites, ref.obs_len) for k, m in models.items()}

    comps = {}
    for p in args.precs:
        comps[f"{p}_fp32_vs_ptq"] = ("fp32", f"ptq_{p}")
        comps[f"{p}_fp32_vs_qat"] = ("fp32", f"qat_{p}")
        comps[f"{p}_ptq_vs_qat"] = (f"ptq_{p}", f"qat_{p}")
    for pair in args.pairs:                                     # e.g. qat_w4a8:qat_w8a8 (checked in main)
        X, Y = pair.split(":")
        comps[f"{X}_vs_{Y}"] = (X, Y)
    S, N, G = args.n_steps, len(sites), args.groups
    quant = [k for k in models if k != "fp32"]
    src, n_batches = test_batches(args, seed)
    if n_batches < G:
        sys.exit(f"--groups {G} needs at least {G} batches, got {n_batches}")
    groups = [{c: Sums(S, N) for c in comps} for _ in range(G)]
    err = {k: np.zeros((G, S, N)) for k in quant}               # sum ||h_q - h_fp32||^2
    ref_sq = np.zeros((G, S, N))                                # sum ||h_fp32||^2
    gen = torch.Generator(device=device).manual_seed(args.seed)
    windows, t0, dt = 0, time.time(), 1.0 / S
    with torch.no_grad():
        for bi, (obs, t_rel) in enumerate(src):
            g = min(bi * G // n_batches, G - 1)
            obs, t_rel = obs.to(device), t_rel.to(device)
            B = obs.shape[0]
            x = torch.randn(B, 43, 6, device=device, generator=gen)
            for s in range(S):
                t = torch.full((B,), s * dt, device=device)
                v_ref = None
                for k, m in models.items():
                    v = m(obs, x, t, t_rel)
                    v_ref = v if k == "fp32" else v_ref
                H = {k: [caps[k].out["ffn"][p] for p in sites] for k in models}
                K = {k: [gram(h) for h in hs] for k, hs in H.items()}
                for c, (X, Y) in comps.items():
                    groups[g][c].add(s, K[X], K[Y])
                for i in range(N):
                    r = H["fp32"][i].double()
                    ref_sq[g, s, i] += float((r * r).sum())
                    for k in quant:
                        err[k][g, s, i] += float((H[k][i].double() - r).pow(2).sum())
                x = x + dt * v_ref                              # the fp32 model's own trajectory
            for c in comps:
                groups[g][c].nw += B
            windows += B
            if bi % 20 == 0:
                print(f"  batch {bi + 1}/{n_batches} | {windows} windows | {time.time() - t0:.0f} s", flush=True)
    for cap in caps.values():
        cap.close()

    full = {}
    for c in comps:
        full[c] = Sums(S, N)
        for gr in groups:
            full[c] += gr[c]
    out_comps = {c: {"x": X, "y": Y, **summarize(full[c], [gr[c] for gr in groups])} for c, (X, Y) in comps.items()}

    d = np.arange(N)
    diag = lambda sums: sums.cka()[:, d, d]                      # (steps, sites)
    delta = {}
    for p in args.precs:
        q, t_ = f"{p}_fp32_vs_qat", f"{p}_fp32_vs_ptq"
        delta[p] = step_stat(diag(full[q]) - diag(full[t_]), np.stack([diag(gr[q]) - diag(gr[t_]) for gr in groups]))
    rel = {k: step_stat(np.sqrt(e.sum(0) / ref_sq.sum(0)), np.sqrt(e / ref_sq)) for k, e in err.items()}

    for p in args.precs:
        for m in ("ptq", "qat"):
            c = out_comps[f"{p}_fp32_vs_{m}"]["mean_over_steps"]["diag"]["cka"]
            r = rel[f"{m}_{p}"]["mean_over_steps"]["value"]
            print(f"  {p:5s} {m}  CKA to fp32, FFN 1-{N}: " + "  ".join(f"{v:.4f}" for v in c) +
                  "   rel L2: " + "  ".join(f"{v:.3f}" for v in r))
    return {"label": ARCHS[a]["label"], "split_seed": seed, "n_windows": windows, "sites": sites,
            "steps_t": [s * dt for s in range(S)],
            "models": {k: {"folder": s["folder"], "variant": s["variant"], "accuracy": accuracy([s["acc"]], s["variant"])}
                       for k, s in specs.items()},
            "comparisons": out_comps, "qat_minus_ptq": delta, "rel_l2": rel}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=list(ARCHS), choices=list(ARCHS))
    p.add_argument("--precs", nargs="+", default=list(PRECS), choices=list(PRECS))
    p.add_argument("--pairs", nargs="*", default=[], metavar="X:Y",
                   help="extra comparisons between any two loaded models (fp32, ptq_<prec>, qat_<prec>; <prec> in "
                        "--precs), e.g. qat_w4a8:qat_w8a8 → comparisons[qat_w4a8_vs_qat_w8a8], rows = X, columns = Y")
    p.add_argument("--group_size", type=int, default=64, help="int4 weights: inputs per scale")
    p.add_argument("--n_steps", type=int, default=4)
    p.add_argument("--groups", type=int, default=20, help="contiguous test-window groups for the std / CI")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_batches", type=int, default=0, help="0 = whole test set")
    p.add_argument("--seed", type=int, default=0, help="noise seed of the fp32 trajectories")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    p.add_argument("--out", default=str(ROOT / "results" / "eval" / "cka" / "cka_precision.json"))
    p.add_argument("--synthetic", type=int, default=0, help="smoke test: N random batches instead of the test set")
    args = p.parse_args()

    names = list(specs_for(args.archs[0], args.precs))
    for pair in args.pairs:
        xy = pair.split(":")
        if len(xy) != 2 or any(k not in names for k in xy):
            p.error(f"--pairs {pair}: expected X:Y with X, Y in {', '.join(names)}")

    need = {s["folder"] for a in args.archs for s in specs_for(a, args.precs).values()}
    missing = sorted(f for f in need if not (ROOT / f / "best.pt").is_file())
    if missing:
        sys.exit("Missing best.pt in:\n  " + "\n  ".join(missing))
    device = pick_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False          # true fp32 reference
    torch.backends.cudnn.allow_tf32 = False

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"settings": {k: v for k, v in vars(args).items() if k not in ("out", "nc_path", "num_workers")},
           "variants": {q: PRECS[q][0] for q in args.precs}, "archs": {}}
    for a in args.archs:
        doc["archs"][ARCHS[a]["name"]] = run_arch(a, args, device)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2))
        tmp.replace(out)
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
