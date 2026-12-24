"""
CKA (centered kernel alignment) + test-set accuracy for the 2 × 4 compression figure. Writes only the data
(results/eval/cka/cka_compression.json); draw the figure yourself from it.

    2 rows × 4 columns (columns: 4_256, 4_256, GRU3, GRU3; e20 progressive runs, 4-step, training seed 42)
    row 1    int8 PTQ vs int8 QAT, int4 PTQ vs int4 QAT     FFN outputs of the main network, PTQ model vs QAT model
    row 2    LoRA split vs shared, MoE-LoRA split vs shared  adapter outputs at every FFN, split vs shared
    (adapters on the int4 PTQ base, fp16, by default; MoE split n8 k4 r16, shared n12 k6 r16)
    Nothing is compared against fp32: the fp32 4-step model only supplies the common inputs (below).

Sites: the 4 FFNs (SwiGLU) of each model, which are exactly where the adapters attach.
    SWI_DiT 4_256  blocks.0.ff … blocks.3.ff          (one FFN after each of the 4 attention layers)
    GRU3 1L_256    blocks.0.ff (GRU block), blocks.1.ff_1, ff_2, ff_3 (transformer block)
    FFN output     = the SwiGLU's output
    adapter output = scale · B(A(h)) of LoRA, or the MoE-LoRA mixture, at that site. A shared adapter is one
                     module called at all 4 sites; its output is recorded separately per site.

Inputs: every model gets exactly the same inputs (so both sides of a comparison see the same x_t): the test windows, and at each of the 4 Euler steps the
state x_t of the fp32 reference model's own trajectory (one noise draw per window, fixed seed). Inside a
model the activations at a site still depend on that model's own upstream layers, as when deployed.
Tokens: the 43 future tokens (observation tokens can't see x_t, so they repeat across steps).

CKA: minibatch linear CKA of github.com/RistoAle97/centered-kernel-alignment (ckatorch.core.cka_batch;
Nguyen, Raghu & Kornblith 2021). Per window, the 43 tokens are the samples, K = X Xᵀ and L = Y Yᵀ are
43 × 43 Gram matrices, HSIC_1 = unbiased HSIC, and
    CKA = Σ HSIC_1(K, L) / sqrt(Σ HSIC_1(K, K) · Σ HSIC_1(L, L)),   Σ over the test windows.
Re-implemented here (matches ckatorch.core.cka_batch to float64 precision); ckatorch's CKA class can't feed
both models the reference's x_t, keeps only the last batch of each epoch, and rejects 2-D outputs.
    per step   CKA at each Euler step separately (t = 0, 0.25, 0.5, 0.75)
    mean       equal-weight mean of the 4 per-step values (each step adds dt · v to the sample, so the
               steps count equally; pooling the sums instead would weight steps by activation variance)
    diag       site i vs site i (4 values)   matrix   site i vs site j (4 × 4; row = x, column = y)
Uncertainty: the test windows (loader order, so roughly whole aircraft) are cut into G contiguous groups and
every number is also computed per group: std across groups, se = std/√G, t 95% CI around the group mean
(same batch-means idea as the latency CIs). Matrices carry std too.

Accuracy (mean ± std over test windows, K = 20) is read from the existing eval JSONs, nothing re-sampled:
    fp32 / PTQ   results/eval/stage_6_precision/runs/<progressive run>_4step.json   results[fp32|int8|int4]
    QAT          …/stage_6_precision[/runs]/qat_<q>_<progressive run>_4step.json    results[<q>] (deployed)
    adapters     results/eval/stage_7_<lora|moelora>/runs/<split|shared>/<run>_4step.json   results[fp32]

Run (repo root, GPU):
    python eval/cka_compression.py
    python eval/cka_compression.py --adapter_method qat --adapter_quant int8 --adapter_dtype fp32
    python eval/cka_compression.py --archs gru3 --groups 20
Models whose checkpoint is missing are skipped and listed under "missing".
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
from evaluate import load_model, pick_device          # noqa: E402
from precision_eval import build_variant               # noqa: E402
from models.registry import build_model                # noqa: E402

FC = "finished_ckpt"
OLD = {"qat": "OLD_qat"}   # weight-only QAT adapters, archived by savio/archive_stage7_qat.sh
EV = "results/eval"
ARCHS = {
    "4_256": {"name": "swi_dit_4_256", "label": "SWI_DiT 4_256", "prog": "progressive_4_256_a0.5_e20",
              "random_cfg": "configs/students/swi_dit_4L_256.json"},
    "gru3":  {"name": "gru3_1L_256",   "label": "GRU3 1L_256",   "prog": "progressive_gru3_1L_256_a0.5_e20",
              "random_cfg": "configs/students/gru3_1L_256.json"},
}
METRICS = ("minADE", "minFDE", "avgADE", "avgFDE")
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262, 11: 2.228,
        12: 2.201, 13: 2.179, 14: 2.160, 15: 2.145, 16: 2.131, 17: 2.120, 18: 2.110, 19: 2.101, 20: 2.093,
        25: 2.064, 30: 2.045, 40: 2.023, 50: 2.010}


def t975(n):
    return T975.get(n) or T975[min((k for k in T975 if k >= n), default=50)]


# ── models and panels ───────────────────────────────────────────────────────
def model_specs(a, args):
    """Every model of one row: key → {folder, variant (rounding applied at load), accuracy file + row}."""
    prog = ARCHS[a]["prog"]
    base = f"{FC}/5_stepwise_distillation/{prog}/model/steps_04"
    ptq_json = [f"{EV}/stage_6_precision/runs/{prog}_4step.json", f"{EV}/stage_6_precision/{prog}_4step.json"]
    m, q, dt = args.adapter_method, args.adapter_quant, args.adapter_dtype
    tail = f"{dt}_{m}_{q}_{a}_steps04_a0.5"
    n1, k1, r1 = args.split_moe.split(":")
    n2, k2, r2 = args.shared_moe.split(":")
    s = {"fp32": {"label": "fp32 (reference)", "folder": base, "variant": "fp32", "acc": ptq_json, "acc_row": "fp32"}}
    for p in ("int8", "int4"):
        s[f"ptq_{p}"] = {"label": f"{p} PTQ", "folder": base, "variant": p, "acc": ptq_json, "acc_row": p}
        qf = f"qat_{p}_{prog}"
        s[f"qat_{p}"] = {"label": f"{p} QAT", "folder": f"{FC}/6_qat/OLD_intX/{qf}/model", "variant": p,
                         "acc": [f"{EV}/stage_6_precision/runs/{qf}_4step.json", f"{EV}/stage_6_precision/{qf}_4step.json"],
                         "acc_row": p}
    for key, typ, kind, run, lab in (
            ("lora_split", "lora", "split", f"lora_{tail}", "LoRA r16, split (one per FFN)"),
            ("lora_shared", "lora", "shared", f"sharedlora_{tail}", "LoRA r16, shared (one for all FFNs)"),
            ("moe_split", "moelora", "split", f"moelora_n{n1}_k{k1}_r{r1}_{tail}", f"MoE-LoRA n{n1} k{k1} r{r1}, split"),
            ("moe_shared", "moelora", "shared", f"sharedmoelora_n{n2}_k{k2}_r{r2}_{tail}", f"MoE-LoRA n{n2} k{k2} r{r2}, shared")):
        s[key] = {"label": f"{lab}, on the {q} {m.upper()} base ({dt})", "folder": f"{FC}/7_{typ}/{kind}/{a}/{OLD.get(m, m)}/{run}/model",
                  "variant": "fp32", "acc": [f"{EV}/stage_7_{typ}/runs/{kind}/{OLD.get(m, m)}/{run}_4step.json"
                                            if m in OLD else f"{EV}/stage_7_{typ}/runs/{kind}/{run}_4step.json"], "acc_row": "fp32",
                  "run": run}
    return s


# comparison: key → (x = (model, activation), y = (model, activation)); activation = "ffn" | "adapter"
COMPARISONS = {
    "int8_ptq_vs_qat": (("ptq_int8", "ffn"), ("qat_int8", "ffn")),
    "int4_ptq_vs_qat": (("ptq_int4", "ffn"), ("qat_int4", "ffn")),
    "lora_split_vs_shared": (("lora_split", "adapter"), ("lora_shared", "adapter")),
    "moe_split_vs_shared": (("moe_split", "adapter"), ("moe_shared", "adapter")),
}
TITLES = {"int8_ptq_vs_qat": "int8: PTQ vs QAT (FFN outputs)", "int4_ptq_vs_qat": "int4: PTQ vs QAT (FFN outputs)",
          "lora_split_vs_shared": "LoRA: split vs shared (adapter outputs)",
          "moe_split_vs_shared": "MoE-LoRA: split vs shared (adapter outputs)"}
# 2 × 4 grid: row 1 quantization, row 2 adapters; columns = 4_256 then GRU3
GRID = [[("4_256", "int8_ptq_vs_qat"), ("4_256", "int4_ptq_vs_qat"), ("gru3", "int8_ptq_vs_qat"), ("gru3", "int4_ptq_vs_qat")],
        [("4_256", "lora_split_vs_shared"), ("4_256", "moe_split_vs_shared"),
         ("gru3", "lora_split_vs_shared"), ("gru3", "moe_split_vs_shared")]]


# ── accuracy from the eval JSONs ────────────────────────────────────────────
def accuracy(paths, row):
    f = next((ROOT / p for p in paths if (ROOT / p).exists()), None)
    if f is None:
        return None
    d = json.loads(f.read_text())
    r = d["results"].get(row)
    if not r:
        return None
    a, n = r["accuracy"], d["n_windows"]
    out = {"source": str(f.relative_to(ROOT)), "row": row, "n_windows": n}
    for m in METRICS + ("minFDE_turn", "avgFDE_turn"):
        if m in a:
            sd = a.get(f"{m}_std")
            nn_ = d.get("n_turning") if m.endswith("_turn") else n
            out[m] = {"mean": a[m], "std": sd,
                      "ci95": None if sd is None or not nn_ else
                      [a[m] - 1.96 * sd / math.sqrt(nn_), a[m] + 1.96 * sd / math.sqrt(nn_)]}
    return out


# ── loading ─────────────────────────────────────────────────────────────────
def load(key, spec, device, args, ref):
    folder = ROOT / spec["folder"]
    if key.startswith("ptq_"):                                            # PTQ = the reference, rounded
        return build_variant(ref, spec["variant"], args.group_size)[0].eval()
    if args.random_weights:                                               # smoke tests only
        cfg = json.loads((folder / "student_config.json").read_text())
        torch.manual_seed(len(key))
        model = build_model(cfg).to(device)
        with torch.no_grad():                                             # adapters start at B = 0: make them non-zero
            for n, p in model.named_parameters():
                if ".lora." in n:
                    p.normal_(0, 0.05)
    else:
        model, _, _ = load_model(folder, "best.pt", device)
        cfg_p = folder / "student_config.json"
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        if cfg.get("base_quant") and hasattr(model, "quantize_base"):     # idempotent: the saved base is already rounded
            model.quantize_base(cfg["base_quant"], cfg.get("base_group_size", 64))
    if spec["variant"] != "fp32":
        model = build_variant(model, spec["variant"], args.group_size)[0]
    return model.eval()


def ffn_sites(m):
    """Paths of the FFNs: plain SwiGLU, or SwiGLU wrapped by LoRA_MLP / MoE_LoRA (same path)."""
    return [f"blocks.{i}.{n}" for i, b in enumerate(m.blocks) for n, c in b.named_children()
            if type(c).__name__ in ("SwiGLU", "LoRA_MLP", "MoE_LoRA")]


class Capture:
    """Forward hooks storing, per site, the future-token output of the FFN and (adapter models) of the adapter."""

    def __init__(self, model, sites, obs_len):
        self.out, self.h, self.L, self.site = {"ffn": {}, "adapter": {}}, [], obs_len, None
        adapters = {}
        for p in sites:
            mod = model.get_submodule(p)
            self.h.append(mod.register_forward_pre_hook(lambda m, i, k=p: setattr(self, "site", k)))
            self.h.append(mod.register_forward_hook(lambda m, i, o, k=p: self._put("ffn", k, o)))
            if hasattr(mod, "lora"):
                adapters[id(mod.lora)] = mod.lora           # a shared adapter appears once and fires at every site
        for ad in adapters.values():
            self.h.append(ad.register_forward_hook(lambda m, i, o: self._put("adapter", self.site, o)))

    def _put(self, what, k, x):
        x = x[0] if isinstance(x, tuple) else x
        self.out[what][k] = x[:, self.L:, :].detach().float()      # (B, 43, d)

    def close(self):
        for h in self.h:
            h.remove()


# ── minibatch CKA (ckatorch.core.cka_batch) ─────────────────────────────────
def gram(x):
    return torch.bmm(x, x.transpose(1, 2)).double()           # (B, 43, 43)


def hsic1(K, L):
    """Unbiased HSIC per window (ckatorch.hsic.hsic1); K, L: (B, n, n) → (B,)."""
    n = K.shape[-1]
    K, L = K.clone(), L.clone()
    K.diagonal(dim1=1, dim2=2).zero_()
    L.diagonal(dim1=1, dim2=2).zero_()
    a = (K * L).sum((1, 2))
    b = K.sum((1, 2)) * L.sum((1, 2)) / ((n - 1) * (n - 2))
    c = 2.0 / (n - 2) * (K.sum(2) * L.sum(2)).sum(1)          # 1ᵀ K L 1 for symmetric K, L
    return (a + b - c) / (n * (n - 3))


class Sums:
    """Σ HSIC_1 per (step, site i, site j) for one comparison: xy[s, i, j], xx[s, i], yy[s, j]."""

    def __init__(self, n_steps, n_sites):
        self.xy = np.zeros((n_steps, n_sites, n_sites))
        self.xx = np.zeros((n_steps, n_sites))
        self.yy = np.zeros((n_steps, n_sites))
        self.nw = 0

    def add(self, s, KX, KY):                                  # KX, KY: lists over sites of (B, 43, 43)
        for i, kx in enumerate(KX):
            self.xx[s, i] += float(hsic1(kx, kx).sum())
            for j, ky in enumerate(KY):
                self.xy[s, i, j] += float(hsic1(kx, ky).sum())
        for j, ky in enumerate(KY):
            self.yy[s, j] += float(hsic1(ky, ky).sum())

    def __iadd__(self, o):
        self.xy += o.xy; self.xx += o.xx; self.yy += o.yy; self.nw += o.nw
        return self

    def cka(self):                                             # (steps, sites, sites)
        den = np.sqrt(self.xx[:, :, None] * self.yy[:, None, :])
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, self.xy / den, np.nan)


def summarize(full, groups):
    """Full-test-set CKA + std / se / CI over groups, per step and for the equal-weight step mean."""
    F = full.cka()                                             # (S, n, n)
    Gs = np.stack([g.cka() for g in groups if g.nw])           # (G, S, n, n)
    G = len(Gs)

    def stat(v_full, v_groups):
        mu = v_groups.mean(0)
        sd = v_groups.std(0, ddof=1) if G > 1 else np.full_like(mu, np.nan)
        se = sd / math.sqrt(G)
        h = t975(G) * se
        return {"cka": v_full.tolist(), "group_mean": mu.tolist(), "std": sd.tolist(), "se": se.tolist(),
                "ci95_low": (mu - h).tolist(), "ci95_high": (mu + h).tolist()}

    def block(Fm, Gm):                                         # Fm: (n, n), Gm: (G, n, n)
        idx = np.arange(Fm.shape[0])
        return {"diag": stat(Fm[idx, idx], Gm[:, idx, idx]), "matrix": stat(Fm, Gm)}

    return {"per_step": [block(F[s], Gs[:, s]) for s in range(F.shape[0])],
            "mean_over_steps": block(F.mean(0), Gs.mean(1)),
            "n_groups": G, "n_windows": full.nw}


# ── data ────────────────────────────────────────────────────────────────────
def test_batches(args, seed):
    if args.synthetic:
        g = torch.Generator().manual_seed(0)
        out = [(torch.randn(args.batch_size, 43, 6, generator=g), torch.randn(args.batch_size, 86, generator=g))
               for _ in range(args.synthetic)]
        return out, len(out)
    from DataLoaders.ADSBdataset import get_dataloaders
    _, _, test = get_dataloaders(args.nc_path, batch_size=args.batch_size, seed=seed, num_workers=args.num_workers)
    n = min(len(test), args.max_batches or len(test))

    def gen():
        for i, b in enumerate(test):
            if i >= n:
                return
            yield b["obs"], b["t_rel"]
    return gen(), n


# ── one row ─────────────────────────────────────────────────────────────────
def run_arch(a, args, device):
    specs = model_specs(a, args)
    found = {k: s for k, s in specs.items() if (ROOT / s["folder"]).is_dir()}
    missing = {k: s["folder"] for k, s in specs.items() if k not in found}
    if "fp32" not in found and not args.random_weights:
        print(f"{a}: reference {specs['fp32']['folder']} missing; skipping row")
        return None
    ok = lambda m: m in found or (args.random_weights and m.startswith(("fp32", "ptq")))
    comps = {c: xy for c, xy in COMPARISONS.items() if all(ok(m) for m, _ in xy)}
    # the fp32 model is never compared: it only drives the shared inputs (its Euler trajectory x_t)
    print(f"\n=== {ARCHS[a]['label']}: comparisons {list(comps)} | missing models {list(missing) or 'none'}", flush=True)

    seed = 42
    if args.random_weights:
        torch.manual_seed(0)
        ref = build_model(json.loads((ROOT / ARCHS[a]["random_cfg"]).read_text())).to(device).eval()
    else:
        ref, seed, steps = load_model(ROOT / specs["fp32"]["folder"], "best.pt", device)
        if steps not in (None, 4):
            sys.exit(f"{specs['fp32']['folder']}: expected the 4-step round, got {steps}")
    sites = ffn_sites(ref)
    need = sorted({m for xy in comps.values() for m, _ in xy})
    models = {"fp32": ref, **{k: load(k, specs[k], device, args, ref) for k in need if k != "fp32"}}
    for k, m in models.items():
        if ffn_sites(m) != sites:
            sys.exit(f"{k}: FFN sites {ffn_sites(m)} differ from the reference's {sites}")
    caps = {k: Capture(m, sites, ref.obs_len) for k, m in models.items() if k != "fp32"}

    S = args.n_steps
    groups = [{c: Sums(S, len(sites)) for c in comps} for _ in range(args.groups)]
    gen = torch.Generator(device=device).manual_seed(args.seed)
    src, n_batches = test_batches(args, seed)
    windows, t0, dt = 0, time.time(), 1.0 / S
    with torch.no_grad():
        for bi, (obs, t_rel) in enumerate(src):
            g = min(bi * args.groups // n_batches, args.groups - 1)
            obs, t_rel = obs.to(device), t_rel.to(device)
            B = obs.shape[0]
            x = torch.randn(B, 43, 6, device=device, generator=gen)
            for s in range(S):
                t = torch.full((B,), s * dt, device=device)
                grams, v_ref = {}, None
                for k, m in models.items():
                    v = m(obs, x, t, t_rel)
                    if k == "fp32":
                        v_ref = v
                    for what in ("ffn", "adapter"):
                        if k in caps and caps[k].out[what]:
                            grams[(k, what)] = [gram(caps[k].out[what][p]) for p in sites]
                for c, (X, Y) in comps.items():
                    groups[g][c].add(s, grams[X], grams[Y])
                x = x + dt * v_ref                                 # the reference's own trajectory
            for c in comps:
                groups[g][c].nw += B
            windows += B
            if bi % 20 == 0:
                print(f"  batch {bi + 1}/{n_batches} | {windows} windows | {time.time() - t0:.0f} s", flush=True)
    for cap in caps.values():
        cap.close()

    out_comps = {}
    for c, (X, Y) in comps.items():
        full = Sums(S, len(sites))
        for gr in groups:
            full += gr[c]
        out_comps[c] = {"x": {"model": X[0], "activation": X[1]}, "y": {"model": Y[0], "activation": Y[1]},
                        "sites": sites, "steps_t": [s * dt for s in range(S)],
                        **summarize(full, [gr[c] for gr in groups])}
    out_models = {k: {"label": s["label"], "folder": s["folder"], "variant": s["variant"], "available": k in found,
                      "accuracy": accuracy(s["acc"], s["acc_row"])} for k, s in specs.items()}
    return {"label": ARCHS[a]["label"], "name": ARCHS[a]["name"], "reference": specs["fp32"]["folder"],
            "split_seed": seed, "n_windows": windows, "sites": sites, "missing": missing,
            "models": out_models, "comparisons": out_comps}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=list(ARCHS), choices=list(ARCHS))
    p.add_argument("--adapter_method", default="ptq", choices=("ptq", "qat"))
    p.add_argument("--adapter_quant", default="int4", choices=("int8", "int4"))
    p.add_argument("--adapter_dtype", default="fp16", choices=("fp32", "fp16"))
    p.add_argument("--split_moe", default="8:4:16", help="experts:top_k:rank of the split MoE-LoRA run")
    p.add_argument("--shared_moe", default="12:6:16")
    p.add_argument("--group_size", type=int, default=64)
    p.add_argument("--n_steps", type=int, default=4)
    p.add_argument("--groups", type=int, default=20, help="contiguous test-window groups for the std / CI")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--max_batches", type=int, default=0, help="0 = whole test set")
    p.add_argument("--seed", type=int, default=0, help="noise seed of the reference trajectories")
    p.add_argument("--device", default="cuda")
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--nc_path", default=str(ROOT / "Data" / "trajectories_adsblol_seq86_stage2.nc"))
    p.add_argument("--out", default=str(ROOT / "results" / "eval" / "cka" / "cka_compression.json"))
    p.add_argument("--synthetic", type=int, default=0, help="smoke test: N random batches instead of the test set")
    p.add_argument("--random_weights", action="store_true", help="smoke test only")
    args = p.parse_args()
    device = pick_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False          # true fp32 (Ampere would otherwise use TF32)
    torch.backends.cudnn.allow_tf32 = False

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in ("adapter_method", "adapter_quant", "adapter_dtype", "split_moe",
                                              "shared_moe", "group_size", "n_steps", "groups", "batch_size",
                                              "max_batches", "seed", "synthetic", "random_weights")}
    doc = json.loads(out.read_text()) if out.exists() else {}
    if doc.get("settings") != settings:
        doc = {}
    doc.update({
        "settings": settings,
        "method": {
            "cka": "minibatch linear CKA with unbiased HSIC_1 (ckatorch.core.cka_batch formula, "
                   "github.com/RistoAle97/centered-kernel-alignment): per window the 43 future tokens are the "
                   "samples; HSIC_1 terms summed over all test windows",
            "sites": "the 4 FFNs (SwiGLU) per model = the adapter attachment points",
            "activations": "ffn = SwiGLU output (main network); adapter = the LoRA / MoE-LoRA branch output at that "
                           "site (a shared adapter recorded per site)",
            "inputs": "every model gets the test windows and, at each Euler step, the x_t of the fp32 model's own "
                      "trajectory (fp32 is only the input driver; no comparison uses it)",
            "per_step / mean_over_steps": "CKA per Euler step; mean = equal-weight mean of the 4 steps",
            "diag / matrix": "site i vs site i (4 values); site i of x (rows) vs site j of y (columns), 4 × 4",
            "uncertainty": "test windows in loader order cut into contiguous groups; std across groups, "
                           "se = std/sqrt(G), t-based 95% CI around the group mean",
            "accuracy": "test split, K = 20, mean ± std over windows, ci95 = 1.96·std/√n, from the eval JSONs",
            "training_seed": 42},
        "figure": {"layout": "2 rows × 4 columns; row 1 quantization (PTQ vs QAT), row 2 adapters (split vs shared)",
                   "panels": [[{"arch": ARCHS[a]["name"], "comparison": c,
                                "title": f"{ARCHS[a]['label']}: {TITLES[c]}",
                                "path": f"archs.{ARCHS[a]['name']}.comparisons.{c}"} for a, c in row] for row in GRID]},
    })
    doc.setdefault("archs", {})
    for a in args.archs:
        r = run_arch(a, args, device)
        if r is None:
            continue
        doc["archs"][ARCHS[a]["name"]] = r
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2))
        tmp.replace(out)
        for c, v in r["comparisons"].items():
            d = v["mean_over_steps"]["diag"]
            print(f"  {c:22s} mean over steps, FFN 1-4: " +
                  "  ".join(f"{x:.3f}±{s:.3f}" for x, s in zip(d["cka"], d["std"])))
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
