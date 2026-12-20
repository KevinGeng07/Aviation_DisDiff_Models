"""
Optimizers for the extraneous init × optimizer sweep. Muon and MARS come from the
pytorch_optimizer library (https://pytorch-optimizers.readthedocs.io, pip install
pytorch_optimizer==4.1.1); AdamW is torch's, exactly the reference run's optimizer.

All three use the trainer's lr (1e-4), weight decay (0.01, decoupled, on every parameter as in
the reference AdamW run), 1000-step warmup and cosine schedule. The trainer's warmup sets every
param group's "lr" to the same value, so every group here starts at that same lr.

adamw   torch.optim.AdamW(model.parameters(), lr, weight_decay)

muon    pytorch_optimizer.Muon with two param groups:
          use_muon=True   2-D hidden weight matrices (attention, SwiGLU FFN, adaLN, t / t_rel MLPs)
          use_muon=False  pos_emb, input_proj, output_head (embedding / first / last layer) and
                          all 1-D tensors -> the library's built-in AdamW
        use_adjusted_lr=True: the Muon step is scaled by 0.2*sqrt(max(m, n)) (Liu et al. 2025,
        "Muon is scalable"), which matches AdamW's update RMS, so AdamW's lr and weight decay
        carry over. (The library's default scaling, sqrt(max(1, m/n)), expects lr ~0.02, which
        the trainer's shared warmup lr can't give one group.) AdamW side: betas (0.9, 0.999),
        eps 1e-8, as torch's AdamW. Momentum 0.95, Nesterov, 5 Newton-Schulz steps (defaults).

mars    pytorch_optimizer.MARS, mars_type="adamw" (MARS-AdamW, using the previous step's gradient:
        c = g + gamma*beta1/(1-beta1)*(g - g_prev), clipped to norm 1; g_prev = 0 on step 1).
        gamma 0.025 (default). Betas (0.9, 0.999), as AdamW, so the gradient correction is the
        only change from the reference (the library's defaults are (0.95, 0.99)). 1-D tensors take
        the library's AdamW path (optimize_1d=False, default) with lr_1d = lr, so its fixed
        lr_1d / lr factor is 1 and the 1-D lr follows the schedule too.
"""
from torch.optim import AdamW

OPTIMS = ("adamw", "muon", "mars")
BETAS, EPS = (0.9, 0.999), 1e-8

# 2-D weights that stay on AdamW under Muon (embedding / first / last layer)
MUON_EXCLUDE = ("pos_emb", "input_proj", "output_head")


def _lib():
    try:
        import pytorch_optimizer
    except ImportError as e:
        raise ImportError("Muon / MARS need pytorch_optimizer: "
                          "$HOME/.conda/envs/adsb/bin/pip install pytorch_optimizer==4.1.1") from e
    return pytorch_optimizer


def lib_version():
    from importlib.metadata import version
    return version("pytorch_optimizer")


def make_optimizer(model, kind, lr, weight_decay, mars_gamma=0.025):
    """Returns (optimizer, description string)."""
    if kind == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay), "torch AdamW (all params)"

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    lib = _lib()
    if kind == "muon":
        main = [p for n, p in named if p.ndim == 2 and not any(x in n for x in MUON_EXCLUDE)]
        ids = {id(p) for p in main}
        rest = [p for n, p in named if id(p) not in ids]
        opt = lib.Muon(
            [dict(params=main, use_muon=True), dict(params=rest, use_muon=False)],
            lr=lr, weight_decay=weight_decay, weight_decouple=True, use_adjusted_lr=True,
            adamw_lr=lr, adamw_betas=BETAS, adamw_wd=weight_decay, adamw_eps=EPS,
        )
        desc = (f"pytorch_optimizer {lib_version()} Muon (use_adjusted_lr) on {len(main)} matrices "
                f"({sum(p.numel() for p in main):,} params), AdamW on {len(rest)} tensors "
                f"({sum(p.numel() for p in rest):,})")
        return opt, desc
    if kind == "mars":
        n2 = sum(p.ndim >= 2 for _, p in named)
        opt = lib.MARS(
            [p for _, p in named], lr=lr, betas=BETAS, gamma=mars_gamma, mars_type="adamw",
            optimize_1d=False, lr_1d=lr, betas_1d=BETAS, weight_decay=weight_decay,
            weight_decay_1d=weight_decay, weight_decouple=True, eps=EPS,
        )
        desc = (f"pytorch_optimizer {lib_version()} MARS-AdamW (gamma {mars_gamma}) on {n2} tensors "
                f"with >= 2 dims, AdamW path on {len(named) - n2} 1-D tensors")
        return opt, desc
    raise ValueError(f"unknown optimizer {kind!r}; known: {OPTIMS}")
