"""
A frozen base model (SWI_DiT, GRU_SWI_DiT_3, ...) with trainable LoRA adapters on its SwiGLU
feed-forwards.

The architecture is the base's TrajectoryDiT unchanged, except that every SwiGLU directly inside
a chosen block (SWI_DiT: `ff`; GRU3: the GRU block's `ff` and the transformer block's
`ff_1`/`ff_2`/`ff_3`) becomes LoRA_MLP(ff) from models/MoE_LoRA.py:

    ff(h)  →  ff_frozen(h) + scale · B(dropout(A(input_dropout(h))))        A: d_model → rank, B: rank → d_model

B starts at zero, so before training the model outputs exactly what the base model does.
LoRA_MLP has the same layout as MoE_LoRA (frozen `base` + adapter on the MLP input), so moving to
mixture-of-LoRA-experts later only changes which wrapper wrap_ff() builds.

Config (configs/LoRAs/*.json), loaded with models/registry.py like every other model:

    {"arch": "swi_dit_lora",
     "base_checkpoint": "<run folder / progressive round / .pt>",   # used by from_config()
     "base_quant": null,          # or "fp16" / "int8" / "int4" / "fp8": round the frozen base once at load
     "base_group_size": 64,       #   (int4 inputs per scale)
     "base_scope": "all",         #   or "mixed": keep adaLN / time MLPs / input / output layers unrounded
     "base_act_quant": null,      #   or "int8" / "int4": also quantize the base's activations (W8A8 / W4A4,
                                  #   eval/act_quant.py), on at load, in training and eval alike; the
                                  #   adapter sees the unquantized input (it runs in lora_dtype)
     "model": {"base_arch": "swi_dit",        # or "gru_swi_dit_3" (any registry arch)
               ...the base model's kwargs..., "lora_rank": 16, "lora_alpha": 32,
               "lora_input_dropout": 0.1,             # dropout on h before A
               "lora_dropout": 0.05, "lora_blocks": null,             # between A and B; null = every block
               "lora_dtype": "fp32",        # or "fp16": adapter weights + matmuls in fp16
               "lora_shared": false,        # true: ONE A/B pair used by every adapted FFN
               "lora_experts": null,        # int: mixture of LoRA experts per FFN (MoE_Adapter), each rank lora_rank; with lora_shared, ONE MoE for all FFNs
               "lora_top_k": 2}}            #   experts each token is routed to

Usage:
    from models.Swi_DiT_LoRA import from_config
    model, n_steps = from_config("configs/LoRAs/swi_dit_4L_256_lora_r16.json", device)
        # = build + load the base weights + (optionally) round them + freeze everything but LoRA
    optimizer = AdamW(model.trainable_parameters(), lr=...)

A trained model saves/loads as a normal full state_dict (base keys `blocks.i.ff.X` become
`blocks.i.ff.base.X`), so eval/ (evaluate.py, precision_eval.py, benchmark.py) scores it like any
other checkpoint once student_config.json holds this config. training/train_lora.py trains it.
"""
import importlib
import json
from pathlib import Path

import torch
import torch.nn as nn

from models.MoE_LoRA import LoRA_MLP, MoE_LoRA

ROOT = Path(__file__).resolve().parent.parent


class LoRAMixin:
    """Methods added to the base TrajectoryDiT class (see TrajectoryDiT() below)."""

    def _add_lora(self, rank, alpha, dropout, blocks, dtype, input_dropout, shared=False, experts=None, top_k=2):
        self.lora_experts, self.lora_top_k = experts, top_k
        n_blocks = len(self.blocks)
        self.lora_blocks = list(range(n_blocks)) if blocks is None else list(blocks)
        bad = [i for i in self.lora_blocks if not 0 <= i < n_blocks]
        if bad:
            raise ValueError(f"lora_blocks {bad} out of range for {n_blocks} blocks")
        self.lora_paths, self.lora_shared, adapter = [], bool(shared), None
        for i in self.lora_blocks:
            block = self.blocks[i]
            for name, child in list(block.named_children()):
                if type(child).__name__ == "SwiGLU":
                    d_model = next(m.in_features for m in child.modules() if isinstance(m, nn.Linear))
                    if experts:
                        wrapped = MoE_LoRA(experts, top_k, child, d_model, alpha, rank, dropout, dtype, input_dropout,
                                           adapter)
                    else:
                        wrapped = self.wrap_ff(child, d_model, rank, alpha, dropout, dtype, input_dropout, adapter)
                    if shared:
                        adapter = wrapped.lora          # every later FFN reuses this adapter (A/B or MoE)
                    setattr(block, name, wrapped)
                    self.lora_paths.append(f"blocks.{i}.{name}")
        if not self.lora_paths:
            raise ValueError("no SwiGLU feed-forward found in the chosen blocks")
        self.freeze_base()

    @staticmethod
    def wrap_ff(ff, d_model, rank, alpha, dropout, dtype="fp32", input_dropout=0.1, adapter=None):
        """The adapter around one SwiGLU (swap in MoE_LoRA here for mixture of experts).
        adapter: an existing MLP_LoRA to share instead of making a new one."""
        return LoRA_MLP(ff, hidden_dim=d_model, alpha=alpha, rank=rank, dropout=dropout, dtype=dtype,
                        input_dropout=input_dropout, adapter=adapter)

    # ── base weights ───────────────────────────────────────────────────────
    def freeze_base(self):
        """Only LoRA parameters train; everything from the base model is frozen."""
        for n, p in self.named_parameters():
            p.requires_grad = ".lora." in n

    def load_base(self, state_dict):
        """Load a plain base state_dict (keys blocks.i.ff.gate.weight, ...) into the frozen base.
        Every base weight must be present; LoRA weights keep their init (B = 0)."""
        remapped = {}
        for k, v in state_dict.items():
            for path in self.lora_paths:
                if k.startswith(path + "."):
                    k = f"{path}.base.{k[len(path) + 1:]}"
                    break
            remapped[k] = v
        missing, unexpected = self.load_state_dict(remapped, strict=False)
        missing = [k for k in missing if ".lora." not in k]
        if missing or unexpected:
            raise RuntimeError(f"base weights don't fit this model: missing {missing[:5]}, unexpected "
                               f"{unexpected[:5]} (are the config's base_arch / kwargs the base's?)")
        self.freeze_base()

    def quantize_base(self, prec, group_size=64, keep_sensitive=False):
        """Round the frozen base weights to `prec` once, in place; LoRA is not rounded.
        int8 / int4 / fp8: eval/precision_eval.py's quantizer on the 2-D weight matrices (embedding
        tables stay fp32), exactly as PTQ / QAT do. fp16 / bf16: every base parameter is rounded to
        that format (stored as fp16; activations still run in fp32 — weight storage only). Training the LoRA after this makes
        it learn on top of the weights you deploy (QLoRA-style), including their rounding error.
        Idempotent: re-quantizing already-rounded weights gives the same values."""
        from eval.precision_eval import fake_quant, quant_targets     # skips .lora. weights
        params = dict(self.named_parameters())
        if prec in ("fp16", "bf16"):
            dt = {"fp16": torch.float16, "bf16": torch.bfloat16}[prec]
            targets = [n for n in params if ".lora." not in n]
            with torch.no_grad():
                for n in targets:
                    params[n].copy_(params[n].to(dt).to(params[n].dtype))
            return targets
        targets = quant_targets(self, keep_sensitive=keep_sensitive)
        with torch.no_grad():
            for n in targets:
                params[n].copy_(fake_quant(params[n], prec, group_size).to(params[n].dtype))
        return targets

    def moe_aux_loss(self):
        """Mean load-balancing loss of every MoE router from the last training forward (0 if none)."""
        losses = [m.pop_aux_loss() for m in self.modules() if hasattr(m, "pop_aux_loss")]  # shared: once
        losses = [l for l in losses if l is not None]
        return torch.stack(losses).mean() if losses else None

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def lora_state_dict(self):
        """Only the adapter weights (small; the base comes from base_checkpoint)."""
        return {k: v for k, v in self.state_dict().items() if ".lora." in k}


def apply_base_act_quant(model, cfg):
    """Turn on the config's base activation quantization (no-op without base_act_quant). Called by
    from_config and by eval/evaluate.py's load_model, so a W8A8-base LoRA is scored as deployed."""
    prec = cfg.get("base_act_quant")
    if not prec:
        return None
    try:
        from eval import act_quant
    except ImportError:
        import act_quant
    from eval.precision_eval import quant_targets                 # skips .lora. weights
    counts = act_quant.install(model, quant_targets(model, keep_sensitive=cfg.get("base_scope") == "mixed"))
    act_quant.set_prec(model, prec)
    return counts


_CLASSES = {}


def TrajectoryDiT(base_arch="swi_dit", lora_rank=16, lora_alpha=32, lora_dropout=0.05,
                  lora_blocks=None, lora_dtype="fp32", lora_input_dropout=0.1, lora_shared=False,
                  lora_experts=None, lora_top_k=2, **base_kwargs):
    """The base arch's TrajectoryDiT(**base_kwargs) with LoRA added (registry entry point)."""
    from models.registry import ARCHS
    if base_arch == "swi_dit_lora" or base_arch not in ARCHS:
        raise ValueError(f"base_arch {base_arch!r}: pick one of {[a for a in ARCHS if a != 'swi_dit_lora']}")
    if base_arch not in _CLASSES:
        Base = importlib.import_module(ARCHS[base_arch]).TrajectoryDiT
        _CLASSES[base_arch] = type(f"LoRA_{Base.__module__.split('.')[-1]}", (LoRAMixin, Base), {})
    model = _CLASSES[base_arch](**base_kwargs)
    model._add_lora(lora_rank, lora_alpha, lora_dropout, lora_blocks, lora_dtype, lora_input_dropout,
                    lora_shared, lora_experts, lora_top_k)
    return model


def from_config(config, device="cpu"):
    """Build from a configs/LoRAs/*.json (path or dict), load and freeze its base_checkpoint.
    Returns (model, the base checkpoint's Euler step count or None)."""
    from eval.evaluate import load_checkpoint            # handles split / compressed checkpoints
    from models.registry import build_model, model_weights

    cfg = json.loads(Path(config).read_text()) if isinstance(config, (str, Path)) else config
    model = build_model(cfg).to(device)
    base = Path(cfg["base_checkpoint"])
    base = base if base.is_absolute() else ROOT / base
    if base.is_file():
        ckpt = torch.load(base, map_location=device, weights_only=False)
    else:
        ckpt, base = load_checkpoint(base, cfg.get("base_ckpt_name", "best.pt"), device)
    model.load_base(model_weights(ckpt))                  # EMA weights if saved
    quant = cfg.get("base_quant")
    if quant:
        targets = model.quantize_base(quant, cfg.get("base_group_size", 64),
                                      keep_sensitive=cfg.get("base_scope") == "mixed")
    aq = apply_base_act_quant(model, cfg)
    n_train = sum(p.numel() for p in model.trainable_parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"LoRA on {cfg['model'].get('base_arch', 'swi_dit')}: base {base} (epoch {ckpt.get('epoch')}) | "
          f"{f'ONE shared MoE-LoRA ({model.lora_experts} experts, top-{model.lora_top_k}) on' if model.lora_shared and model.lora_experts else 'ONE shared adapter on' if model.lora_shared else f'MoE-LoRA ({model.lora_experts} experts, top-{model.lora_top_k}) on' if model.lora_experts else 'adapters on'} {model.lora_paths} | {n_train:,} trainable / {n_all:,} params ({n_train / n_all:.2%})"
          + (f" | base {quant} ({len(targets)} weight tensors, scope {cfg.get('base_scope', 'all')})" if quant else " | base fp32")
          + (f" | base activations {cfg['base_act_quant']} at {aq}" if aq else "")
          + f" | LoRA {cfg['model'].get('lora_dtype', 'fp32')}")
    return model, ckpt.get("n_steps")


if __name__ == "__main__":
    for arch, L in (("swi_dit", 4), ("gru_swi_dit_3", 1)):
        for dt in ("fp32", "fp16"):
            m = TrajectoryDiT(base_arch=arch, n_layers=L, lora_dtype=dt)
            B = 4
            out = m(torch.randn(B, 43, 6), torch.randn(B, 43, 6), torch.rand(B), torch.randn(B, 86))
            print(arch, dt, out.shape, out.dtype, m.lora_paths,
                  "| trainable", sum(p.numel() for p in m.trainable_parameters()))
