"""
Real low-precision versions of a trained model, for latency (latency_evals/eval/quant_tradeoff.py).

1. rewrite(model): replaces every nn.MultiheadAttention and nn.GRU with an equivalent module
   built from nn.Linear layers, so torchao can quantize those weights too. The trained weights
   are copied in, and the function computed is unchanged:
     LinearMHA   one nn.Linear(d, 3d) holding in_proj_weight / in_proj_bias, then
                 F.scaled_dot_product_attention, then the original out_proj.
                 Mask convention: nn.MultiheadAttention's boolean mask means True = blocked,
                 scaled_dot_product_attention's means True = allowed, so the mask is inverted.
                 Self-attention only (query is key is value), batch_first, no key_padding_mask,
                 dropout off (eval), which is how every model in models/ calls it.
     LinearGRU   per layer an input nn.Linear(in, 3h) (weight_ih, bias_ih) applied to all steps
                 at once and a recurrent nn.Linear(h, 3h) (weight_hh, bias_hh) in a loop:
                 r = σ(x_r + h_r), z = σ(x_z + h_z), n = tanh(x_n + r ⊙ h_n), h' = (1 − z) ⊙ n + z ⊙ h
                 (PyTorch's gate order r, z, n). Slower than cuDNN's fused GRU, so the rewritten
                 fp32 model is the latency baseline for the quantized ones.
   max_abs_diff(...) checks the rewrite against the original (expect ~1e-6, not 0: different
   kernels sum in a different order).

2. make_precision(model, prec): the model to time at fp32 / fp16 / bf16 / fp8 / int8 / int4.
     fp32        the rewritten model
     fp16, bf16  weights in that dtype, forward under autocast (as eval/precision_eval.py)
     int8        torchao int8 weight-only: symmetric, one scale per output channel, fp32
                 activations and compute — the same quantization as precision_eval's simulated int8
     int4        torchao int4 weight-only, groups of 64 inputs, tinygemm kernel. Differences from
                 the simulated int4 (symmetric, groups of 64, fp32 compute): torchao's int4 is
                 asymmetric (a zero point per group) and the kernel computes in bf16
     fp8         torchao float8 weight-only; needs an sm_89+ GPU (L40/H100). On an A40 (sm_86) it
                 fails, and the point is reported as "no kernel"
     w8a16       torchao int8 weight-only on an fp16 model: int8 weights dequantized inside the fp16
                 matmul, fp16 activations = precision_eval's int8_fp16 (bf16 if fp16 has no kernel)
     w8a16_mixed the same, SENSITIVE layers' weights left in fp16                = int8_mixed_fp16
     (int4 above is already W4A16: weight-only, bf16 activations and compute)
     w8a8        torchao int8 dynamic-activation + int8 weight (Int8DynamicActivationInt8WeightConfig):
                 weights symmetric per output channel, activations symmetric per token, quantized on the
                 fly each call, int8 × int8 matmul (torch._int_mm, int8 tensor cores; A40 / 2080 Ti ok).
                 Same scheme as precision_eval's simulated int8_wa. Everything else stays fp32.
     w8a8_mixed  the same int8 kernel on every Linear except the SENSITIVE ones (adaLN, trel_mlp,
                 tflow_mlp, input_proj, output_head), which run in fp16 with the rest of the model
                 = precision_eval's int8_mixed_wa_fp16 (bf16 if fp16 has no kernel; recorded)
     w4a8_mixed  int4 weights × int8 activations, SENSITIVE layers in fp16 (= int4_mixed_a8_fp16).
                 torchao has no general CUDA W4A8 kernel. Marlin QQQ (CUDA sm_80+) is tried, but it only
                 takes group size 128 or per-channel, and the QAT models use 64, so expect "no kernel"
                 (reported as such rather than timing a dequantize fallback)
   Linear layers the int4 kernel can't take (in_features not a multiple of 128, out_features not a
   multiple of 8: the 6-feature input/output layers) stay in bf16; the quantized fraction of the
   weights is reported for every precision.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── rewrite ─────────────────────────────────────────────────────────────────
class LinearMHA(nn.Module):
    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        assert mha.batch_first, "LinearMHA expects batch_first=True"
        assert mha._qkv_same_embed_dim and mha.bias_k is None and not mha.add_zero_attn
        d = mha.embed_dim
        self.n_heads, self.head_dim = mha.num_heads, d // mha.num_heads
        has_bias = mha.in_proj_bias is not None
        self.qkv = nn.Linear(d, 3 * d, bias=has_bias)
        self.out_proj = nn.Linear(d, d, bias=mha.out_proj.bias is not None)
        with torch.no_grad():
            self.qkv.weight.copy_(mha.in_proj_weight)
            if has_bias:
                self.qkv.bias.copy_(mha.in_proj_bias)
            self.out_proj.weight.copy_(mha.out_proj.weight)
            if mha.out_proj.bias is not None:
                self.out_proj.bias.copy_(mha.out_proj.bias)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None, need_weights=False, **_):
        assert query is key and key is value, "LinearMHA: self-attention only"
        assert key_padding_mask is None, "LinearMHA: key_padding_mask not supported"
        B, T, d = query.shape
        q, k, v = self.qkv(query).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        if attn_mask is not None and attn_mask.dtype == torch.bool:
            attn_mask = ~attn_mask                      # True = blocked → True = allowed
        elif attn_mask is not None:
            attn_mask = attn_mask.to(q.dtype)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        return self.out_proj(out.transpose(1, 2).reshape(B, T, d)), None


class LinearGRU(nn.Module):
    def __init__(self, gru: nn.GRU):
        super().__init__()
        assert gru.batch_first and not gru.bidirectional and gru.mode == "GRU"
        self.h, self.L = gru.hidden_size, gru.num_layers
        self.ih, self.hh = nn.ModuleList(), nn.ModuleList()
        for l in range(self.L):
            w_ih, w_hh = getattr(gru, f"weight_ih_l{l}"), getattr(gru, f"weight_hh_l{l}")
            ih = nn.Linear(w_ih.shape[1], 3 * self.h, bias=gru.bias)
            hh = nn.Linear(self.h, 3 * self.h, bias=gru.bias)
            with torch.no_grad():
                ih.weight.copy_(w_ih)
                hh.weight.copy_(w_hh)
                if gru.bias:
                    ih.bias.copy_(getattr(gru, f"bias_ih_l{l}"))
                    hh.bias.copy_(getattr(gru, f"bias_hh_l{l}"))
            self.ih.append(ih)
            self.hh.append(hh)

    def forward(self, x, h0=None):
        B, T, _ = x.shape
        h_n = []
        for l in range(self.L):
            gi = self.ih[l](x)                                          # (B, T, 3h), all steps at once
            h = x.new_zeros(B, self.h) if h0 is None else h0[l]
            outs = []
            for t in range(T):
                gh = self.hh[l](h)
                i_r, i_z, i_n = gi[:, t].chunk(3, -1)
                h_r, h_z, h_n_ = gh.chunk(3, -1)
                r, z = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n_)
                h = (1 - z) * n + z * h
                outs.append(h)
            x = torch.stack(outs, 1)
            h_n.append(h)
        return x, torch.stack(h_n, 0)


def rewrite(model):
    """Deep copy of model with every nn.MultiheadAttention / nn.GRU replaced. Returns (copy, counts)."""
    m = copy.deepcopy(model).eval()
    counts = {"mha": 0, "gru": 0}

    def swap(parent):
        for name, child in parent.named_children():
            if isinstance(child, nn.MultiheadAttention):
                setattr(parent, name, LinearMHA(child).to(child.out_proj.weight.device)); counts["mha"] += 1
            elif isinstance(child, nn.GRU):
                setattr(parent, name, LinearGRU(child).to(child.weight_ih_l0.device)); counts["gru"] += 1
            else:
                swap(child)
    swap(m)
    return m, counts


@torch.no_grad()
def max_abs_diff(a, b, obs, t_rel, n_steps, seed=0):
    """Velocity at 3 flow times and a full n_steps Euler sample (same noise) from both models."""
    from models.cfm import euler_sample
    dev = obs.device
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(obs.shape[0], 43, 6, device=dev, generator=g)
    vel = 0.0
    for tv in (0.0, 0.5, 0.95):
        t = torch.full((obs.shape[0],), tv, device=dev)
        vel = max(vel, (a(obs, x, t, t_rel) - b(obs, x, t, t_rel)).abs().max().item())
    torch.manual_seed(seed); sa = euler_sample(a, obs, t_rel, n_samples=1, n_steps=n_steps, device=str(dev))
    torch.manual_seed(seed); sb = euler_sample(b, obs, t_rel, n_samples=1, n_steps=n_steps, device=str(dev))
    return {"velocity_max_abs": vel, "sample_max_abs": (sa - sb).abs().max().item(),
            "sample_scale": sa.abs().max().item()}


# ── precisions ──────────────────────────────────────────────────────────────
class Cast(nn.Module):
    """Forward under autocast(dtype), velocity back as fp32 (the Euler update stays fp32).
    Weights are NOT re-cast here (quantized weights are tensor subclasses)."""

    def __init__(self, model, dtype):
        super().__init__()
        self.model, self.dtype = model, dtype

    def forward(self, *args, **kwargs):
        dev = next(a for a in args if torch.is_tensor(a)).device.type
        with torch.autocast(device_type=dev, dtype=self.dtype):
            return self.model(*args, **kwargs).float()


def _linear_fraction(model, quantized):
    total = sum(p.numel() for p in model.parameters())
    q = sum(mod.weight.numel() for name, mod in model.named_modules() if name in quantized)
    return q / total if total else 0.0


SENSITIVE = ("adaLN", "trel_mlp", "tflow_mlp", "input_proj", "output_head")   # = eval/precision_eval.py


def _torchao_configs(prec, group_size):
    """Candidate torchao configs, newest API first (names changed across torchao releases)."""
    import torchao.quantization as tq
    c = []
    if prec in ("w8a8", "w8a8_mixed"):
        if hasattr(tq, "Int8DynamicActivationInt8WeightConfig"):
            c.append(("Int8DynamicActivationInt8WeightConfig()", lambda: tq.Int8DynamicActivationInt8WeightConfig()))
        if hasattr(tq, "int8_dynamic_activation_int8_weight"):
            c.append(("int8_dynamic_activation_int8_weight()", lambda: tq.int8_dynamic_activation_int8_weight()))
    elif prec == "w4a8_mixed":
        try:
            from torchao.dtypes import MarlinQQQLayout
        except ImportError:
            MarlinQQQLayout = None
        if MarlinQQQLayout is not None and hasattr(tq, "Int8DynamicActivationInt4WeightConfig"):
            c.append((f"Int8DynamicActivationInt4WeightConfig(group_size={group_size}, MarlinQQQLayout)",
                      lambda: tq.Int8DynamicActivationInt4WeightConfig(group_size=group_size, layout=MarlinQQQLayout(),
                                                                       mapping_type=tq.MappingType.SYMMETRIC)))
    elif prec in ("int8", "w8a16", "w8a16_mixed"):
        if hasattr(tq, "Int8WeightOnlyConfig"):
            c.append(("Int8WeightOnlyConfig()", lambda: tq.Int8WeightOnlyConfig()))
        if hasattr(tq, "int8_weight_only"):
            c.append(("int8_weight_only()", lambda: tq.int8_weight_only()))
    elif prec == "int4":
        if hasattr(tq, "Int4WeightOnlyConfig"):
            c.append((f"Int4WeightOnlyConfig(group_size={group_size}, version=1)",
                      lambda: tq.Int4WeightOnlyConfig(group_size=group_size, version=1)))
            c.append((f"Int4WeightOnlyConfig(group_size={group_size})",
                      lambda: tq.Int4WeightOnlyConfig(group_size=group_size)))
        if hasattr(tq, "int4_weight_only"):
            c.append((f"int4_weight_only(group_size={group_size})", lambda: tq.int4_weight_only(group_size=group_size)))
    elif prec == "fp8":
        if hasattr(tq, "Float8WeightOnlyConfig"):
            c.append(("Float8WeightOnlyConfig()", lambda: tq.Float8WeightOnlyConfig()))
        if hasattr(tq, "float8_weight_only"):
            c.append(("float8_weight_only()", lambda: tq.float8_weight_only()))
    return c


def make_precision(rewritten, prec, probe, group_size=64):
    """(model to run, info dict) for prec. `probe` = (obs, x, t, t_rel) used to test a forward
    pass before accepting a torchao config. Returns (None, info) if no kernel works."""
    if prec == "fp32":
        return rewritten, {"precision": prec, "backend": "pytorch fp32", "quantized_fraction": 0.0}
    if prec in ("fp16", "bf16"):
        dt = torch.float16 if prec == "fp16" else torch.bfloat16
        return Cast(copy.deepcopy(rewritten).to(dt), dt), \
            {"precision": prec, "backend": f"{prec} weights + autocast", "quantized_fraction": 1.0}

    dev = probe[0].device
    if prec == "fp8" and not (dev.type == "cuda" and torch.cuda.get_device_capability(dev) >= (8, 9)):
        # torchao "works" without fp8 hardware by converting the weights back each matmul: that times
        # the conversion, not fp8, so it is not reported as an fp8 latency
        cap = torch.cuda.get_device_capability(dev) if dev.type == "cuda" else None
        return None, {"precision": prec, "error": f"no native fp8 on this device ({dev.type}, capability {cap}; "
                                                  "needs sm_89+, e.g. L40 / H100)"}
    try:
        from torchao.quantization import quantize_
        import torchao
        ao_version = getattr(torchao, "__version__", "?")
    except ImportError as e:
        return None, {"precision": prec, "error": f"torchao not installed: {e}"}

    configs = _torchao_configs(prec, group_size)
    if not configs:
        why = {"w4a8_mixed": "no W4A8 CUDA kernel in this torchao (Marlin QQQ layout not available)"}
        return None, {"precision": prec, "error": why.get(prec, f"torchao has no config for {prec}")}
    mixed = prec.endswith("_mixed")
    # mixed: the unquantized (sensitive) layers run in fp16, as the simulated *_fp16 variants
    dtypes = [torch.float16, torch.bfloat16] if mixed or prec == "w8a16" else \
        [torch.bfloat16 if prec in ("int4", "fp8") else None]
    errors = []
    for (desc, make_cfg), dtype in ((c, d) for d in dtypes for c in configs):
        m = copy.deepcopy(rewritten)
        if dtype is not None:
            m = m.to(dtype)
        chosen = set()

        def filt(mod, fqn):
            if not isinstance(mod, nn.Linear):
                return False
            if prec == "int4" and (mod.in_features % max(group_size, 128) or mod.out_features % 8):
                return False
            if prec == "fp8" and (mod.in_features % 16 or mod.out_features % 16):
                return False
            if mixed and any(k in fqn.split(".") for k in SENSITIVE):
                return False
            if prec in ("w8a8", "w8a8_mixed", "w4a8_mixed") and (mod.in_features % 8 or mod.out_features % 8):
                return False                                        # _int_mm shape limits (the 6-feature layers)
            chosen.add(fqn)
            return True
        try:
            quantize_(m, make_cfg(), filter_fn=filt)
            runner = Cast(m, dtype) if dtype is not None else m
            with torch.no_grad():
                runner(*probe)
            if probe[0].is_cuda:
                torch.cuda.synchronize()
        except Exception as e:                                      # noqa: BLE001
            errors.append(f"{desc} [{dtype}]: {type(e).__name__}: {str(e)[:200]}")
            continue
        return runner, {"precision": prec, "backend": f"torchao {ao_version} {desc}",
                        "compute_dtype": {None: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}[dtype],
                        "quantized_layers": len(chosen),
                        "quantized_fraction": _linear_fraction(rewritten, chosen),
                        "failed_configs": errors}
    return None, {"precision": prec, "error": "no torchao config worked", "failed_configs": errors}
