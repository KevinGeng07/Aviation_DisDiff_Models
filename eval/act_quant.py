"""
Activation fake-quantization (the "A" in W8A8 / W4A4) for every matmul whose weight is quantized,
shared by eval/precision_eval.py (PTQ, the <prec>_wa variants) and training/train_qat.py
(--act_quant, QAT).

    install(model, targets)   once per model: patches the modules that own a weight in `targets`
                              (quant_targets names) so their inputs can be quantized:
        nn.Linear              forward pre-hook on the input
        nn.MultiheadAttention  forward replaced by an equivalent one that quantizes the inputs of the
                               QKV projection and of the output projection (PyTorch's own MHA runs
                               them outside nn.Linear.forward, so a Linear hook never sees them)
        nn.GRU                 forward replaced by an equivalent loop that quantizes x_t at the input
                               projection and h_{t-1} at the recurrent projection, every step
    set_prec(model, prec)     turn it on (prec = int8 / int4 / fp8) or off (None)

Off (the default after install) the patched modules compute exactly what the originals do, so a
model can be installed once and switched per call; train_qat.py turns it on only inside the
quantized forward, never for the fp32 target model. Parameter names and state_dicts don't change.

Quantizer: precision_eval.fake_quant_act, dynamic and symmetric with one scale per token (per row
of the last dim): int8 ±127, int4 ±7, fp8 e4m3. The rounding passes gradients straight through
(STE: x + (q(x) - x).detach()), so the same code serves QAT. Not quantized: the attention score and
attention·V matmuls (activation × activation), softmax, LayerNorm, SiLU / sigmoid / tanh, the
residual adds and the Euler update, i.e. the usual W8A8 setting where only weight GEMM inputs are
low precision.
"""
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from precision_eval import fake_quant_act
except ImportError:                     # imported as eval.act_quant without eval/ on sys.path
    from eval.precision_eval import fake_quant_act


def _q(mod, x):
    p = getattr(mod, "_aq_prec", None)
    if p is None:
        return x
    # in fp32 even under fp16 autocast (the 1e-12 scale floor underflows to 0 in fp16)
    return x + (fake_quant_act(x.float(), p).to(x.dtype) - x).detach()


def _linear_hook(mod, args):
    return (_q(mod, args[0]), *args[1:])


def _mha_forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None,
                 average_attn_weights=True, is_causal=False):
    if getattr(self, "_aq_prec", None) is None:
        return nn.MultiheadAttention.forward(self, query, key, value, key_padding_mask=key_padding_mask,
                                             need_weights=need_weights, attn_mask=attn_mask,
                                             average_attn_weights=average_attn_weights, is_causal=is_causal)
    assert query is key and key is value, "act_quant MHA: self-attention only"
    assert key_padding_mask is None and not need_weights, "act_quant MHA: no key_padding_mask / weights"
    B, T, d = query.shape
    h = self.num_heads
    qkv = F.linear(_q(self, query), self.in_proj_weight, self.in_proj_bias)
    q, k, v = qkv.view(B, T, 3, h, d // h).permute(2, 0, 3, 1, 4)
    if attn_mask is not None:
        attn_mask = ~attn_mask if attn_mask.dtype == torch.bool else attn_mask.to(q.dtype)  # True=blocked → allowed
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                         dropout_p=self.dropout if self.training else 0.0)
    out = F.linear(_q(self, out.transpose(1, 2).reshape(B, T, d)), self.out_proj.weight, self.out_proj.bias)
    return out, None


def _gru_forward(self, x, h0=None):
    if getattr(self, "_aq_prec", None) is None:
        return nn.GRU.forward(self, x, h0)
    assert self.batch_first and not self.bidirectional and self.proj_size == 0
    B, T, _ = x.shape
    h_n = []
    for l in range(self.num_layers):
        w_ih, w_hh = getattr(self, f"weight_ih_l{l}"), getattr(self, f"weight_hh_l{l}")
        b_ih = getattr(self, f"bias_ih_l{l}") if self.bias else None
        b_hh = getattr(self, f"bias_hh_l{l}") if self.bias else None
        gi = F.linear(_q(self, x), w_ih, b_ih)                       # all steps at once
        h = x.new_zeros(B, self.hidden_size) if h0 is None else h0[l]
        outs = []
        for t in range(T):
            gh = F.linear(_q(self, h), w_hh, b_hh)
            i_r, i_z, i_n = gi[:, t].chunk(3, -1)
            h_r, h_z, h_n_ = gh.chunk(3, -1)
            r, z = torch.sigmoid(i_r + h_r), torch.sigmoid(i_z + h_z)
            h = (1 - z) * torch.tanh(i_n + r * h_n_) + z * h
            outs.append(h)
        x = torch.stack(outs, 1)
        if self.training and self.dropout and l < self.num_layers - 1:
            x = F.dropout(x, self.dropout)
        h_n.append(h)
    return x, torch.stack(h_n, 0)


def install(model, targets):
    """Patch every module owning a weight in `targets`. Returns counts per module type."""
    targets = set(targets)
    counts = {"linear": 0, "mha": 0, "gru": 0}
    for name, mod in model.named_modules():
        own = {f"{name}.{p}" if name else p for p, _ in mod.named_parameters(recurse=False)}
        if getattr(mod, "_aq_installed", False):
            continue
        if isinstance(mod, nn.MultiheadAttention):
            if f"{name}.in_proj_weight" in targets or f"{name}.out_proj.weight" in targets:
                mod.forward = types.MethodType(_mha_forward, mod)
                mod.out_proj._aq_installed = True          # MHA calls F.linear with it, not the module
                counts["mha"] += 1
            mod._aq_installed = True
        elif isinstance(mod, nn.GRU):
            if own & targets:
                mod.forward = types.MethodType(_gru_forward, mod)
                counts["gru"] += 1
            mod._aq_installed = True
        elif isinstance(mod, nn.Linear) and f"{name}.weight" in targets:
            mod.register_forward_pre_hook(_linear_hook)
            mod._aq_installed = True
            counts["linear"] += 1
    return counts


def set_prec(model, prec):
    """Activation quantization on (prec) or off (None) for every installed module."""
    for mod in model.modules():
        if getattr(mod, "_aq_installed", False):
            mod._aq_prec = prec
