"""
FFN weight initialisation for the SWI_DiT student (extraneous init × optimizer sweep).

Only the SwiGLU feed-forward weights of each block (gate, up, down) are re-initialised.
Everything else keeps the model's own init: attention, embeddings, the t / t_rel MLPs,
input / output heads, and the zero-initialised adaLN layers.

    default     leave PyTorch's nn.Linear init (kaiming_uniform_, a=sqrt(5)) = the reference run
    xavier      nn.init.xavier_uniform_
    kaiming     nn.init.kaiming_normal_(mode="fan_in", nonlinearity="linear")
    orthogonal  nn.init.orthogonal_
"""
import torch.nn as nn

INITS = ("default", "xavier", "kaiming", "orthogonal")


def _init_(w, kind):
    if kind == "xavier":
        nn.init.xavier_uniform_(w)
    elif kind == "kaiming":
        nn.init.kaiming_normal_(w, mode="fan_in", nonlinearity="linear")
    elif kind == "orthogonal":
        nn.init.orthogonal_(w)
    else:
        raise ValueError(f"unknown init {kind!r}; known: {INITS}")


def ffn_linears(model):
    """The gate / up / down nn.Linear of every SwiGLU block, found by structure so it works
    for any arch in models/ whose feed-forward has those three layers."""
    out = []
    for m in model.modules():
        if all(isinstance(getattr(m, n, None), nn.Linear) for n in ("gate", "up", "down")):
            out += [m.gate, m.up, m.down]
    return out


def apply_ffn_init(model, kind):
    """Re-initialise the FFN weights in place (biases, if any, to zero). Returns how many
    layers were changed (0 for 'default')."""
    if kind not in INITS:
        raise ValueError(f"unknown init {kind!r}; known: {INITS}")
    if kind == "default":
        return 0
    layers = ffn_linears(model)
    if not layers:
        raise RuntimeError("no SwiGLU gate/up/down layers found in the model")
    for lin in layers:
        _init_(lin.weight, kind)
        if lin.bias is not None:
            nn.init.zeros_(lin.bias)
    return len(layers)
