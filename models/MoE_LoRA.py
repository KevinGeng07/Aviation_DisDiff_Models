import torch
import torch.nn as nn
import torch.nn.functional as F
import math

LORA_DTYPES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


class MLP_LoRA(nn.Module):
    """scale · B(dropout(A(input_dropout(x)))). input_dropout (default p=0.1) acts on the adapter's
    input only; the frozen base still sees the clean x. dtype "fp16" / "bf16" runs the adapter in that precision: the
    weights and input are rounded to it in forward (the parameters stay fp32 master copies, so
    training is ordinary mixed precision) and the output comes back in the input's dtype."""

    def __init__(self, hidden_dim, alpha, rank, dropout=0.1, out_dim=None, dtype="fp32", input_dropout=0.1):
        super().__init__()

        if dtype not in LORA_DTYPES:
            raise ValueError(f"LoRA dtype {dtype!r}; choose from {list(LORA_DTYPES)}")
        self.compute_dtype = LORA_DTYPES[dtype]
        self.scale = alpha / rank

        self.input_dropout = nn.Dropout(p=input_dropout)
        self.LoRA_A = nn.Linear(hidden_dim, rank, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.LoRA_B = nn.Linear(rank, out_dim or hidden_dim, bias=False)

        nn.init.kaiming_uniform_(self.LoRA_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.LoRA_B.weight)

    def forward(self, hidden_state):
        dt = self.compute_dtype
        hidden_state = self.input_dropout(hidden_state)
        if dt is None:
            dynamic_state = self.LoRA_B(self.dropout(self.LoRA_A(hidden_state)))
            return self.scale * dynamic_state

        low = F.linear(hidden_state.to(dt), self.LoRA_A.weight.to(dt))
        dynamic_state = F.linear(self.dropout(low), self.LoRA_B.weight.to(dt))
        return (self.scale * dynamic_state).to(hidden_state.dtype)



class LoRA_MLP(nn.Module):
    """Frozen base MLP + one MLP_LoRA adapter in parallel: base(x) + lora(x).
    Same layout as MoE_LoRA (frozen `base`, adapter on the MLP's input), i.e. MoE_LoRA with a
    single always-on expert, so a model can switch between the two without changing the base."""

    def __init__(self, base_mlp, hidden_dim, alpha, rank, dropout=0.1, dtype="fp32", input_dropout=0.1,
                 adapter=None):
        super().__init__()

        self.base = base_mlp
        for p in self.base.parameters(): # freeze base MLP parameters.
            p.requires_grad = False

        # adapter: an existing MLP_LoRA to reuse (one shared A/B across several MLPs); else a new one
        self.lora = adapter if adapter is not None else \
            MLP_LoRA(hidden_dim, alpha, rank, dropout, dtype=dtype, input_dropout=input_dropout)

    def forward(self, hidden_state):
        return self.base(hidden_state) + self.lora(hidden_state)



class MoE_Gate(nn.Module):
    """Noisy top-k router (Shazeer et al. 2017): per token, softmax over the top_k expert logits,
    zeros elsewhere. Gaussian noise (scale softplus(noise_linear(x))) is added in training only, so
    eval routing is deterministic. Always runs in fp32 (tiny, and routing is sensitive to rounding).

    Each training forward records the Switch-Transformer load-balancing loss
    n_experts · Σ_e f_e · P_e (f_e: share of routed slots that went to expert e, P_e: mean router
    probability of e); it is 1 when the load is perfectly even, and keeps the experts from collapsing
    onto a few. `aux_loss` is the mean over the forwards since the last pop_aux_loss() (a shared
    MoE-LoRA calls one gate once per adapted FFN, so every call counts, not just the last)."""

    def __init__(self, hidden_dim, n_experts, top_k):
        super().__init__()
        if not 1 <= top_k <= n_experts:
            raise ValueError(f"top_k {top_k} must be in 1..n_experts ({n_experts})")
        self.gate_linear = nn.Linear(hidden_dim, n_experts, bias=False)
        self.noise_linear = nn.Linear(hidden_dim, n_experts, bias=False)
        self.n_experts, self.top_k = n_experts, top_k
        self._aux = []

    @property
    def aux_loss(self):
        return torch.stack(self._aux).mean() if self._aux else None

    def pop_aux_loss(self):
        """aux_loss, then forget it (call once per training step)."""
        loss, self._aux = self.aux_loss, []
        return loss

    def forward(self, hidden_state):
        # the router always runs in fp32, also under fp16 autocast (fp16 eval rows, --half training):
        # autocast would make gate_linear's logits fp16 while the softmax comes back fp32, and
        # scatter_ below rejects the mixed dtypes. The weights are upcast too, so a model cast with
        # .half() (precision_eval's fp16 row) routes in fp32 as well; for fp32 weights .float() is a no-op.
        with torch.autocast(device_type=hidden_state.device.type, enabled=False):
            return self._route(hidden_state.float())

    def _route(self, x):
        clean = F.linear(x, self.gate_linear.weight.float())
        logits = clean
        if self.training:
            noise = F.linear(x, self.noise_linear.weight.float())
            logits = clean + torch.randn_like(clean) * F.softplus(noise)
        vals, idx = torch.topk(logits, self.top_k, dim=-1)
        if self.top_k == 1:
            # Switch-style: the chosen expert's probability under the softmax over ALL experts. A
            # softmax over the single top value is always 1, which would leave the router with no
            # gradient from the task loss (only the balancing loss would train it).
            w = F.softmax(logits, dim=-1).gather(-1, idx)
        else:
            w = F.softmax(vals, dim=-1)
        mask = torch.zeros_like(logits).scatter_(-1, idx, w)
        if self.training:
            flat = mask.reshape(-1, self.n_experts)
            f = (flat > 0).float().mean(0) / self.top_k
            P = F.softmax(clean, dim=-1).reshape(-1, self.n_experts).mean(0)
            self._aux.append(self.n_experts * (f * P).sum())
        else:
            self._aux = []
        return mask                    # (..., n_experts); rows sum to 1 for top_k > 1, < 1 for top_k = 1


class MoE_Adapter(nn.Module):
    """Mixture of LoRA experts: Σ_e g_e(x) · scale · B_e(dropout(A_e(input_dropout(x)))), g = top-k router.

    All experts are computed densely in two batched einsums (the experts are tiny: n·rank is at most
    a few hundred, far cheaper than gathering tokens per expert) and the unselected ones get weight 0,
    so the output is exactly the sparse top-k mixture. Every B_e starts at zero → output 0 at init.
    dtype "fp16" / "bf16": expert matmuls in that precision (fp32 master weights), router in fp32."""

    def __init__(self, hidden_dim, n_experts, top_k, alpha, rank, dropout=0.05, dtype="fp32", input_dropout=0.1):
        super().__init__()
        if dtype not in LORA_DTYPES:
            raise ValueError(f"LoRA dtype {dtype!r}; choose from {list(LORA_DTYPES)}")
        self.compute_dtype = LORA_DTYPES[dtype]
        self.scale = alpha / rank
        self.input_dropout = nn.Dropout(p=input_dropout)
        self.dropout = nn.Dropout(p=dropout)
        self.A = nn.Parameter(torch.empty(n_experts, rank, hidden_dim))
        self.B = nn.Parameter(torch.zeros(n_experts, hidden_dim, rank))
        for e in range(n_experts):                             # same init as nn.Linear / MLP_LoRA
            nn.init.kaiming_uniform_(self.A.data[e], a=math.sqrt(5))
        self.gate = MoE_Gate(hidden_dim, n_experts, top_k)

    def forward(self, hidden_state):
        g = self.gate(hidden_state)                            # (..., E) fp32
        dt = self.compute_dtype or hidden_state.dtype
        h = self.input_dropout(hidden_state).to(dt)
        low = torch.einsum("...d,erd->...er", h, self.A.to(dt))
        low = self.dropout(low) * g.to(dt).unsqueeze(-1)       # weight each expert's rank-r code
        out = torch.einsum("...er,edr->...d", low, self.B.to(dt))
        return (self.scale * out).to(hidden_state.dtype)


class MoE_LoRA(nn.Module):
    """Frozen base MLP + a MoE_Adapter in parallel: base(x) + lora(x). Same layout as LoRA_MLP
    (frozen `base`, adapter under `lora`), so freezing / quantize_base / lora_state_dict treat both alike.
    adapter: an existing MoE_Adapter to reuse (one router + expert bank shared across several MLPs)."""

    def __init__(self, n_experts, top_k, base_mlp, hidden_dim, alpha, rank, dropout=0.05, dtype="fp32",
                 input_dropout=0.1, adapter=None):
        super().__init__()
        self.base = base_mlp
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora = adapter if adapter is not None else \
            MoE_Adapter(hidden_dim, n_experts, top_k, alpha, rank, dropout, dtype, input_dropout)

    def forward(self, hidden_state):
        return self.base(hidden_state) + self.lora(hidden_state)


if __name__ == "__main__":
    base = nn.Sequential(nn.Linear(100, 256), nn.GELU(), nn.Linear(256, 100))
    for dt in ("fp32", "fp16"):
        m = MoE_LoRA(n_experts=8, top_k=2, base_mlp=base, hidden_dim=100, alpha=32, rank=16, dtype=dt)
        x = torch.randn(4, 43, 100)
        assert torch.allclose(m(x), base(x))                   # B = 0 → identical to the base at init
        nn.init.normal_(m.lora.B)
        m.train(); y = m(x)
        print(dt, y.shape, y.dtype, "aux", round(m.lora.gate.aux_loss.item(), 3),
              "| experts/token", int((m.lora.gate(x) > 0).sum(-1).max()))
