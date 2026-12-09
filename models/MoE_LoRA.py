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
    def __init__(self, hidden_dim, n_experts, top_k):
        super().__init__()

        self.gate_linear = nn.Linear(in_features=hidden_dim, out_features=n_experts, bias=False)
        self.noise_linear = nn.Linear(in_features=hidden_dim, out_features=n_experts, bias=False)

        self.top_k = top_k

    def forward(self, hidden_state):
        logits = self.gate_linear(hidden_state)

        if self.training:
            # randn = uniform. like original implementation.
            logits += torch.randn_like(logits) * F.softplus(self.noise_linear(hidden_state))

        expert_vals, idx = torch.topk(logits, self.top_k, dim=-1)

        expert_probs = F.softmax(expert_vals, dim=-1)

        expert_mask = torch.zeros_like(logits)
        expert_mask.scatter_(-1, idx, expert_probs)

        return expert_mask



class MoE_LoRA(nn.Module):
    def __init__(self, n_experts, top_k, base_mlp, hidden_dim, alpha, rank, dropout=0.1):
        super().__init__()

        self.base = base_mlp
        for p in self.base.parameters(): # freeze base MLP parameters.
            p.requires_grad = False

        self.experts = nn.ModuleList([MLP_LoRA(hidden_dim, alpha, rank, dropout) for _ in range(n_experts)])

        self.gate = MoE_Gate(hidden_dim, n_experts, top_k)

    def forward(self, hidden_state):
        static_state = self.base(hidden_state)

        dynamic_state = torch.zeros_like(hidden_state)

        moe_probs = self.gate(hidden_state)
        for idx in range(len(self.experts)):
            selected = moe_probs[..., idx] > 0 # representes the selected samples.
            print(selected.shape)
            
            if not selected.any(): continue

            # selecting samples for every expert causes sparsity over zeroing tokens (dense multiplication). 
            weights = moe_probs[..., idx][selected].unsqueeze(-1)
            dynamic_state[selected] += self.experts[idx](hidden_state[selected]) * weights

        return static_state + dynamic_state


if __name__ == "__main__":
    from torchinfo import summary

    model = MoE_LoRA(
        n_experts=8,
        top_k=2,
        base_mlp=nn.Sequential(
            nn.Linear(100, 256),
            nn.GELU(),
            nn.Linear(256, 100)
        ),
        hidden_dim=100,
        alpha=8,
        rank=16,
        dropout=0.1
    )

    summary(model, input_size=(16, 1, 64, 100))
