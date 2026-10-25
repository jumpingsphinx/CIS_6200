"""Tiny decoder-only transformer over the teacher.py vocabulary (39 tokens).

Defaults give ~1.2M parameters. The policy head reads only the 24 ARR logits at the
action positions, so the policy is a categorical over arrangements at each step.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from teacher import ARR, VOCAB
from task import S


@dataclass
class ModelConfig:
    d_model: int = 128
    n_layer: int = 6
    n_head: int = 4
    d_mlp: int = 512
    max_len: int = 1 + 4 * 64


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, c.d_mlp), nn.GELU(), nn.Linear(c.d_mlp, c.d_model))
        self.n_head = c.n_head

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (z.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class Policy(nn.Module):
    def __init__(self, c: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(VOCAB, c.d_model)
        self.pos = nn.Embedding(c.max_len, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, VOCAB, bias=False)

    def forward(self, tokens):
        """Full-vocab logits [B, T, VOCAB]."""
        T = tokens.shape[1]
        x = self.tok(tokens) + self.pos(torch.arange(T, device=tokens.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

    def arr_logits(self, tokens, pos):
        """Logits over the 24 arrangements at positions pos [H]: [B, H, S]."""
        return self(tokens)[:, pos, ARR:ARR + S]


@torch.no_grad()
def generate(policy, offers, hints, G, gen=None):
    """Sample G rollouts per prompt. offers [B, H, 2], hints [B, H] (numpy).
    Returns tokens [B*G, 1+4H] (torch, on the policy's device) and arrangements
    [B, G, H] (numpy). No KV cache: the prefix is re-run each step."""
    from teacher import act_pos, encode
    B, H = hints.shape
    dev = next(policy.parameters()).device
    tok = torch.tensor(encode(offers, hints), device=dev).repeat_interleave(G, 0)
    pos = act_pos(H)
    for t in range(H):
        logits = policy.arr_logits(tok[:, :pos[t] + 1], [pos[t]])[:, 0]
        a = torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=gen)[:, 0]
        tok[:, pos[t] + 1] = ARR + a
    arrs = (tok[:, pos + 1] - ARR).view(B, G, H).cpu().numpy()
    return tok, arrs


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
