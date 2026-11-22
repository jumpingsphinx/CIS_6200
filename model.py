"""Tiny decoder-only transformer over the teacher.py vocabulary (39 tokens).

Defaults give ~1.2M parameters. The policy head reads only the 24 ARR logits at the
action positions, so the policy is a categorical over arrangements at each step.
"""
from dataclasses import dataclass

import numpy as np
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
    max_len: int = 1 + 5 * 128


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, c.d_mlp), nn.GELU(), nn.Linear(c.d_mlp, c.d_model))
        self.n_head = c.n_head

    def _qkv(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        return [z.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for z in (q, k, v)]

    def _out(self, x, y):
        B, T, D = x.shape
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))

    def forward(self, x):
        q, k, v = self._qkv(x)
        return self._out(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))

    def forward_cached(self, x, past):
        """x: the new tokens only; past: (k, v) [B, n_head, T_past, d_head] or None.
        New tokens attend to the whole cache and causally among themselves."""
        q, k, v = self._qkv(x)
        if past is not None:
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        T, Tk = q.shape[2], k.shape[2]
        mask = torch.arange(Tk, device=x.device) <= (Tk - T + torch.arange(T, device=x.device))[:, None]
        return self._out(x, F.scaled_dot_product_attention(q, k, v, attn_mask=mask)), (k, v)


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

    def forward_cached(self, tokens, past=None):
        """Logits [B, T_new, VOCAB] for tokens appended after the cached prefix, and the
        updated cache (one (k, v) per block). past=None starts a new sequence."""
        start = 0 if past is None else past[0][0].shape[2]
        x = self.tok(tokens) + self.pos(torch.arange(start, start + tokens.shape[1], device=tokens.device))
        new = []
        for i, b in enumerate(self.blocks):
            x, kv = b.forward_cached(x, None if past is None else past[i])
            new.append(kv)
        return self.head(self.ln(x)), new


@torch.no_grad()
def generate(policy, offers, hints, G, gen=None, chunk=1024, reveal=None, prefix=None, greedy=False):
    """Sample G rollouts per prompt. offers [B, H, 2], hints [B, H], reveal [B, H] or None.
    Returns tokens [B*G, 1+4H] (torch, on the policy's device) and arrangements
    [B, G, H] (numpy). KV-cached: each step feeds only the tokens since the last action
    (previous ARR, then this step's reveal slot, offers and hint). Rollouts go `chunk` at a
    time: the cache for 8000 rollouts at H=32 is ~6 GB, more than the GPU has.

    prefix [B, G, H] (int, -1 = free): where >= 0 the arrangement at that step is forced to
    that value instead of sampled, so a rollout can start from a fixed prefix and a chosen
    next action (outcome_audit.py). greedy=True takes the argmax at every free step."""
    from teacher import act_pos, encode
    B, H = hints.shape
    dev = next(policy.parameters()).device
    tok = torch.tensor(encode(offers, hints, reveal=reveal), device=dev).repeat_interleave(G, 0)
    pos = act_pos(H)
    forced = None
    if prefix is not None:
        forced = torch.as_tensor(np.asarray(prefix), device=dev).reshape(B * G, H)
    for lo in range(0, tok.shape[0], chunk):
        rows = tok[lo:lo + chunk]
        past, start = None, 0
        for t in range(H):
            logits, past = policy.forward_cached(rows[:, start:pos[t] + 1], past)
            logits = logits[:, -1, ARR:ARR + S]
            if greedy:
                a = logits.argmax(-1)
            else:
                a = torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=gen)[:, 0]
            if forced is not None:
                f = forced[lo:lo + chunk, t]
                a = torch.where(f >= 0, f, a)
            rows[:, pos[t] + 1] = ARR + a
            start = pos[t] + 1
    arrs = (tok[:, pos + 1] - ARR).view(B, G, H).cpu().numpy()
    return tok, arrs


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
