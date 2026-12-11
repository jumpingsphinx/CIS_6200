"""RoPE decoder-only transformer, KV-cached sampling and schema-checked checkpoints."""
from dataclasses import asdict, dataclass
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from length_gen2.task import SCHEMA, Vocab


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 192
    n_layer: int = 6
    n_head: int = 6
    d_mlp: int = 768
    rope_base: float = 10000.0


def rope(x, pos, base):
    """Rotate x [B, h, T, d] by absolute positions pos [T]."""
    d = x.shape[-1]
    inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos.float()[:, None] * inv                          # [T, d/2]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.c = c
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.mlp = nn.Sequential(nn.Linear(c.d_model, c.d_mlp), nn.GELU(), nn.Linear(c.d_mlp, c.d_model))

    def forward(self, x, pos, cache=None):
        B, T, D = x.shape
        q, k, v = (z.view(B, T, self.c.n_head, -1).transpose(1, 2) for z in self.qkv(self.ln1(x)).split(D, -1))
        q, k = rope(q, pos, self.c.rope_base), rope(k, pos, self.c.rope_base)
        if cache is not None:
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        # causal over the full key range: query i sits at absolute position Tk - T + i
        Tk = k.shape[2]
        mask = torch.arange(Tk, device=x.device) <= (Tk - T + torch.arange(T, device=x.device))[:, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class Policy(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)

    def forward(self, tokens, caches=None):
        """Logits [B, T, V]. With caches (one dict per block), tokens continue the cached prefix."""
        start = caches[0]["k"].shape[2] if caches and "k" in caches[0] else 0
        pos = torch.arange(start, start + tokens.shape[1], device=tokens.device)
        x = self.emb(tokens)
        for i, b in enumerate(self.blocks):
            x = b(x, pos, None if caches is None else caches[i])
        return self.head(self.ln(x))


@torch.no_grad()
def generate(policy, prefix, n_new, pad, eos, G=1, temperature=1.0, gen=None, chunk=1024):
    """Free autoregressive sampling of n_new tokens after each prefix row, G samples per row.
    prefix [B, P] long -> [B*G, n_new] long; tokens after the first EOS are PAD.
    temperature <= 0 is greedy. No constraint on which tokens may appear where."""
    dev = next(policy.parameters()).device
    rows = torch.as_tensor(prefix, device=dev).long().repeat_interleave(G, 0)
    out = torch.full((rows.shape[0], n_new), pad, dtype=torch.long, device=dev)
    for lo in range(0, rows.shape[0], chunk):
        caches = [{} for _ in policy.blocks]
        logits = policy(rows[lo:lo + chunk], caches)[:, -1]
        done = torch.zeros(logits.shape[0], dtype=torch.bool, device=dev)
        for j in range(n_new):
            if temperature <= 0:
                nxt = logits.argmax(-1)
            else:
                nxt = torch.multinomial(torch.softmax(logits.float() / temperature, -1), 1, generator=gen)[:, 0]
            nxt = torch.where(done, torch.full_like(nxt, pad), nxt)
            out[lo:lo + chunk, j] = nxt
            done |= nxt == eos
            if done.all() or j + 1 == n_new:
                break
            logits = policy(nxt[:, None], caches)[:, -1]
    return out


def completion_logprobs(policy, prompts, comps):
    """Log-softmax over completion positions [N, L, V] and chosen-token log-probs [N, L]."""
    full = torch.cat([prompts, comps], 1)
    logits = policy(full)[:, prompts.shape[1] - 1:-1]
    logp = F.log_softmax(logits.float(), -1)
    return logp, logp.gather(-1, comps[..., None])[..., 0]


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(path, policy, vocab: Vocab, **meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"schema": vocab.schema, "vocab": vocab.to_dict(), "model_cfg": asdict(policy.cfg),
                "model": policy.state_dict(), **meta}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, dev=None):
    """(policy, vocab, payload). Refuses checkpoints without the current trace schema."""
    ck = torch.load(path, map_location=dev or "cpu", weights_only=False)
    if ck.get("schema") != SCHEMA:
        raise ValueError(f"{path}: trace schema {ck.get('schema')!r}, expected {SCHEMA!r}; legacy checkpoints are incompatible")
    vocab = Vocab(**ck["vocab"])
    cfg = ModelConfig(**ck["model_cfg"])
    if cfg.vocab_size != vocab.size:
        raise ValueError(f"{path}: model vocab {cfg.vocab_size} != schema vocab {vocab.size}")
    policy = Policy(cfg).to(dev or "cpu")
    policy.load_state_dict(ck["model"])
    return policy, vocab, ck
