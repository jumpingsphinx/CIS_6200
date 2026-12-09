"""RoPE decoder-only transformer, KV-cached CoT generation, and synthetic error-injection probe."""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from length_gen.task import EpisodeBatch, Vocab, encode_cot, encode_prompts, get_group


@dataclass
class ModelConfig:
    vocab_size: int = 34
    d_model: int = 128
    n_layer: int = 6
    n_head: int = 4
    d_mlp: int = 512
    rope_base: float = 10000.0
    max_pos: int = 2048
    pos_jitter_max: int = 0  # randomized position offset range during training (Ruoss et al.)

    def __post_init__(self):
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("d_head must be even for RoPE")


def _build_rope_cache(max_pos: int, d_head: int, base: float, device: torch.device):
    inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head))
    t = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [max_pos, d_head/2]
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x [B, n_head, T, d_head]. cos/sin broadcast to [B, 1, T, d_head/2]."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class RoPEBlock(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.proj = nn.Linear(c.d_model, c.d_model)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(c.d_model, c.d_mlp),
            nn.GELU(),
            nn.Linear(c.d_mlp, c.d_model),
        )
        self.n_head = c.n_head

    def _qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q = q.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, D // self.n_head).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        return q, k, v

    def _out(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x = x + self.proj(y.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self._qkv(x, cos, sin)
        return self._out(x, F.scaled_dot_product_attention(q, k, v, is_causal=True))

    def forward_cached(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past: tuple[torch.Tensor, torch.Tensor] | None,
    ):
        q, k, v = self._qkv(x, cos, sin)
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        T, Tk = q.shape[2], k.shape[2]
        if past is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif T == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            mask = torch.arange(Tk, device=x.device) <= (Tk - T + torch.arange(T, device=x.device))[:, None]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self._out(x, y), (k, v)


class RoPEPolicy(nn.Module):
    def __init__(self, c: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(RoPEBlock(c) for _ in range(c.n_layer))
        self.ln = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        d_head = c.d_model // c.n_head
        cos, sin = _build_rope_cache(c.max_pos, d_head, c.rope_base, torch.device("cpu"))
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)

    def _get_cos_sin(self, pos_ids: torch.Tensor, dtype: torch.dtype):
        """Return cos, sin broadcastable to [B, 1, T, d_head/2] for pos_ids [T] or [B, T]."""
        need = int(pos_ids.max().item()) + 1
        if need > self._rope_cos.shape[0]:
            new_max = max(need, self._rope_cos.shape[0] * 2)
            d_head = self.cfg.d_model // self.cfg.n_head
            cos, sin = _build_rope_cache(new_max, d_head, self.cfg.rope_base, pos_ids.device)
            self._rope_cos = cos
            self._rope_sin = sin
        cos = self._rope_cos[pos_ids].to(dtype=dtype)
        sin = self._rope_sin[pos_ids].to(dtype=dtype)
        if pos_ids.ndim == 1:
            return cos[None, None, :, :], sin[None, None, :, :]
        return cos[:, None, :, :], sin[:, None, :, :]

    def forward(self, tokens: torch.Tensor, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
        """Full-vocab logits [B, T, vocab_size]."""
        B, T = tokens.shape
        if pos_ids is None:
            pos_ids = torch.arange(T, device=tokens.device)
        x = self.tok(tokens)
        cos, sin = self._get_cos_sin(pos_ids, x.dtype)
        for b in self.blocks:
            x = b(x, cos, sin)
        return self.head(self.ln(x))

    def forward_cached(
        self,
        tokens: torch.Tensor,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_ids: torch.Tensor | None = None,
    ):
        T = tokens.shape[1]
        start = 0 if past is None else past[0][0].shape[2]
        if pos_ids is None:
            pos_ids = torch.arange(start, start + T, device=tokens.device)
        x = self.tok(tokens)
        cos, sin = self._get_cos_sin(pos_ids, x.dtype)
        new_past = []
        for i, b in enumerate(self.blocks):
            x, kv = b.forward_cached(x, cos, sin, None if past is None else past[i])
            new_past.append(kv)
        return self.head(self.ln(x)), new_past


def sample_pos_ids(B: int, T: int, jitter_max: int, device: torch.device, rng: np.random.Generator | None = None) -> torch.Tensor:
    """Position ids [B, T] with optional random starting offset in [0, jitter_max]."""
    base = torch.arange(T, device=device, dtype=torch.long)[None, :]
    if jitter_max <= 0:
        return base.expand(B, T)
    if rng is None:
        offsets = torch.randint(0, jitter_max + 1, (B, 1), device=device)
    else:
        offsets = torch.tensor(rng.integers(0, jitter_max + 1, size=(B, 1)), device=device, dtype=torch.long)
    return base + offsets


@torch.no_grad()
def generate_cot(
    policy: RoPEPolicy,
    prompts: np.ndarray | torch.Tensor,
    H: int,
    vocab: Vocab,
    G: int = 1,
    temperature: float = 1.0,
    gen: torch.Generator | None = None,
    chunk: int = 1024,
) -> tuple[torch.Tensor, np.ndarray]:
    """Autoregressively sample G CoT rollouts per prompt.

    prompts: [B, prompt_len(H)] int64.
    Returns:
      full_tokens: [B*G, prompt_len(H) + cot_len(H)] torch.long on policy's device
      cot_tokens:  [B, G, cot_len(H)] np.int64 (padded with vocab.PAD after first EOS)
    """
    dev = next(policy.parameters()).device
    if isinstance(prompts, np.ndarray):
        pt = torch.tensor(prompts, dtype=torch.long, device=dev)
    else:
        pt = prompts.to(device=dev, dtype=torch.long)
    B, plen = pt.shape
    clen = vocab.cot_len(H)
    assert plen == vocab.prompt_len(H), (plen, vocab.prompt_len(H))

    full = torch.full((B * G, plen + clen), vocab.PAD, dtype=torch.long, device=dev)
    full[:, :plen] = pt.repeat_interleave(G, dim=0)

    for lo in range(0, B * G, chunk):
        rows = full[lo:lo + chunk]
        n_rows = rows.shape[0]
        logits, past = policy.forward_cached(rows[:, :plen], past=None)
        next_logits = logits[:, -1, :]
        done = torch.zeros(n_rows, dtype=torch.bool, device=dev)
        for j in range(clen):
            if temperature <= 0.0:
                nxt = next_logits.argmax(dim=-1)
            else:
                probs = torch.softmax(next_logits.float() / temperature, dim=-1)
                nxt = torch.multinomial(probs, 1, generator=gen)[:, 0]
            nxt = torch.where(done, torch.full_like(nxt, vocab.PAD), nxt)
            rows[:, plen + j] = nxt
            done = done | (nxt == vocab.EOS)
            if j + 1 < clen:
                if done.all():
                    break
                step_logits, past = policy.forward_cached(nxt[:, None], past=past)
                next_logits = step_logits[:, -1, :]

    cot_np = full[:, plen:].view(B, G, clen).cpu().numpy()
    return full, cot_np


@torch.no_grad()
def run_recovery_probe(
    policy: RoPEPolicy,
    batch: EpisodeBatch,
    vocab: Vocab,
    probe_steps: tuple[int, ...] = (3,),
    corrupt_kind: str = "wrong_swap",
) -> dict[int, dict[str, float]]:
    """Synthetic error-injection probe at step t: corrupt STATE(s_t) in an otherwise clean CoT
    prefix, feed the clean OP(op_{t+1}), and measure next-state probabilities at step t+1.

    Returns dict[t -> {recompute_true, blind_propagate, stale, other, op_copy_acc}].
    """
    dev = next(policy.parameters()).device
    group = get_group(batch.n_items)
    N, H = batch.ops.shape
    prompts = encode_prompts(batch, vocab)
    clean_cot = encode_cot(batch.ops, batch.states, vocab, batch.ptr_start)
    plen = vocab.prompt_len(H)
    w = vocab.cot_step_width
    op_off = 0 if vocab.n_ptrs == 0 else 1
    st_off = 1 if vocab.n_ptrs == 0 else 2

    out = {}
    for t in probe_steps:
        if t < 0 or t + 1 >= H:
            continue
        prev_st = batch.s0 if t == 0 else batch.states[:, t - 1]
        if corrupt_kind == "wrong_swap":
            corrupt_st = group.swap_table[prev_st, group.wrong_op_table[batch.ops[:, t]]]
        elif corrupt_kind == "stale":
            corrupt_st = prev_st
        else:
            raise ValueError(corrupt_kind)

        cot_corrupt = clean_cot.copy()
        cot_corrupt[:, t * w + st_off] = vocab.STATE_OFFSET + corrupt_st

        # Prefix up through step t+1's OP token (predicting step t+1's STATE token)
        end_op_pos = plen + (t + 1) * w + op_off
        seq = np.concatenate([prompts, cot_corrupt], axis=-1)[:, :end_op_pos + 1]
        logits = policy(torch.tensor(seq, dtype=torch.long, device=dev))

        # Check OP copy accuracy at step t+1 (predicted right before op_off)
        op_logits = logits[:, end_op_pos - 1, :]
        op_probs = torch.softmax(op_logits.float(), dim=-1).cpu().numpy()
        true_op_tok = vocab.OP_OFFSET + batch.ops[:, t + 1]
        op_copy_acc = float(op_probs[np.arange(N), true_op_tok].mean())

        # Check STATE prediction distribution at step t+1 (from end_op_pos)
        st_logits = logits[:, end_op_pos, :]
        st_probs = torch.softmax(st_logits.float(), dim=-1).cpu().numpy()

        true_next = batch.states[:, t + 1]
        prop_next = group.swap_table[corrupt_st, batch.ops[:, t + 1]]

        p_true = st_probs[np.arange(N), vocab.STATE_OFFSET + true_next]
        p_prop = st_probs[np.arange(N), vocab.STATE_OFFSET + prop_next]
        p_stale = st_probs[np.arange(N), vocab.STATE_OFFSET + corrupt_st]
        # Avoid double counting if prop_next == true_next (impossible for distinct states under bijection)
        out[int(t)] = {
            "recompute_true": float(p_true.mean()),
            "blind_propagate": float(p_prop.mean()),
            "stale": float(p_stale.mean()),
            "other": float(np.maximum(0.0, 1.0 - p_true - p_prop - p_stale).mean()),
            "op_copy_acc": op_copy_acc,
        }
    return out


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
