"""Permutation state-tracking ("hat flips") task, 2-token-per-step CoT encoding, and SFT teacher.

Prompt gives the initial state and ALL swaps upfront; the model autoregressively generates
a 2-token-per-step CoT trace (copying each swap, then writing the updated state):

    Prompt:  BOS  STATE(s_0)  OP(op_0)  OP(op_1) ... OP(op_{H-1})  SEP
    CoT:     OP(op_0)  STATE(s_1)  OP(op_1)  STATE(s_2) ... OP(op_{H-1})  STATE(s_H)  EOS

Optional Stage 0 fallback (`n_ptrs > 0`): prepends a cyclic pointer token `PTR(p_t)` before
each prompt OP and each CoT step (`3` tokens per CoT step) if plain RoPE loses prompt-copy
alignment at H = 64/128.
"""
from dataclasses import dataclass
from functools import lru_cache
import itertools
import numpy as np


@dataclass(frozen=True)
class GroupSpec:
    n_items: int
    perms: tuple
    perm_index: dict
    S: int
    transpositions: tuple
    K: int
    swap_table: np.ndarray       # [S, K] int32: state after applying transposition k
    wrong_op_table: np.ndarray   # [K] int32: deterministic distinct wrong swap (k + 1) % K


@lru_cache(maxsize=8)
def get_group(n_items: int = 4) -> GroupSpec:
    if n_items not in (3, 4, 5):
        raise ValueError(f"n_items must be 3, 4, or 5; got {n_items}")
    perms = tuple(itertools.permutations(range(n_items)))
    perm_index = {p: i for i, p in enumerate(perms)}
    transpositions = tuple(itertools.combinations(range(n_items), 2))

    def _swap(p, ij):
        i, j = ij
        q = list(p)
        q[i], q[j] = q[j], q[i]
        return tuple(q)

    swap_table = np.array(
        [[perm_index[_swap(p, ij)] for ij in transpositions] for p in perms],
        dtype=np.int32,
    )
    K = len(transpositions)
    wrong_op_table = np.array([(k + 1) % K for k in range(K)], dtype=np.int32)
    return GroupSpec(
        n_items=n_items,
        perms=perms,
        perm_index=perm_index,
        S=len(perms),
        transpositions=transpositions,
        K=K,
        swap_table=swap_table,
        wrong_op_table=wrong_op_table,
    )


@dataclass(frozen=True)
class Vocab:
    n_items: int = 4
    n_ptrs: int = 0

    @property
    def group(self) -> GroupSpec:
        return get_group(self.n_items)

    @property
    def BOS(self) -> int:
        return 0

    @property
    def SEP(self) -> int:
        return 1

    @property
    def EOS(self) -> int:
        return 2

    @property
    def PAD(self) -> int:
        return 3

    @property
    def OP_OFFSET(self) -> int:
        return 4

    @property
    def STATE_OFFSET(self) -> int:
        return 4 + self.group.K

    @property
    def PTR_OFFSET(self) -> int:
        return 4 + self.group.K + self.group.S

    @property
    def size(self) -> int:
        return 4 + self.group.K + self.group.S + self.n_ptrs

    @property
    def prompt_op_width(self) -> int:
        return 1 if self.n_ptrs == 0 else 2

    @property
    def cot_step_width(self) -> int:
        return 2 if self.n_ptrs == 0 else 3

    def prompt_len(self, H: int) -> int:
        # BOS, s_0, [op_t or (ptr_t, op_t)]*H, SEP
        return 3 + self.prompt_op_width * H

    def cot_len(self, H: int) -> int:
        # [(op_t, s_t) or (ptr_t, op_t, s_t)]*H, EOS
        return self.cot_step_width * H + 1

    def seq_len(self, H: int) -> int:
        return self.prompt_len(H) + self.cot_len(H)


@dataclass
class EpisodeBatch:
    n_items: int
    H: int
    s0: np.ndarray        # [N] int32 initial state
    ops: np.ndarray       # [N, H] int32 transposition ids
    states: np.ndarray    # [N, H] int32 true state AFTER step t
    ptr_start: np.ndarray # [N] int32 starting cyclic pointer index (unused when n_ptrs=0)


def apply_ops(s0: np.ndarray, ops: np.ndarray, group: GroupSpec) -> np.ndarray:
    """Apply ops [..., H] starting from s0 [...] -> states [..., H]."""
    s0 = np.asarray(s0, dtype=np.int32)
    ops = np.asarray(ops, dtype=np.int32)
    cur = s0.copy()
    H = ops.shape[-1]
    out = np.empty(ops.shape, dtype=np.int32)
    for t in range(H):
        cur = group.swap_table[cur, ops[..., t]]
        out[..., t] = cur
    return out


def sample_episodes(
    n: int,
    H: int,
    rng: np.random.Generator,
    n_items: int = 4,
    n_ptrs: int = 0,
    random_init: bool = True,
) -> EpisodeBatch:
    group = get_group(n_items)
    if random_init:
        s0 = rng.integers(0, group.S, size=n, dtype=np.int32)
    else:
        s0 = np.zeros(n, dtype=np.int32)
    ops = rng.integers(0, group.K, size=(n, H), dtype=np.int32)
    states = apply_ops(s0, ops, group)
    ptr_start = rng.integers(0, max(1, n_ptrs), size=n, dtype=np.int32) if n_ptrs > 0 else np.zeros(n, dtype=np.int32)
    return EpisodeBatch(n_items=n_items, H=H, s0=s0, ops=ops, states=states, ptr_start=ptr_start)


def encode_prompts(batch: EpisodeBatch, vocab: Vocab) -> np.ndarray:
    """Encode prompt tokens [N, prompt_len(H)] int64."""
    N, H = batch.ops.shape
    plen = vocab.prompt_len(H)
    tok = np.empty((N, plen), dtype=np.int64)
    tok[:, 0] = vocab.BOS
    tok[:, 1] = vocab.STATE_OFFSET + batch.s0
    if vocab.n_ptrs == 0:
        tok[:, 2:2 + H] = vocab.OP_OFFSET + batch.ops
    else:
        ptrs = (batch.ptr_start[:, None] + np.arange(H)[None, :]) % vocab.n_ptrs
        tok[:, 2:2 + 2 * H:2] = vocab.PTR_OFFSET + ptrs
        tok[:, 3:2 + 2 * H:2] = vocab.OP_OFFSET + batch.ops
    tok[:, -1] = vocab.SEP
    return tok


def encode_cot(
    ops: np.ndarray,
    states: np.ndarray,
    vocab: Vocab,
    ptr_start: np.ndarray | None = None,
) -> np.ndarray:
    """Encode CoT tokens [..., cot_len(H)] int64 from ops [..., H] and states [..., H]."""
    ops = np.asarray(ops, dtype=np.int64)
    states = np.asarray(states, dtype=np.int64)
    H = ops.shape[-1]
    shape = ops.shape[:-1]
    clen = vocab.cot_len(H)
    out = np.empty(shape + (clen,), dtype=np.int64)
    if vocab.n_ptrs == 0:
        out[..., 0:2 * H:2] = vocab.OP_OFFSET + ops
        out[..., 1:2 * H:2] = vocab.STATE_OFFSET + states
    else:
        if ptr_start is None:
            ptr_start = np.zeros(shape, dtype=np.int64)
        else:
            ptr_start = np.asarray(ptr_start, dtype=np.int64)
        ptrs = (ptr_start[..., None] + np.arange(H)) % vocab.n_ptrs
        out[..., 0:3 * H:3] = vocab.PTR_OFFSET + ptrs
        out[..., 1:3 * H:3] = vocab.OP_OFFSET + ops
        out[..., 2:3 * H:3] = vocab.STATE_OFFSET + states
    out[..., -1] = vocab.EOS
    return out


def encode_full(
    batch: EpisodeBatch,
    vocab: Vocab,
    cot_ops: np.ndarray | None = None,
    cot_states: np.ndarray | None = None,
) -> np.ndarray:
    """Concatenate prompt + CoT tokens -> [N, seq_len(H)] int64."""
    prompt = encode_prompts(batch, vocab)
    ops = batch.ops if cot_ops is None else cot_ops
    states = batch.states if cot_states is None else cot_states
    cot = encode_cot(ops, states, vocab, batch.ptr_start)
    return np.concatenate([prompt, cot], axis=-1)


@dataclass
class ParsedCoT:
    pred_ops: np.ndarray     # [..., H] int32, -1 if invalid or after premature EOS
    pred_states: np.ndarray  # [..., H] int32, -1 if invalid or after premature EOS
    eos_ok: np.ndarray       # [...] bool: EOS at exact final slot and nowhere earlier
    format_ok: np.ndarray    # [...] bool: eos_ok and every op/state token in valid range
    token_active: np.ndarray # [..., cot_len] bool: tokens up to and including first EOS


def parse_cot(cot_tokens: np.ndarray, H: int, vocab: Vocab) -> ParsedCoT:
    """Parse generated CoT tokens [..., cot_len(H)] into per-step ops/states and validity flags."""
    tok = np.asarray(cot_tokens, dtype=np.int64)
    clen = vocab.cot_len(H)
    assert tok.shape[-1] == clen, (tok.shape, clen)
    lead = tok.shape[:-1]
    is_eos = tok == vocab.EOS
    any_eos = is_eos.any(axis=-1)
    first_eos = np.where(any_eos, is_eos.argmax(axis=-1), clen)
    pos = np.arange(clen)
    token_active = pos <= first_eos[..., None]  # includes first EOS, excludes padding after it
    eos_ok = any_eos & (first_eos == clen - 1)

    w = vocab.cot_step_width
    op_off = 0 if vocab.n_ptrs == 0 else 1
    st_off = 1 if vocab.n_ptrs == 0 else 2

    raw_op = tok[..., op_off:w * H:w]
    raw_st = tok[..., st_off:w * H:w]
    op_pos = np.arange(H) * w + op_off
    st_pos = np.arange(H) * w + st_off
    op_before_eos = op_pos < first_eos[..., None]
    st_before_eos = st_pos < first_eos[..., None]

    op_valid = op_before_eos & (raw_op >= vocab.OP_OFFSET) & (raw_op < vocab.OP_OFFSET + vocab.group.K)
    st_valid = st_before_eos & (raw_st >= vocab.STATE_OFFSET) & (raw_st < vocab.STATE_OFFSET + vocab.group.S)

    pred_ops = np.where(op_valid, raw_op - vocab.OP_OFFSET, -1).astype(np.int32)
    pred_states = np.where(st_valid, raw_st - vocab.STATE_OFFSET, -1).astype(np.int32)
    format_ok = eos_ok & op_valid.all(axis=-1) & st_valid.all(axis=-1)
    if vocab.n_ptrs > 0:
        raw_ptr = tok[..., 0:w * H:w]
        ptr_pos = np.arange(H) * w
        ptr_valid = (ptr_pos < first_eos[..., None]) & (raw_ptr >= vocab.PTR_OFFSET) & (raw_ptr < vocab.PTR_OFFSET + vocab.n_ptrs)
        format_ok = format_ok & ptr_valid.all(axis=-1)

    return ParsedCoT(
        pred_ops=pred_ops,
        pred_states=pred_states,
        eos_ok=eos_ok.reshape(lead),
        format_ok=format_ok.reshape(lead),
        token_active=token_active,
    )


@dataclass(frozen=True)
class TeacherConfig:
    """Imperfect SFT teacher providing exploration support for GRPO.

    Modes:
      markov  always transitions from its own previous emitted state (no recovery demos).
      mixed   when previous emitted state is off-track, recovers directly to ground truth
              (true op_t, true s_t) with probability `p_recover`, else transitions normally.
    """
    mode: str = "mixed"
    p_follow: float = 0.85
    p_wrong_swap: float = 0.06
    p_stale: float = 0.06
    p_wrong_copy: float = 0.03
    p_recover: float = 0.20

    def __post_init__(self):
        tot = self.p_follow + self.p_wrong_swap + self.p_stale + self.p_wrong_copy
        if abs(tot - 1.0) > 1e-6:
            raise ValueError(f"Teacher kind probs must sum to 1.0, got {tot}")
        if self.mode not in ("markov", "mixed"):
            raise ValueError(f"Unknown teacher mode: {self.mode}")


def teacher_step_entropy(cfg: TeacherConfig) -> float:
    """Exact irreducible per-step entropy (nats) of the Markov teacher's 4 mutually exclusive outcomes."""
    probs = np.array([cfg.p_follow, cfg.p_wrong_swap, cfg.p_stale, cfg.p_wrong_copy], dtype=np.float64)
    probs = probs[probs > 0]
    return float(-(probs * np.log(probs)).sum())


def teacher_token_entropy(cfg: TeacherConfig, H: int, vocab: Vocab) -> float:
    """Exact per-CoT-token irreducible CE floor (nats) for the Markov teacher at horizon H."""
    # Each step contributes teacher_step_entropy nats across `cot_step_width` tokens; EOS is deterministic (0 nats).
    return float(H * teacher_step_entropy(cfg) / vocab.cot_len(H))


def sample_teacher_cot(
    batch: EpisodeBatch,
    cfg: TeacherConfig,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample imperfect teacher CoT (cot_ops [N, H], cot_states [N, H], kinds [N, H]).

    Kind codes:
      0 = follow (true op, apply true op to prev emitted state)
      1 = wrong_swap (true op, apply wrong_op(op) to prev emitted state)
      2 = stale (true op, repeat prev emitted state)
      3 = wrong_copy (emit wrong_op(op) AND apply wrong_op(op) to prev emitted state)
      4 = recover (mixed mode only: when prev emitted != prev true, emit true op & true state)
    """
    group = get_group(batch.n_items)
    N, H = batch.ops.shape
    cot_ops = np.empty((N, H), dtype=np.int32)
    cot_states = np.empty((N, H), dtype=np.int32)
    kinds = np.empty((N, H), dtype=np.int8)

    cum = np.cumsum([cfg.p_follow, cfg.p_wrong_swap, cfg.p_stale, cfg.p_wrong_copy])
    cur = batch.s0.copy()

    for t in range(H):
        true_op = batch.ops[:, t]
        wrong_op = group.wrong_op_table[true_op]
        true_st = batch.states[:, t]

        u = rng.random(N)
        k = (u[:, None] > cum[None, :-1]).sum(axis=-1).astype(np.int8)

        emitted_op = np.where(k == 3, wrong_op, true_op)
        st_follow = group.swap_table[cur, true_op]
        st_wrong = group.swap_table[cur, wrong_op]
        emitted_st = np.where(
            k == 0,
            st_follow,
            np.where(k == 2, cur, st_wrong),
        )

        if cfg.mode == "mixed" and t > 0 and cfg.p_recover > 0.0:
            off_track = cur != batch.states[:, t - 1]
            rec = off_track & (rng.random(N) < cfg.p_recover)
            emitted_op = np.where(rec, true_op, emitted_op)
            emitted_st = np.where(rec, true_st, emitted_st)
            k = np.where(rec, np.int8(4), k)

        cot_ops[:, t] = emitted_op
        cot_states[:, t] = emitted_st
        kinds[:, t] = k
        cur = emitted_st

    return cot_ops, cot_states, kinds
