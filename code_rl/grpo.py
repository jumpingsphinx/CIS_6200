"""GRPO with LoRA on the generated pipeline tasks (code_rl.chain). The code analog of grpo.py.

Same credit and estimators as the toy (bench.advantages / bench.group_weight are imported, not
re-implemented). Per iteration:

  sample B tasks x G completions at temperature T from the current policy
  -> score every completion once (chain.score_rollout: exact per-step bits, no LLM)
  -> verdicts [B, G, H] from the arm's suite (chain.verdicts)
  -> advantages [B, G, H] (bench.advantages: per_step | end_only | end_binary)
  -> per-token advantage: the tokens of step_t's function get A_t; every other completion
     token (fences, preamble, prose) gets the rollout's mean A, so format stays under pressure
  -> ppo_epochs passes of the PPO-clipped surrogate (ratio = 1 on the first, so ppo_epochs = 1
     is plain on-policy policy gradient, as in bench.py) + beta * KL(pi || ref), the sampled
     k3 estimator per token; ref = the base model (LoRA adapter disabled).

Arms (reward suite; the truth is always the complete suite):
  oracle      complete
  flips       complete, each step verdict flipped with probability --flip-rate
  incomplete  inputs reaching a blind step's boundary dropped (accepts both readings there)
  wrong       blind steps expect their other reading (the toy's blind spot)

Blind steps are chosen by primitive (--blind-prim): every step of the task that uses it. With
--require-blind (default) training and validation tasks all contain that primitive. --blind-pos last
keeps only tasks that use it exactly once, as the final step (the toy's blind spot placed at the end:
no later verdict follows it); the default, any, leaves its position to the generator.

Gating (the code analog of bench.credit_advantages): --flag-credit outcome replaces the credit at the
steps an audit flagged by the trusted end result (the finished program passes the complete suite).
The flagged steps are those using a primitive in --flag-prims, the list `code_rl.chain_outcome gate`
derives from the audit; it is not --blind-prim. Without --flag-credit nothing changes.

  python -m code_rl.grpo --out runs/grpo_dbg --model Qwen/Qwen2.5-0.5B-Instruct --iters 2 --B 2 --G 4
  python -m code_rl.grpo --out runs/grpo_H4_wrong_rotate_ps --arm wrong --blind-prim rotate --credit per_step
"""
import argparse
import json
import os
import pickle
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from bench import advantages, group_weight
from . import chain
from .audit import append_jsonl, read_jsonl
from .data import extract_code


@dataclass
class Config:
    out: str = "runs/grpo_dbg"
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    H: int = 4
    arm: str = "oracle"            # oracle | flips | incomplete | wrong
    blind_prim: str = "rotate"
    prompt: str = "v1"             # chain.step_text version: v1 (audited, piloted) | v2 examples | v3 hints
    require_blind: bool = True
    blind_pos: str = "any"         # any | last: where the blind primitive sits (last: once, as the final step)
    flip_rate: float = 0.0         # flips arm: per-step verdict flip probability
    credit: str = "per_step"       # per_step | end_only | end_binary (bench.advantages)
    estimator: str = "grpo"        # bench.group_weight
    flag_credit: str = ""          # credit at flagged steps instead of `credit`: "" (no gating) | outcome
    flag_prims: str = ""           # flagged steps: those using one of these primitives (comma-separated)
    B: int = 8                     # tasks per iteration
    G: int = 8                     # completions per task
    iters: int = 200
    lr: float = 1e-5
    beta_kl: float = 0.02
    clip: float = 0.2
    ppo_epochs: int = 1
    micro: int = 4                 # sequences per forward/backward
    gen_batch: int = 0             # prompts per generate() call (0: all at once); bounds the KV cache
    temperature: float = 0.7
    max_new_tokens: int = 0        # 0: 96 per step + 64, as in the audit
    lora_r: int = 16
    lora_alpha: int = 32
    n_train: int = 2000
    n_val: int = 64
    k_val: int = 4                 # samples per val task at eval
    eval_batch: int = 0            # val tasks per eval generate() call (0: B); speed only
    eval_every: int = 10
    pool_dir: str = ""             # cache task pools here (pickles; see make_pool); "" = regenerate
    save_every: int = 25
    grad_ckpt: bool = True
    seed: int = 0


# ------------------------------------------------------------------ pure parts (tested without a model)

def blind_steps(task, prim):
    return [t for t, s in enumerate(task["steps"]) if s["prim"] == prim]


def pool_path(cache_dir, n, H, seed, prim, pos="any"):
    return os.path.join(cache_dir, f"pool_H{H}_n{n}_s{seed}_{prim}{'' if pos == 'any' else '_' + pos}.pkl")


def keeps(task, prim, pos="any"):
    """The pool filter: the task contains `prim` (any), or uses it exactly once, as its final step (last)."""
    b = blind_steps(task, prim)
    if pos == "any":
        return bool(b)
    if pos == "last":
        return b == [len(task["steps"]) - 1]
    raise ValueError(f"blind_pos must be any or last, got {pos!r}")


def make_pool(n, H, seed, prim=None, cache_dir="", pos="any"):
    """n tasks, each containing `prim` if given (generated in rounds and filtered; `pos` as in keeps).
    Deterministic in (n, H, seed, prim, pos); pos = any gives the pools of the earlier runs unchanged.
    With cache_dir the pool is read from / written to a pickle there: at H = 32 a
    task takes about 2 s to generate (rejection sampling), so a 1600-task round is about an hour."""
    if prim is None and pos != "any":
        raise ValueError("blind_pos needs a blind primitive in every task (--require-blind)")
    path = pool_path(cache_dir, n, H, seed, prim, pos) if cache_dir else ""
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    out, s = [], seed
    while len(out) < n:
        # tries only bounds the rejection loop, so raising it leaves every pool that already
        # generated unchanged; the default 500 fails at H = 32
        ts = chain.make_tasks(max(64, 2 * (n - len(out))), H, s, tries=50_000)
        out += [t for t in ts if prim is None or keeps(t, prim, pos)]
        s += 10_007
    out = out[:n]
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(out, f)
        os.replace(path + ".tmp", path)
    return out


def reward_verdicts(task, row, cfg, rng):
    """[H] verdicts the policy is trained on, under the configured arm."""
    blind = blind_steps(task, cfg.blind_prim)
    if cfg.arm in ("oracle", "flips"):
        v = chain.verdicts(task, row, "complete")
        if cfg.arm == "flips":
            v = v ^ (rng.random(v.shape) < cfg.flip_rate)
        return v
    if cfg.arm in ("incomplete", "wrong"):
        return chain.verdicts(task, row, cfg.arm, blind)
    raise ValueError(cfg.arm)


def gated_prims(cfg):
    """The primitives whose steps are gated. A gate needs both the credit and the steps: one without the other is an error."""
    prims = [p for p in cfg.flag_prims.split(",") if p]
    if bool(cfg.flag_credit) != bool(prims):
        raise ValueError(f"gating needs both --flag-credit and --flag-prims (got {cfg.flag_credit!r}, {cfg.flag_prims!r})")
    unknown = [p for p in prims if p not in chain.PRIMS]
    if unknown:
        raise ValueError(f"unknown primitives in --flag-prims: {unknown}")
    return prims


def flagged_steps(task, prims):
    """[H] bool: the steps an audit flagged, i.e. the ones using a primitive in `prims`."""
    return np.array([s["prim"] in prims for s in task["steps"]], bool)


def credit_advantages(v, win, flagged, cfg):
    """cfg.credit everywhere; at flagged steps cfg.flag_credit instead (if set). v [B, G, H] the arm's
    verdicts, win [B, G] the trusted end result (the finished program is right), flagged [B, H].
    'outcome' is the end result weighted within the group, the same number on every flagged step."""
    A = advantages(v, cfg.credit, cfg.estimator)
    if not cfg.flag_credit:
        return A
    if cfg.flag_credit != "outcome":
        raise ValueError(cfg.flag_credit)
    return np.where(flagged[:, None, :], group_weight(win, cfg.estimator)[..., None], A)


def token_char_starts(tok, ids):
    """Character offset in the decoded completion where each generated token starts."""
    out, prev = [], 0
    for i in range(len(ids)):
        out.append(prev)
        prev = len(tok.decode(ids[:i + 1], skip_special_tokens=True))
    return out


def token_advantages(spans, char_starts, A, n_tok):
    """Per-token advantage [n_tok] for one completion. spans: step_char_spans of its text;
    char_starts: token_char_starts; A: [H] step advantages. Tokens inside step_t's span get A_t,
    all others the mean of A. Positions past n_tok (padding) are not included."""
    a = np.full(n_tok, float(np.mean(A)))
    cs = np.asarray(char_starts[:n_tok])
    for t, sp in enumerate(spans):
        if sp is not None:
            a[(cs >= sp[0]) & (cs < sp[1])] = A[t]
    return a


# ------------------------------------------------------------------ model parts

def load_policy(cfg, dev):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    lm = AutoModelForCausalLM.from_pretrained(cfg.model, dtype=dtype).to(dev)
    if cfg.grad_ckpt:
        lm.gradient_checkpointing_enable()
        lm.enable_input_require_grads()
    lora = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    policy = get_peft_model(lm, lora)
    adapter = adapter_dir(cfg.out)
    if adapter:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(policy, load_file(os.path.join(adapter, "adapter_model.safetensors")))
        print(f"[grpo] resumed adapter from {adapter}", flush=True)
    return tok, policy


def chat_ids(tok, prompts):
    return [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                    add_generation_prompt=True) for p in prompts]


def free_cache(dev):
    """The MPS allocator otherwise keeps each phase's peak (KV cache, activations) resident."""
    import torch
    if dev == "mps":
        torch.mps.empty_cache()


def sample(policy, tok, prompts, k, cfg, dev):
    """[len(prompts) * k] (prompt ids, completion ids) as python lists, and the texts."""
    import torch
    if 0 < cfg.gen_batch < len(prompts):
        seqs, texts = [], []
        for i in range(0, len(prompts), cfg.gen_batch):
            s, t = sample(policy, tok, prompts[i:i + cfg.gen_batch], k, cfg, dev)
            seqs += s
            texts += t
        return seqs, texts
    enc = tok(chat_ids(tok, prompts), return_tensors="pt", padding=True).to(dev)
    policy.eval()
    with torch.no_grad():
        ids = policy.generate(**enc, do_sample=True, temperature=cfg.temperature, top_p=1.0, top_k=0, repetition_penalty=1.0, use_cache=True,
                              num_return_sequences=k, max_new_tokens=cfg.max_new_tokens,
                              pad_token_id=tok.pad_token_id)
    P = enc["input_ids"].shape[1]
    seqs = []
    for r in range(ids.shape[0]):
        p = enc["input_ids"][r // k][enc["attention_mask"][r // k].bool()].tolist()
        c = ids[r, P:].tolist()
        while c and c[-1] == tok.pad_token_id:
            c.pop()
        seqs.append((p, c))
    texts = [tok.decode(c, skip_special_tokens=True) for _, c in seqs]
    del ids, enc
    free_cache(dev)
    return seqs, texts


def seq_logp(model, seqs, dev, temperature, pad_id):
    """Per-token log-prob of each completion token (at the sampling temperature),
    [N, Lc] padded with 0, and the mask."""
    import torch
    L = max(len(p) + len(c) for p, c in seqs)
    Lc = max(len(c) for _, c in seqs)
    inp = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, (p, c) in enumerate(seqs):                      # left padding, as at sampling
        s = p + c
        inp[i, L - len(s):] = torch.tensor(s)
        att[i, L - len(s):] = 1
    inp, att = inp.to(dev), att.to(dev)
    pos = (att.cumsum(-1) - 1).clamp(min=0)               # as generate() does under left padding
    logits = model(input_ids=inp, attention_mask=att, position_ids=pos).logits[:, L - Lc - 1:-1].float() / temperature
    tgt = inp[:, L - Lc:]
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[..., None])[..., 0]
    mask = torch.zeros_like(lp)
    for i, (_, c) in enumerate(seqs):                      # completion is right-aligned
        mask[i, Lc - len(c):] = 1
    return lp * mask, mask


def right_align(rows, Lc):
    """[N, Lc] array of per-token values right-aligned to match seq_logp's layout."""
    out = np.zeros((len(rows), Lc))
    for i, r in enumerate(rows):
        if len(r):
            out[i, Lc - len(r):] = r
    return out


def score_all(tasks, texts, pool):
    jobs = [(t, extract_code(x)) for t, x in zip(tasks, texts)]
    return list(pool.map(lambda j: chain.score_rollout(j[0], j[1]), jobs))


def evaluate(policy, tok, val, cfg, dev, pool):
    """Truth (complete suite) and the arm's reward on val tasks, and the kind written at
    blind steps: the observables the predictions are about."""
    rng = np.random.default_rng(12345)
    truth, reward, kinds_b, kinds_all, ok = [], [], [], [], []
    n = cfg.eval_batch or cfg.B
    for i in range(0, len(val), max(1, n)):
        part = val[i:i + n]
        _, texts = sample(policy, tok, [chain.build_prompt(t, cfg.prompt) for t in part], cfg.k_val, cfg, dev)
        ts = [t for t in part for _ in range(cfg.k_val)]
        for t, row in zip(ts, score_all(ts, texts, pool)):
            v = chain.verdicts(t, row, "complete")
            truth.append(v[-1])
            reward.append(reward_verdicts(t, row, cfg, rng).mean())
            kinds_all.append(row["kinds"])
            kinds_b += [row["kinds"][b] for b in blind_steps(t, cfg.blind_prim)]
            ok.append(v.mean())
    kb = np.array(kinds_b) if kinds_b else np.array(["n"])
    ka = np.array([c for k in kinds_all for c in k])
    return {"truth_success": float(np.mean(truth)), "truth_step": float(np.mean(ok)),
            "reward_mean": float(np.mean(reward)),
            "blind_r": float((kb == "r").mean()), "blind_o": float((kb == "o").mean()),
            "blind_n": float((kb == "n").mean()),
            "all_r": float((ka == "r").mean()), "all_o": float((ka == "o").mean())}


def save_adapter(policy, out, it):
    """Save the adapter and the iteration it has finished (it.json inside it) so that a copy of the
    folder taken at any moment (a Modal volume commit) holds one complete adapter: write a fresh
    adapter.tmp, then swap it in by two renames. Between them only adapter.old exists, which
    adapter_dir falls back to."""
    tmp, cur, old = (os.path.join(out, d) for d in ("adapter.tmp", "adapter", "adapter.old"))
    shutil.rmtree(tmp, ignore_errors=True)
    policy.save_pretrained(tmp)
    with open(os.path.join(tmp, "it.json"), "w") as f:
        json.dump({"it": it}, f)
    shutil.rmtree(old, ignore_errors=True)
    if os.path.isdir(cur):
        os.rename(cur, old)
    os.rename(tmp, cur)
    shutil.rmtree(old, ignore_errors=True)


def adapter_dir(out):
    """The saved adapter folder (complete: it.json is written last), or None."""
    for d in ("adapter", "adapter.old"):
        p = os.path.join(out, d)
        if os.path.exists(os.path.join(p, "it.json")) or (
                d == "adapter" and os.path.exists(os.path.join(p, "adapter_config.json"))):
            return p
    return None


def read_jsonl_tolerant(path):
    """read_jsonl, skipping a line cut off mid-write (a crash or a commit during an append)."""
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return rows


def resume_point(out, hist_path):
    """Iteration to resume from: the one the saved adapter has finished (adapter/it.json), not the last
    one logged, which can be up to save_every - 1 later. History past that point is dropped, so the
    rerun iterations are not logged twice. A run whose adapter has no it.json (saved before it
    existed) resumes from the last logged iteration, as before."""
    rows = read_jsonl_tolerant(hist_path)
    a = adapter_dir(out)
    legacy = os.path.join(out, "adapter_it.json")       # 575b608..: marker beside the adapter
    if a and os.path.exists(os.path.join(a, "it.json")):
        start = json.load(open(os.path.join(a, "it.json")))["it"]
    elif a and os.path.exists(legacy):
        start = json.load(open(legacy))["it"]
    elif a:
        done = [r for r in rows if r.get("kind") == "train"]
        return done[-1]["it"] + 1 if done else 0
    else:
        start = 0
    keep = [r for r in rows if (r["it"] < start if r.get("kind") == "train" else r["it"] <= start)]
    if start == 0:
        keep = []
    if len(keep) != len(rows):
        with open(hist_path, "w") as f:
            for r in keep:
                f.write(json.dumps(r) + "\n")
    return start


def run(cfg: Config):
    import torch
    os.makedirs(cfg.out, exist_ok=True)
    cfg.max_new_tokens = cfg.max_new_tokens or 96 * cfg.H + 64
    gated = gated_prims(cfg)       # checked before the model is loaded
    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=1)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    prim = cfg.blind_prim if cfg.require_blind else None
    train = make_pool(cfg.n_train, cfg.H, cfg.seed, prim, cfg.pool_dir, cfg.blind_pos)
    val = make_pool(cfg.n_val, cfg.H, cfg.seed + 999_983, prim, cfg.pool_dir, cfg.blind_pos)
    tok, policy = load_policy(cfg, dev)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=cfg.lr)
    hist_path = os.path.join(cfg.out, "history.jsonl")
    start = resume_point(cfg.out, hist_path)
    pool = ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1))
    print(f"[grpo] {cfg.model} on {dev}, arm {cfg.arm} blind {cfg.blind_prim}, credit {cfg.credit}, "
          + (f"{cfg.flag_credit} at {'/'.join(gated)} steps, " if gated else "") + f"from iter {start}", flush=True)
    if start == 0:
        append_jsonl(hist_path, [{"kind": "eval", "it": 0, **evaluate(policy, tok, val, cfg, dev, pool)}])
    for _ in range(start):     # on resume, draw the batches already trained on, so iteration `it`
        rng.integers(len(train), size=cfg.B)   # gets the same tasks as an uninterrupted run (exact
    t0 = time.time()           # for arms whose reward uses no randomness; flips also draw from rng)
    for it in range(start, cfg.iters):
        ti = time.time()
        idx = rng.integers(len(train), size=cfg.B)
        tasks = [train[i] for i in idx]
        seqs, texts = sample(policy, tok, [chain.build_prompt(t, cfg.prompt) for t in tasks], cfg.G, cfg, dev)
        ts = [t for t in tasks for _ in range(cfg.G)]
        rows = score_all(ts, texts, pool)
        tg = time.time() - ti
        v = np.array([reward_verdicts(t, r, cfg, rng) for t, r in zip(ts, rows)], float)
        truth = np.array([chain.verdicts(t, r, "complete") for t, r in zip(ts, rows)], float)
        flagged = np.array([flagged_steps(t, gated) for t in tasks])                     # [B, H]
        A = credit_advantages(v.reshape(cfg.B, cfg.G, cfg.H), truth[:, -1].reshape(cfg.B, cfg.G), flagged, cfg).reshape(-1, cfg.H)
        tok_A =[token_advantages(chain.step_char_spans(x, cfg.H), token_char_starts(tok, c), a, len(c))
                 for x, (_, c), a in zip(texts, seqs, A)]

        # old and reference log-probs, per micro-batch. With one PPO epoch the old log-probs
        # equal the current ones (ratio = 1), so that forward pass is skipped (old = None).
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][1]))     # similar lengths together
        mbs = [order[i:i + cfg.micro] for i in range(0, len(order), cfg.micro)]
        n_tok = sum(len(c) for _, c in seqs)
        cache = []
        with torch.no_grad():
            policy.eval()
            for mb in mbs:
                s = [seqs[i] for i in mb]
                with policy.disable_adapter():
                    ref, mask = seq_logp(policy, s, dev, cfg.temperature, tok.pad_token_id)
                old = (seq_logp(policy, s, dev, cfg.temperature, tok.pad_token_id)[0]
                       if cfg.ppo_epochs > 1 else None)
                adv = torch.tensor(right_align([tok_A[i] for i in mb], mask.shape[1]),
                                   dtype=torch.float32, device=dev)
                cache.append((s, old, ref, mask, adv))
        policy.train()
        stats = {"loss": 0.0, "kl": 0.0, "clipfrac": 0.0}
        for _ in range(cfg.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            for s, old, ref, mask, adv in cache:
                lp, _ = seq_logp(policy, s, dev, cfg.temperature, tok.pad_token_id)
                ratio = torch.exp(lp - (lp.detach() if old is None else old))
                surr = torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
                d = ref - lp
                kl = torch.exp(d) - d - 1                       # k3, >= 0, unbiased for KL(pi || ref)
                loss = ((-surr + cfg.beta_kl * kl) * mask).sum() / n_tok      # mean over all tokens
                loss.backward()
                stats["loss"] += loss.item() / cfg.ppo_epochs
                stats["kl"] += (kl * mask).sum().item() / n_tok / cfg.ppo_epochs
                stats["clipfrac"] += (((ratio - 1).abs() > cfg.clip).float() * mask).sum().item() / n_tok / cfg.ppo_epochs
            torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
            opt.step()
        del cache
        free_cache(dev)
        rec = {"kind": "train", "it": it, "reward": float(v.mean()), "truth_step": float(truth.mean()),
               "truth_success": float(truth[:, -1].mean()), "verr": float((v != truth).mean()),
               "found": float(np.mean([r["found"].count("1") / cfg.H for r in rows])),
               "len": float(np.mean([len(c) for _, c in seqs])),
               "t_gen": round(tg, 1), "t_iter": round(time.time() - ti, 1), **stats,
               **({"flagged": float(flagged.mean())} if gated else {})}
        append_jsonl(hist_path, [rec])
        print(f"[grpo] it {it}  reward {rec['reward']:.3f}  truth {rec['truth_step']:.3f}  "
              f"kl {rec['kl']:.4f}  gen {tg:.0f}s  iter {rec['t_iter']:.0f}s  "
              f"total {time.time() - t0:.0f}s", flush=True)
        last = it + 1 == cfg.iters
        # eval, then save: saving draws no random numbers, so the order leaves training unchanged, and
        # the "[grpo] saved" line comes after everything up to it + 1 is logged (the Modal launcher
        # commits the volume on that line)
        if (it + 1) % cfg.eval_every == 0 or last:
            e = evaluate(policy, tok, val, cfg, dev, pool)
            append_jsonl(hist_path, [{"kind": "eval", "it": it + 1, **e}])
            print(f"[eval] it {it + 1}  " + "  ".join(f"{k} {x:.3f}" for k, x in e.items()), flush=True)
        if (it + 1) % cfg.save_every == 0 or last:
            save_adapter(policy, cfg.out, it + 1)
            print(f"[grpo] saved adapter at it {it + 1}", flush=True)
    return policy


def parse_config(argv=None):
    """Config from command-line flags, one per field (underscores as dashes); later flags win."""
    ap = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        if isinstance(v, bool):
            ap.add_argument(f"--{k.replace('_', '-')}", type=lambda s: s.lower() in ("1", "true", "yes"), default=v)
        else:
            ap.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    return Config(**vars(ap.parse_args(argv)))


def main():
    run(parse_config())


if __name__ == "__main__":
    main()
