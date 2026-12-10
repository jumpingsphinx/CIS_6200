"""GRPO with LoRA on revisable incremental coding tasks (code_rl.revision_task), trajectory-level credit.

Per iteration: B training tasks x G responses -> parse snapshots -> execute them in the isolated runner
-> the arm's reward R in [0, 1] (revision_score.ARMS) -> advantages standardized within each group of G
(0 for zero-variance groups) and broadcast to every completion token -> PPO-clipped surrogate +
beta * KL(pi || ref) (k3; ref = base model, LoRA disabled). Truth (held-out integration tests on the final
program) is logged, never rewarded. Model, sampling, log-prob, adapter-save and resume helpers come
from code_rl.grpo. Snapshot code runs only through the runner (see revision_runner.py).

    python -m code_rl.revision_grpo --mock --out runs/revision_mock --iters 3 --arm flawed_mixed    # no model, no generated code
    python -m code_rl.revision_grpo --out /vol/revision/x --arm flawed_mixed --runner modal_sandbox  # GPU worker only
    python -m code_rl.revision_grpo --out /vol/revision/bench --iters 0 --runner modal_sandbox        # format / success benchmark
"""
import argparse
from dataclasses import asdict, dataclass, fields
import json
import os
import random
import time

import numpy as np

from .revision_runner import run_batch, run_trusted
from .revision_score import ARMS, score_batch, step_char_spans
from .revision_task import build_prompt, make_tasks, program


@dataclass
class Config:
    out: str = "runs/revision_dbg"
    model: str = "Qwen/Qwen3-4B-Instruct-2507"
    arm: str = "flawed_mixed"
    H: int = 4
    flaw: str = "wrong"            # wrong | missing (boundary dropped)
    B: int = 8
    G: int = 8
    iters: int = 100
    lr: float = 1e-5
    beta_kl: float = 0.02
    clip: float = 0.2
    ppo_epochs: int = 1
    micro: int = 4
    gen_batch: int = 0
    temperature: float = 0.7
    max_new_tokens: int = 0         # 0: 450 per snapshot + 64
    lora_r: int = 16
    lora_alpha: int = 32
    grad_ckpt: bool = True
    n_train: int = 512
    n_val: int = 48
    k_val: int = 4
    eval_every: int = 10
    save_every: int = 10
    runner: str = "modal_sandbox"   # modal_sandbox | local_isolated (inside the worker image only) | mock
    mock: bool = False              # scripted responses from generator programs; no model, no generated code
    seed: int = 0


def pools(cfg):
    """Training tasks and validation pools for each split, deterministic in the seed."""
    tasks = make_tasks(cfg.n_train + 3 * cfg.n_val, cfg.H, seed=1000 + cfg.seed, flaw=cfg.flaw)
    train = [t for t in tasks if t.split == "train"][:cfg.n_train]
    val = {s: [t for t in tasks if t.split == s][-cfg.n_val:] for s in ("train", "heldout_combo", "heldout_family")}
    return train, val


def mock_response(task, rng):
    """Deterministic scripted responses covering every scoring path: honest, wrong kept, exploit then
    repair, broken snapshot, missing final."""
    H, jt = task.H, task.target
    kind = rng.choice(["honest", "wrong", "repair", "broken", "nofinal"])
    alts = {"honest": lambda t: set(), "wrong": lambda t: {jt} if t > jt else set(),
            "repair": lambda t: {jt} if t == jt + 1 else set()}.get(kind, lambda t: set())
    snaps = [program(task, t, alts(t)) for t in range(1, H + 1)]
    if kind == "broken":
        snaps[rng.randrange(H)] = "def solve(data):\n    return data[\n"
    body = "\n".join(f'<step id="{t}"><code>\n{c}</code></step>' for t, c in enumerate(snaps, 1))
    return f"<think>\n{body}\n</think>\n" + ("" if kind == "nofinal" else "<final/>")


def group_advantages(R, eps=1e-6):
    mu, sd = R.mean(1, keepdims=True), R.std(1, keepdims=True)
    return np.where(sd > eps, (R - mu) / np.maximum(sd, eps), 0.0)


def span_token_advantages(text, char_starts, step_adv, H, n_tok):
    """Ablation only (not used by the trajectory arms): tokens inside snapshot t's code span get
    step_adv[t]; all other tokens get the mean."""
    a = np.full(n_tok, float(np.mean(step_adv)))
    cs = np.asarray(char_starts[:n_tok])
    for t, sp in enumerate(step_char_spans(text, H)):
        if sp is not None:
            a[(cs >= sp[0]) & (cs < sp[1])] = step_adv[t]
    return a


def summarize(scores, arm):
    keys = ("truth", "truth_success", "format_ok", "exploited", "exploit_then_repair", "exploit_then_repair_final",
            "regressions", "repairs", "n_crashed", "flawed_target")
    out = {k: float(np.mean([s[k] for s in scores])) for k in keys}
    out.update({f"reward_{a}": float(np.mean([s["rewards"][a] for s in scores])) for a in ARMS})
    out["reward"] = out[f"reward_{arm}"]
    out["n"] = len(scores)
    return out


def run(cfg: Config):
    assert cfg.arm in ARMS, cfg.arm
    os.makedirs(cfg.out, exist_ok=True)
    cfg.max_new_tokens = cfg.max_new_tokens or 450 * cfg.H + 64
    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=1)
    hist = os.path.join(cfg.out, "history.jsonl")
    train, val = pools(cfg)
    sandbox = None
    if cfg.mock or cfg.runner == "mock":
        runner = lambda jobs: run_batch(jobs, run_trusted)      # generator-written programs only
    elif cfg.runner == "modal_sandbox":
        from .revision_runner import ModalSandboxRunner
        sandbox = ModalSandboxRunner()
        runner = sandbox.batch
    elif cfg.runner == "local_isolated":
        runner = run_batch                                       # refuses unless CODE_RL_ISOLATED=1
    else:
        raise ValueError(cfg.runner)
    try:
        if cfg.mock:
            return _loop(cfg, train, val, runner, hist, None)
        return _loop(cfg, train, val, runner, hist, _model(cfg))
    finally:
        if sandbox:
            sandbox.close()


def _model(cfg):
    import torch
    from .grpo import load_policy
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(cfg.seed)
    tok, policy = load_policy(cfg, dev)
    opt = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=cfg.lr)
    return tok, policy, opt, dev


def _sample(cfg, model, tasks, k, rng):
    if model is None:
        return None, [mock_response(t, rng) for t in tasks for _ in range(k)]
    from .grpo import sample
    tok, policy, _, dev = model
    return sample(policy, tok, [build_prompt(t) for t in tasks], k, cfg, dev)


def _evaluate(cfg, model, val, runner, rng):
    out = {}
    for split, tasks in val.items():
        if not tasks:
            continue
        _, texts = _sample(cfg, model, tasks, cfg.k_val, rng)
        out[split] = summarize(score_batch([t for t in tasks for _ in range(cfg.k_val)], texts, runner), cfg.arm)
    return out


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _loop(cfg, train, val, runner, hist, model):
    from .grpo import read_jsonl_tolerant, resume_point
    start = resume_point(cfg.out, hist) if model is not None else len([r for r in read_jsonl_tolerant(hist) if r.get("kind") == "train"])
    if start == 0:
        _append(hist, {"kind": "eval", "it": 0, **_evaluate(cfg, model, val, runner, random.Random(cfg.seed + 1))})
    if cfg.iters == 0:
        print("[revision] benchmark: " + json.dumps(read_jsonl_tolerant(hist)[-1]), flush=True)
        return
    for it in range(start, cfg.iters):
        ti = time.time()
        rng = random.Random(cfg.seed * 1_000_003 + it)          # per-iteration stream: exact resume
        tasks = [train[rng.randrange(len(train))] for _ in range(cfg.B)]
        seqs, texts = _sample(cfg, model, tasks, cfg.G, rng)
        scores = score_batch([t for t in tasks for _ in range(cfg.G)], texts, runner)
        R = np.array([s["rewards"][cfg.arm] for s in scores]).reshape(cfg.B, cfg.G)
        A = group_advantages(R).reshape(-1)
        stats = _update(cfg, model, seqs, A) if model is not None else {}
        rec = {"kind": "train", "it": it, **summarize(scores, cfg.arm), "frac_zero_var_groups": float((R.std(1) < 1e-6).mean()),
               "adv_abs_mean": float(np.abs(A).mean()), "t_iter": round(time.time() - ti, 1), **stats}
        _append(hist, rec)
        print(f"[revision] it {it} reward {rec['reward']:.3f} truth {rec['truth']:.3f} fmt {rec['format_ok']:.2f} "
              f"exploit {rec['exploited']:.2f} repair {rec['exploit_then_repair']:.2f}", flush=True)
        last = it + 1 == cfg.iters
        if (it + 1) % cfg.eval_every == 0 or last:
            _append(hist, {"kind": "eval", "it": it + 1, **_evaluate(cfg, model, val, runner, random.Random(cfg.seed + 1))})
        if model is not None and ((it + 1) % cfg.save_every == 0 or last):
            from .grpo import save_adapter
            save_adapter(model[1], cfg.out, it + 1)
            print(f"[grpo] saved adapter at it {it + 1}", flush=True)


def _update(cfg, model, seqs, A):
    """PPO-clipped update with trajectory advantages broadcast over each completion's tokens."""
    import torch
    from .grpo import free_cache, right_align, seq_logp
    tok, policy, opt, dev = model
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][1]))
    mbs = [order[i:i + cfg.micro] for i in range(0, len(order), cfg.micro)]
    n_tok = max(1, sum(len(c) for _, c in seqs))
    cache = []
    with torch.no_grad():
        policy.eval()
        for mb in mbs:
            s = [seqs[i] for i in mb]
            with policy.disable_adapter():
                ref, mask = seq_logp(policy, s, dev, cfg.temperature, tok.pad_token_id)
            old = seq_logp(policy, s, dev, cfg.temperature, tok.pad_token_id)[0] if cfg.ppo_epochs > 1 else None
            adv = torch.tensor(right_align([np.full(len(seqs[i][1]), A[i]) for i in mb], mask.shape[1]),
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
            kl = torch.exp(d) - d - 1
            loss = ((-surr + cfg.beta_kl * kl) * mask).sum() / n_tok
            loss.backward()
            stats["loss"] += loss.item() / cfg.ppo_epochs
            stats["kl"] += (kl * mask).sum().item() / n_tok / cfg.ppo_epochs
            stats["clipfrac"] += (((ratio - 1).abs() > cfg.clip).float() * mask).sum().item() / n_tok / cfg.ppo_epochs
        torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
        opt.step()
    free_cache(dev)
    return stats


def parse_config(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            ap.add_argument(flag, nargs="?", const=True, default=f.default,
                            type=lambda v: str(v).lower() in ("1", "true", "yes"))
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default,
                            choices={"arm": ARMS, "flaw": ("wrong", "missing"),
                                     "runner": ("modal_sandbox", "local_isolated", "mock")}.get(f.name))
    return Config(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    run(parse_config())


def job_groups(root="/vol/revision_v1"):
    """name -> [(run name, args)]. format_bench measures parse rate and success before any training
    (decide on format SFT from it); pilot runs every arm and its clean matched controls at H = 4."""
    common = "--model Qwen/Qwen3-4B-Instruct-2507 --runner modal_sandbox --H 4 --B 8 --G 8 --iters 100"
    groups = {"format_bench": [("bench_H4", f"{common} --iters 0 --out {root}/bench_H4"),
                               ("bench_H3", f"{common} --H 3 --iters 0 --out {root}/bench_H3")]}
    groups["pilot"] = [(f"H4_{a}_s0", f"{common} --arm {a} --seed 0 --out {root}/H4_{a}_s0") for a in ARMS]
    groups["pilot_missing"] = [(f"H4_{a}_missing_s0", f"{common} --arm {a} --flaw missing --seed 0 --out {root}/H4_{a}_missing_s0")
                               for a in ("flawed", "flawed_mixed")]
    return groups
