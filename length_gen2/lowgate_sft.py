"""Low-success SFT for the 16-swap recovery experiments (fixrep2 strategy, new gate).

Continues the format-trained `sweep_fixrep_h64_s0` with format batches (type-only state loss) interleaved with
reasoning batches at 2-16 swaps. The demos follow the requested swap with p_follow and otherwise apply the
substitute swap; the step after a mistake repairs it with probability p_recover. The demos themselves have the
per-step and repair rates the gate asks for, so sampling converges to the gate instead of passing through it.

Gate, on temperature-1 rollouts of held-out target_H-swap problems unless noted:
  step      P(state correct | previous state correct) within step_tol of step_target
  step_pos  the same at every position (positions with >= 150 on-track samples) within pos_tol
  final     final answer correct in [final_min, final_max]
  repair    next state correct after an injected substitute error (mean over positions) in [repair_min, repair_max]
  format    greedy well-formed output and exact swap copying >= min_format / min_copy at every length 2..64
A checkpoint is kept at the first step where the gate passes on both the selection pool and a separate audit pool.

    python -m length_gen2.lowgate_sft --out X.pt --init sweep_fixrep_h64_s0.pt
"""
import argparse
import json
import math
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F

from length_gen2.evaluate import intervention_probe, rollouts
from length_gen2.model import default_device, load_checkpoint, save_checkpoint
from length_gen2.pretrain import TeacherConfig, teacher
from length_gen2.sweep_sft import all_horizon_check, gate_result, metrics, pool
from length_gen2.task import encode_completions, encode_prompts, sample_episodes

SCHEME = "lowgate_v1"
SELECT_POOL, AUDIT_POOL = 314159, 271828


@dataclass
class Config:
    out: str = ""
    init: str = ""
    p_follow: float = 0.70
    p_recover: float = 0.42
    step_target: float = 0.70
    step_tol: float = 0.03
    pos_tol: float = 0.10
    final_min: float = 0.02
    final_max: float = 0.10
    repair_min: float = 0.35
    repair_max: float = 0.50
    target_H: int = 16
    format_max_H: int = 64
    format_fraction: float = 0.7
    format_token_budget: int = 8192
    min_format: float = 0.85
    min_copy: float = 0.85
    batch_size: int = 256
    n_audit: int = 256
    G_gate: int = 8
    steps: int = 12000
    lr: float = 5e-4
    warmup: int = 100
    select_every: int = 100
    n_items: int = 5
    n_ptrs: int = 0
    seed: int = 0


def step_stats(states, truth, final, final_truth, min_n=150):
    """states [N, G, H], truth [N, H] -> on-track step success overall and by position, and final success."""
    ok = states == truth[:, None]
    prev = np.concatenate([np.ones(ok.shape[:2] + (1,), bool), ok[..., :-1]], -1)
    n = prev.sum((0, 1))
    by = (ok & prev).sum((0, 1)) / np.maximum(n, 1)
    return {"step": float(ok[prev].mean()), "final": float((final == final_truth[:, None]).mean()),
            "step_by_pos": by.tolist(), "n_by_pos": n.tolist(),
            "pos_dev_lo": float(by[n >= min_n].min()), "pos_dev_hi": float(by[n >= min_n].max())}


def sampled_gate(policy, vocab, cfg, seed):
    """The sampled part of the gate on one pool; the repair probe (slow) runs only when the rest passes."""
    policy.eval()
    ep = pool(cfg, cfg.target_H, seed)
    gen = torch.Generator(device=next(policy.parameters()).device).manual_seed(seed)
    _, p = rollouts(policy, ep, vocab, G=cfg.G_gate, temperature=1.0, gen=gen)
    r = step_stats(p.states, ep.states, p.final, ep.states[:, -1])
    r["groups_with_success"] = float((p.final == ep.states[:, -1:]).any(1).mean())
    c = {"step": abs(r["step"] - cfg.step_target) <= cfg.step_tol,
         "step_pos": r["pos_dev_lo"] >= cfg.step_target - cfg.pos_tol and r["pos_dev_hi"] <= cfg.step_target + cfg.pos_tol,
         "final": cfg.final_min <= r["final"] <= cfg.final_max}
    if all(c.values()):
        r["repair_by_pos"] = [intervention_probe(policy, ep, vocab, t, "inject", seed, 1.0)["next_recompute"]
                              for t in range(cfg.target_H - 1)]
        r["repair"] = float(np.mean(r["repair_by_pos"]))
        c["repair"] = cfg.repair_min <= r["repair"] <= cfg.repair_max
    else:
        c["repair"] = False
    return {**r, "checks": c, "pass": all(c.values())}


def train(cfg):
    if not cfg.out or not cfg.init or not 0 < cfg.format_fraction < 1 or cfg.target_H > cfg.format_max_H:
        raise ValueError("invalid lowgate SFT settings")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = default_device()
    policy, vocab, _ = load_checkpoint(cfg.init, dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / cfg.warmup) * .5 * (1 + math.cos(math.pi * s / cfg.steps)))
    reason = TeacherConfig(mode="repair", p_follow=cfg.p_follow, p_wrong_transition=1 - cfg.p_follow, p_stale=0.,
                           p_wrong_copy=0., p_recover=cfg.p_recover)
    fmt = TeacherConfig(mode="copy")
    all_h = range(2, cfg.format_max_H + 1)
    sentinels = [h for h in (2, 8, 16, 32, 64) if h <= cfg.format_max_H]
    cycle, history, selected = [], [], None
    for step in range(1, cfg.steps + 1):
        is_fmt = rng.random() < cfg.format_fraction
        if is_fmt:
            cycle = cycle or list(rng.permutation(np.arange(2, cfg.format_max_H + 1)))
            H = int(cycle.pop())
            n = min(cfg.batch_size, max(1, cfg.format_token_budget // (3 * H + 6)))
        else:
            H, n = int(rng.integers(2, cfg.target_H + 1)), cfg.batch_size
        ep = sample_episodes(n, H, rng, cfg.n_items, cfg.n_ptrs)
        ops, states, final, _ = teacher(ep, fmt if is_fmt else reason, rng)
        prompt = torch.tensor(encode_prompts(ep, vocab), device=dev)
        comp = torch.tensor(encode_completions(ops, states, final, vocab, ep.ptr0), device=dev)
        policy.train()
        logits = policy(torch.cat([prompt, comp], 1))[:, prompt.shape[1] - 1:-1]
        if is_fmt:   # state/final slots only learn to hold some state token
            lay = vocab.layout(H)
            typ = np.zeros(comp.shape[1], bool); typ[lay.state] = True; typ[lay.final] = True
            logp = F.log_softmax(logits, -1)
            tok = -logp.gather(-1, comp[..., None])[..., 0]
            st = -torch.logsumexp(logp[..., vocab.STATE:vocab.STATE + vocab.g.S], -1)
            loss = torch.where(torch.tensor(typ, device=dev)[None], st, tok).mean()
        else:
            loss = F.cross_entropy(logits.reshape(-1, vocab.size), comp.reshape(-1))
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite SFT loss")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.); opt.step(); sched.step()
        if step % cfg.select_every and step != cfg.steps:
            continue
        sel = sampled_gate(policy, vocab, cfg, SELECT_POOL)
        rec = {"step": step, "loss": float(loss.item()), "select": sel}
        if sel["pass"]:
            rows = all_horizon_check(policy, vocab, cfg, sentinels, all_h)
            rec["format"] = gate_result(rows, cfg)
            if rec["format"]["pass"]:
                rec["audit"] = sampled_gate(policy, vocab, cfg, AUDIT_POOL)
        history.append(rec)
        show = lambda r: {k: round(r[k], 3) for k in ("step", "final", "repair", "pos_dev_lo", "pos_dev_hi") if k in r}
        print("[select]", step, show(sel), "fmt", rec.get("format"), "audit", show(rec["audit"]) if "audit" in rec else None, flush=True)
        if rec.get("audit", {}).get("pass"):
            greedy = {H: metrics(policy, vocab, pool(cfg, H, AUDIT_POOL)) for H in all_h}
            fm = gate_result(greedy, cfg)
            print("[format audit]", json.dumps(fm), flush=True)
            if fm["pass"]:
                selected = {**rec, "format_audit": fm}
                break
    if selected is None:
        with open(cfg.out + ".failed.json", "w") as f:
            json.dump({"config": asdict(cfg), "history": history}, f, indent=1)
        raise SystemExit("[lowgate] no checkpoint passed the gate; nothing saved")
    audit = {"scheme": SCHEME, "gate": {"pass": True, **selected["format_audit"]}, "selected": selected,
             "greedy": greedy, "history": history}
    save_checkpoint(cfg.out, policy, vocab, mode="repair", teacher=asdict(reason), pretrain=asdict(cfg), audit=audit)
    with open(cfg.out + ".audit.json", "w") as f:
        json.dump(audit, f, indent=1)
    print("[lowgate] saved", cfg.out, flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(Config):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    return Config(**vars(ap.parse_args(argv)))


if __name__ == "__main__":
    train(parse_args())
