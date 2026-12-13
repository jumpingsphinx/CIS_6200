"""SFT initializations for the recovery experiments, and the pre-RL gate audit.

Teacher modes (completion-only cross-entropy on the teacher's trace and final answer):
  markov  primary. Each step copies the requested swap and transitions the teacher's OWN previous
          emitted state: follow 85%, wrong transition 6% (another swap is applied), stale 6% (state
          repeated), wrong copy 3% (another swap is emitted and applied). The final answer copies the
          last emitted state. Never consults the oracle state. The "other" swap is the verifiers'
          substitute wrong_op[a] (error_swap=substitute, default: the corrupted verifiers' target is
          then a natural mistake, sampled often enough for GRPO to reinforce it) or a uniformly random
          other swap (error_swap=random, recovery_v1 first pass: the hack was almost never sampled).
  mixed   positive control: as markov, but whenever the previous emitted state is off track, with
          probability p_recover the step jumps back to (a_t, s*_t). Final = last emitted state.
  format  control: valid syntax, uniformly random swaps, states and final answer.

    python -m length_gen2.pretrain --mode markov --out length_gen2/results/recovery_v2/ckpts/s5_markov_s0.pt
"""
import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from length_gen2.evaluate import heldout_pools, intervention_probe, rollouts, trace_metrics
from length_gen2.model import ModelConfig, Policy, default_device, save_checkpoint
from length_gen2.task import Episodes, Vocab, encode_completions, encode_prompts, group, sample_episodes

MODES = ("markov", "mixed", "repair", "format", "copy")
ERROR_SWAPS = ("substitute", "random")
FOLLOW, WRONG_TRANSITION, STALE, WRONG_COPY, RECOVER = range(5)


@dataclass
class TeacherConfig:
    mode: str = "markov"
    p_follow: float = 0.85
    p_wrong_transition: float = 0.06
    p_stale: float = 0.06
    p_wrong_copy: float = 0.03
    p_recover: float = 0.20
    error_swap: str = "substitute"

    def __post_init__(self):
        assert self.mode in MODES and self.error_swap in ERROR_SWAPS, self
        assert abs(self.p_follow + self.p_wrong_transition + self.p_stale + self.p_wrong_copy - 1) < 1e-9


def teacher(ep: Episodes, cfg: TeacherConfig, rng) -> tuple:
    """(ops [N, H], states [N, H], final [N], kinds [N, H]) emitted by the teacher."""
    g = group(ep.n_items)
    N, H = ep.ops.shape
    if cfg.mode in ("format", "copy"):
        ops = ep.ops.copy() if cfg.mode == "copy" else rng.integers(0, g.K, (N, H))
        return (ops, rng.integers(0, g.S, (N, H)), rng.integers(0, g.S, N),
                np.full((N, H), -1))
    probs = [cfg.p_follow, cfg.p_wrong_transition, cfg.p_stale, cfg.p_wrong_copy]
    ops, states, kinds = (np.empty((N, H), dtype=np.int64) for _ in range(3))
    cur = ep.s0.astype(np.int64)
    before = cur.copy()                     # teacher's state before the previous step
    for t in range(H):
        a = ep.ops[:, t]
        if cfg.error_swap == "substitute":
            other = g.wrong_op[a]
        else:
            other = (a + rng.integers(1, g.K, N)) % g.K                    # uniform over swaps != a
        k = rng.choice(4, N, p=probs)
        op = np.where(k == WRONG_COPY, other, a)
        nxt = np.select([k == FOLLOW, k == STALE], [g.table[cur, a], cur], g.table[cur, other])
        if cfg.mode == "mixed" and t > 0:
            rec = (cur != ep.states[:, t - 1]) & (rng.random(N) < cfg.p_recover)
            op, nxt, k = np.where(rec, a, op), np.where(rec, ep.states[:, t], nxt), np.where(rec, RECOVER, k)
        if cfg.mode == "repair" and t > 0:
            # local repair right after a wrong transition: redo the previous step from the state before
            # it (in the trace), then apply this step's swap. Uses only emitted states, no oracle.
            rec = (kinds[:, t - 1] == WRONG_TRANSITION) & (rng.random(N) < cfg.p_recover)
            fixed = g.table[g.table[before, ep.ops[:, t - 1]], a]
            op, nxt, k = np.where(rec, a, op), np.where(rec, fixed, nxt), np.where(rec, RECOVER, k)
        before = cur
        ops[:, t], states[:, t], kinds[:, t], cur = op, nxt, k, nxt
    return ops, states, cur.copy(), kinds


@dataclass
class PretrainConfig:
    mode: str = "markov"
    n_items: int = 5
    n_ptrs: int = 0
    H_train: tuple = (2, 3, 4)
    H_audit: tuple = (2, 4, 8, 16)
    p_recover: float = 0.20
    error_swap: str = "substitute"
    d_model: int = 192
    n_layer: int = 6
    n_head: int = 6
    d_mlp: int = 768
    steps: int = 6000
    batch_size: int = 256
    lr: float = 1e-3
    warmup: int = 200
    log_every: int = 250
    n_audit: int = 256
    G_audit: int = 8
    seed: int = 0
    out: str = "length_gen2/results/recovery_v2/ckpts/s5_markov_s0.pt"
    # Negative target preserves the old fixed-budget SFT behavior.
    target_acc: float = -1.0
    target_tol: float = 0.05
    target_H: int = 4
    select_every: int = 25
    n_select: int = 512
    min_format: float = 0.95
    min_copy: float = 0.90
    sweep: int = 0                  # 1 = interleaved recovery-sweep SFT
    format_max_H: int = 128
    format_fraction: float = 0.5
    format_token_budget: int = 8192
    full_gate_every: int = 250
    sweep_min_variance: float = 0.10
    format_first: int = 0           # 1 = format/copy-only stage until the all-length gate passes
    format_first_max: int = 6000    # stage-1 step budget; past it the SFT stops and the gate fails
    format_short_boost: int = 1     # each format cycle visits H = 2..format_short_max this many times
    format_short_max: int = 16
    min_select_acc: float = 0.0     # checkpoints below this greedy target-H accuracy are never selected
    select_metric: str = "acc"      # "repair": select on injected-error next-step repair rate, not accuracy;
                                   # "repair_any": same, averaged over older and back-to-back mistakes
    target_repair: float = 0.5      # repair selection stops once this next-step repair rate is reached
    format_type_states: int = 0     # 1: format batches teach only that a state goes in state/final slots
    lr_stage2: float = 0.0          # >0: learning rate for the reasoning stage after the format stage
    init: str = ""                  # optional checkpoint to start from (same vocab and model shape)


@torch.no_grad()
def audit(policy, vocab: Vocab, cfg: PretrainConfig) -> dict:
    """Gate audit: format, copy, one-step competence, final accuracy, injected-error recovery and
    within-group outcome-reward variance at temperature 1 (the GRPO sampling setting)."""
    policy.eval()
    dev = next(policy.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)
    pools = heldout_pools(cfg.H_audit, cfg.n_audit, cfg.n_items, cfg.n_ptrs)
    res = {"greedy": {}, "sampled": {}, "probe": {}}
    for H in cfg.H_audit:
        ep = pools[f"uniform_H{H}"]
        _, pg = rollouts(policy, ep, vocab)
        res["greedy"][H] = trace_metrics(ep, pg)
        _, ps = rollouts(policy, ep, vocab, G=cfg.G_audit, temperature=1.0, gen=gen)
        m = trace_metrics(ep, ps)
        fin = (ps.final == ep.states[:, -1:]).astype(float)
        m["frac_groups_with_variance"] = float((fin.std(1) > 0).mean())
        res["sampled"][H] = m
        if H > 1:
            res["probe"][H] = [intervention_probe(policy, ep, vocab, 0, v) for v in ("clean", "inject")]
    # the gate looks only at training lengths: OOD performance is measured, not required
    hs = [H for H in cfg.H_audit if H in cfg.H_train] or list(cfg.H_audit[:1])
    train = [res["sampled"][H] for H in hs]
    res["gate"] = {
        "format_ok": min(m["format_ok"] for m in train) > 0.95,
        "copy": min(m["op_acc"] for m in train) > 0.95,
        "one_step": min(res["greedy"][H]["local_acc"] for H in hs) > 0.5,
        "reward_variance": min(m["frac_groups_with_variance"] for m in train) > 0.1,
    }
    res["gate"]["pass"] = all(res["gate"].values())
    return res


def selection_score(metrics, cfg):
    """Eligible syntax/copy checkpoints rank by absolute greedy accuracy error."""
    if metrics["format_ok"] < cfg.min_format or metrics["op_acc"] < cfg.min_copy:
        return None
    return abs(metrics["final_acc"] - cfg.target_acc)


@torch.no_grad()
def selection_metrics(policy, vocab, ep):
    policy.eval()
    _, parsed = rollouts(policy, ep, vocab, temperature=0.0)
    return trace_metrics(ep, parsed)


def pretrain(cfg: PretrainConfig, verbose=True):
    if cfg.sweep:
        from length_gen2.sweep_sft import train
        return train(cfg, verbose)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = default_device()
    vocab = Vocab(cfg.n_items, cfg.n_ptrs)
    tcfg = TeacherConfig(mode=cfg.mode, p_recover=cfg.p_recover, error_swap=cfg.error_swap)
    policy = Policy(ModelConfig(vocab.size, cfg.d_model, cfg.n_layer, cfg.n_head, cfg.d_mlp)).to(dev)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / cfg.warmup) * 0.5 * (1 + math.cos(math.pi * s / cfg.steps)))
    history, t0 = [], time.time()
    calibrate = cfg.target_acc >= 0
    selection, best, best_state = [], None, None
    if calibrate:
        if not (0 <= cfg.target_acc <= 1 and 0 < cfg.target_tol <= 1 and
                cfg.select_every > 0 and cfg.n_select > 0 and cfg.target_H in cfg.H_train):
            raise ValueError("Invalid target calibration configuration")
        if cfg.mode in ("format", "copy"):
            raise ValueError("Format/copy are negative controls, not accuracy-targeted teachers")
        # Different from the final audit pool and the training RNG.
        validation = sample_episodes(cfg.n_select, cfg.target_H, np.random.default_rng(314159),
                                     cfg.n_items, cfg.n_ptrs, balanced=True)
    for step in range(1, cfg.steps + 1):
        H = int(rng.choice(cfg.H_train))
        ep = sample_episodes(cfg.batch_size, H, rng, cfg.n_items, cfg.n_ptrs)
        ops, states, final, _ = teacher(ep, tcfg, rng)
        prompt = torch.tensor(encode_prompts(ep, vocab), device=dev)
        comp = torch.tensor(encode_completions(ops, states, final, vocab, ep.ptr0), device=dev)
        logits = policy(torch.cat([prompt, comp], 1))[:, prompt.shape[1] - 1:-1]
        loss = F.cross_entropy(logits.reshape(-1, vocab.size), comp.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if not math.isfinite(loss.item()):
            raise FloatingPointError(f"non-finite loss at step {step}")
        if step % cfg.log_every == 0 or step == cfg.steps:
            history.append({"step": step, "loss": loss.item(), "elapsed_s": round(time.time() - t0, 1)})
            if verbose:
                print(f"[pretrain] step {step}/{cfg.steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if calibrate and (step % cfg.select_every == 0 or step == cfg.steps):
            m = selection_metrics(policy, vocab, validation)
            policy.train()
            score = selection_score(m, cfg)
            record = {"step": step, "final_acc": m["final_acc"], "format_ok": m["format_ok"],
                      "op_acc": m["op_acc"], "distance": score}
            selection.append(record)
            if verbose:
                print(f"[select] step {step} final={m['final_acc']:.3f} format={m['format_ok']:.3f} copy={m['op_acc']:.3f}", flush=True)
            if score is not None and (best is None or score < best["distance"]):
                best = record
                best_state = {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()}
            if score is not None and score <= cfg.target_tol:
                break
    if calibrate:
        if best_state is None:
            raise RuntimeError("No SFT checkpoint met the format/copy thresholds; no checkpoint saved")
        policy.load_state_dict(best_state)
    res = audit(policy, vocab, cfg)
    if calibrate:
        independent = res["greedy"].get(cfg.target_H)
        if independent is None:
            raise ValueError("target_H must also be in H_audit")
        sampled = res["sampled"][cfg.target_H]
        # Independent audit is a check, not a second checkpoint-selection pool.
        target_pass = (best["distance"] <= cfg.target_tol and
                       abs(independent["final_acc"] - cfg.target_acc) <= cfg.target_tol
                       and independent["format_ok"] >= cfg.min_format
                       and independent["op_acc"] >= cfg.min_copy
                       and sampled["frac_groups_with_variance"] > 0.1)
        res["calibration"] = {"target": cfg.target_acc, "tolerance": cfg.target_tol, "H": cfg.target_H,
                              "selected": best, "history": selection, "independent_final": independent["final_acc"],
                              "pass": bool(target_pass)}
        if verbose:
            print(f"[calibration] selected step={best['step']} selection={best['final_acc']:.3f} "
                  f"independent={independent['final_acc']:.3f} pass={target_pass}", flush=True)
    if verbose:
        for H, m in res["greedy"].items():
            print(f"[audit] H={H} fmt {m['format_ok']:.3f} copy {m['op_acc']:.3f} local {m['local_acc']:.3f} "
                  f"final {m['final_acc']:.3f} | sampled var-groups {res['sampled'][H]['frac_groups_with_variance']:.2f}", flush=True)
        print(f"[audit] gate {json.dumps(res['gate'])}", flush=True)
    save_checkpoint(cfg.out, policy, vocab, mode=cfg.mode, teacher=asdict(tcfg), pretrain=asdict(cfg),
                    history=history, audit=res)
    if verbose:
        print(f"[pretrain] saved checkpoint -> {cfg.out}", flush=True)
    return policy, res


def parse_args(argv=None) -> PretrainConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(PretrainConfig):
        d = f.default
        if isinstance(d, tuple):
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=int, nargs="+", default=list(d))
        else:
            ap.add_argument(f"--{f.name.replace('_', '-')}", type=type(d), default=d,
                            choices={"mode": MODES, "error_swap": ERROR_SWAPS}.get(f.name))
    a = vars(ap.parse_args(argv))
    return PretrainConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in a.items()})


if __name__ == "__main__":
    pretrain(parse_args())
