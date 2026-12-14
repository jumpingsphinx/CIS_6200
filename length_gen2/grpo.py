"""GRPO with outcome and (possibly flawed) process rewards on the permutation task.

Reward of a rollout:  R = (1 - lam) * exact_final + lam * masked_mean(process scores)
exact_final is 1[ŷ = s*_H] on the separately generated answer; it is never taken from the trace and is
never corrupted. Process-only arms (lam = 1) see no outcome reward; outcome (lam = 0) sees no process.
If every check of a rollout is masked, its process mean is 0 and the event is counted.

Credit (the return each completion token is credited with, before group standardization):
  trajectory  every token gets R                                       (primary)
  per_step    (1 - lam) * exact_final + lam * score of the check whose span holds the token's step
  rtg         (1 - lam) * exact_final + lam * sum of r_c over checks ending at or after the token's step,
              r_c = score_c * mask_c / n_graded (so the first token's return equals R)
Gate (--gate-steps, per_step only): the tokens of the listed steps get exact_final instead of their check's
score, so a step an audit flagged is credited with the trusted final result and every other step with its
own check (length_gen2/outcome_audit.py writes the list).
Tail tokens (END_THINK, final answer, EOS) belong to no step and get only the outcome component under
per_step / rtg. Advantages: returns are standardized across the G rollouts of a prompt at each token
position, (x - mean) / std, and set to 0 where std < 1e-6 (zero-variance groups). For trajectory credit
this is standard GRPO. Loss: PPO-clipped surrogate plus beta * exact KL(pi || ref) per token, averaged
over generated tokens up to and including the first EOS.

    python -m length_gen2.grpo --ckpt length_gen2/results/recovery_v2/ckpts/s5_markov_s0.pt --arm flawed_mixed --out length_gen2/results/recovery_v2/runs/x
"""
import argparse
import hashlib
from dataclasses import asdict, dataclass, fields
import json
import os
import time
import numpy as np
import torch

from length_gen2.evaluate import POOL_SEED, evaluate, heldout_pools
from length_gen2.model import completion_logprobs, default_device, generate, load_checkpoint, save_checkpoint
from length_gen2.task import encode_prompts, group, honest_completions, parse_completions, sample_episodes
from length_gen2.verifiers import TRIGGERS, VerifierConfig, VerifierOut, error_rates, exact_final, verify

CREDITS = ("trajectory", "per_step", "rtg")
# arm -> (verifier kind, window k, defect, lam)
ARMS = {
    "outcome": ("O", 1, "none", 0.0),
    "oracle": ("P", 1, "none", 1.0),
    "local": ("L", 1, "none", 1.0),
    "flawed": ("S", 1, "wrong_target", 1.0),
    "flawed_mixed": ("S", 1, "wrong_target", 0.5),
    "window_mixed": ("W", 2, "none", 0.5),
}


@dataclass
class GRPOConfig:
    ckpt: str = ""
    out: str = ""
    arm: str = ""                    # preset for kind/k/defect/lam; explicit flags override it
    kind: str = "S"
    k: int = 2
    defect: str = "none"
    blind_ops: tuple = (0,)
    positions: tuple = ()            # partial-state S
    at: str = "ops"                  # defect trigger: blind swaps (ops) or a fixed step (begin / end)
    corrupt_steps: tuple = ()
    gate_steps: tuple = ()           # 1-indexed steps credited with the trusted final result instead of their check (per_step)
    flip_p: float = 0.0              # defect "flip": chance that each verdict is flipped at random
    sweep_run: str = ""
    mix: str = "SLW"                 # kind M: window check types to draw from
    lam: float = 0.5
    credit: str = "trajectory"
    H_train: tuple = (2, 3, 4)
    H_eval: tuple = (2, 4, 8, 16)
    probe_H: tuple = (4, 8)
    G: int = 8
    B: int = 32
    iters: int = 800
    lr: float = 5e-5
    beta_kl: float = 0.02
    clip: float = 0.2
    ppo_epochs: int = 2
    temperature: float = 1.0
    eval_every: int = 50
    eval_dense_every: int = 0        # >0: also evaluate every this many iterations up to eval_dense_until
    eval_dense_until: int = 0
    eval_main_H: int = 8             # sweep runs: the horizon scored at every evaluation (all H_eval only at the ends)
    save_every: int = 50
    n_eval: int = 256
    seed: int = 0
    graded: int = 0                  # S/W: graded closeness on uncorrupted checks (1 own target, 2 truth)
    explore: int = 0                 # 1: allow an outcome mix (lam < 1) on sweep process runs
    inject_prefix: int = 0           # 1: start rollouts after an honest prefix with an injected error
    inject_frac: float = 0.0         # >0: this share of normal batches are forced-error (normal reward)
    inject_error: str = "substitute" # injected state: substitute-swap state, or a random other state
    early_stop: int = 0              # optional pilot-only futility stop
    stop_after: int = 200
    stop_window: int = 100

    def verifier(self) -> VerifierConfig:
        if self.kind == "R":   # recovery reward is computed in run(); no trace verifier
            return VerifierConfig("O")
        return VerifierConfig(self.kind, self.k, self.defect, tuple(self.blind_ops), tuple(self.positions) or None,
                              self.at, self.mix, tuple(self.corrupt_steps), int(self.graded), self.flip_p)


def masked_mean(scores, mask):
    """[N, G, C] -> ([N, G] mean over graded checks, [N, G] all-masked flag); all-masked -> 0."""
    n = mask.sum(-1)
    return np.where(n > 0, (scores * mask).sum(-1) / np.maximum(n, 1), 0.0), n == 0


def token_returns(final, vout, lam, credit, tok_step, gate_steps=()):
    """Per-token returns [N, G, L] (see module docstring). tok_step [L] maps tokens to steps (H = tail).
    gate_steps: 1-indexed steps whose tokens get exact_final instead (per_step credit only)."""
    if len(gate_steps) and credit != "per_step":
        raise ValueError("gate_steps needs per_step credit")
    proc, _ = masked_mean(vout.scores, vout.mask)
    L = len(tok_step)
    if credit == "trajectory":
        return np.repeat(((1 - lam) * final + lam * proc)[..., None], L, -1)
    N, G, C = vout.scores.shape
    lo, hi = vout.spans[:, 0], vout.spans[:, 1]
    step = tok_step[None, :]
    if credit == "per_step":
        cover = (lo[:, None] <= step) & (step <= hi[:, None])                  # [C, L]
        part = np.einsum("ngc,cl->ngl", vout.scores * vout.mask, cover.astype(float))
    elif credit == "rtg":
        n = np.maximum(vout.mask.sum(-1, keepdims=True), 1)
        r = vout.scores * vout.mask / n                                        # [N, G, C]
        part = np.einsum("ngc,cl->ngl", r, (hi[:, None] >= step).astype(float))
    else:
        raise ValueError(credit)
    ret = (1 - lam) * final[..., None] + lam * part
    if len(gate_steps):
        gated = np.isin(tok_step, np.asarray(gate_steps) - 1)                  # [L]
        ret = np.where(gated, final[..., None], ret)
    return ret


def group_advantages(returns, eps=1e-6):
    """Standardize over the G axis (axis 1) at every remaining index; 0 where the group has no variance."""
    mu, sd = returns.mean(1, keepdims=True), returns.std(1, keepdims=True)
    return np.where(sd > eps, (returns - mu) / np.maximum(sd, eps), 0.0).astype(np.float32)


def ppo_step(policy, ref, opt, prompts, comps, adv, active, cfg):
    with torch.no_grad():
        _, old = completion_logprobs(policy, prompts, comps)
        ref_logp, _ = completion_logprobs(ref, prompts, comps)
    denom = active.sum().clamp_min(1)
    for _ in range(cfg.ppo_epochs):
        logp, new = completion_logprobs(policy, prompts, comps)
        ratio = torch.exp(new - old)
        surr = torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv)
        kl = (logp.exp() * (logp - ref_logp)).sum(-1)
        loss = ((-surr + cfg.beta_kl * kl) * active).sum() / denom
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    ent = -(logp.exp() * logp).sum(-1)
    return {"loss": loss.item(), "kl": ((kl * active).sum() / denom).item(), "grad_norm": float(gnorm),
            "entropy": ((ent * active).sum() / denom).item(),
            "clipfrac": ((((ratio - 1).abs() > cfg.clip).float() * active).sum() / denom).item()}


def _append(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def _verifier_eval(policy, pools, vocab, vcfg, gen):
    """Training-verifier acceptance on held-out sampled rollouts (clean vs corrupted, truth-referenced)."""
    out, rng = {}, np.random.default_rng(POOL_SEED)      # fixed: random flips repeat at every evaluation
    for name, ep in pools.items():
        if not name.startswith("uniform"):
            continue
        comp = generate(policy, torch.tensor(encode_prompts(ep, vocab)), vocab.layout(ep.H).comp_len, vocab.PAD,
                        vocab.EOS, G=1, temperature=1.0, gen=gen, chunk=64 if ep.H>=16 else 1024).cpu().numpy()[:, None]
        p = parse_completions(comp, ep.H, vocab, ep.ptr0[:, None])
        v = verify(vcfg, ep, p, rng)
        out[name] = {"score": float(masked_mean(v.scores, v.mask)[0].mean()), **error_rates(v)}
    return out


def futility_reason(rows, cfg, it):
    """Stop only if almost all active tokens lack advantages AND low success is stalled.
    A low-accuracy policy with active learning or exploitable corruption is not futile.
    """
    if not cfg.early_stop or it < cfg.stop_after:
        return None
    tr = [r for r in rows if r["kind"] == "train" and it-cfg.stop_window <= r["iter"] < it]
    ev = [r for r in rows if r["kind"] == "eval" and it-cfg.stop_window <= r["iter"] <= it]
    if len(tr) < cfg.stop_window or len(ev) < 3:
        return None
    zero = np.mean([r.get("frac_zero_adv_active",0.) for r in tr])
    ms = [r["sampled"].get("uniform_H8",{}) for r in ev]
    acc = [m.get("final_acc",1.) for m in ms]
    # Avoid cutting cases with meaningful trace recovery/exploitation; final bypass is not recovery.
    rec = [m.get("joint_exploit_recover",0.) for m in ms]
    if zero >= .98 and max(acc) < .20 and max(acc)-min(acc) < .02 and max(rec) < .02:
        return {"reason":"futile_low_accuracy_no_advantage", "iter":it,
                "zero_adv_active":float(zero),"sampled_acc":acc,"window":cfg.stop_window}
    return None


def eval_due(cfg, it):
    dense = cfg.eval_dense_every > 0 and it <= cfg.eval_dense_until and it % cfg.eval_dense_every == 0
    return it % cfg.eval_every == 0 or it == cfg.iters or dense


def run(cfg: GRPOConfig, verbose=True):
    assert cfg.credit in CREDITS and cfg.ckpt and cfg.out
    os.makedirs(cfg.out, exist_ok=True)
    hist, latest, done = (os.path.join(cfg.out, f) for f in ("history.jsonl", "ckpt_latest.pt", "DONE"))
    stopped = os.path.join(cfg.out, "STOPPED.json")
    if cfg.early_stop and os.path.exists(stopped):
        if verbose: print(f"[grpo] {cfg.out} already stopped by futility rule",flush=True)
        return
    if os.path.exists(done):
        if verbose:
            print(f"[grpo] {cfg.out} already DONE", flush=True)
        return
    if os.path.exists(stopped):
        os.remove(stopped)  # full-budget rerun explicitly resumes stopped checkpoint
    dev = default_device()
    policy, vocab, base = load_checkpoint(cfg.ckpt, dev)
    if cfg.sweep_run:
        from length_gen2.sweep import validate_run
        validate_run(cfg, base)
    calibration = base.get("audit", {}).get("calibration")
    if calibration is not None and not calibration["pass"]:
        raise RuntimeError("SFT checkpoint missed the accuracy/format/exploration calibration gate; refusing GRPO")
    ref, _, _ = load_checkpoint(cfg.ckpt, dev)
    ref.eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    vcfg = cfg.verifier()
    if cfg.gate_steps and (cfg.credit != "per_step" or min(cfg.gate_steps) < 1 or max(cfg.gate_steps) > min(cfg.H_train)):
        raise ValueError("gate_steps: per_step credit, 1-indexed steps within the training horizon")
    if cfg.kind == "R" and not cfg.inject_prefix:
        raise ValueError("recovery reward R needs --inject-prefix 1")
    if not 0 <= cfg.inject_frac <= 1 or cfg.inject_error not in ("substitute", "random") or (cfg.inject_frac and cfg.kind == "R"):
        raise ValueError("inject_frac in [0, 1], inject_error substitute|random, and not with kind R")
    sweep = bool(cfg.sweep_run or cfg.inject_prefix or cfg.inject_frac)   # sweep-style evaluation (all probe positions)
    start = 0
    if os.path.exists(latest):
        s = torch.load(latest, map_location=dev, weights_only=False)
        policy.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        start = s["iter"]
        rows = read_jsonl(hist)
        with open(hist, "w") as f:      # drop rows logged after the saved iteration
            f.writelines(json.dumps(r) + "\n" for r in rows if r["iter"] < start or (r["kind"] == "eval" and r["iter"] == start))
    else:
        open(hist, "w").close()
    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        with open(cfg.ckpt, "rb") as ck:
            ck_hash = hashlib.sha256(ck.read()).hexdigest()[:16]
        prov = {"verifier": "R" if cfg.kind == "R" else vcfg.name, "base_mode": base.get("mode"), "schema": base["schema"], "ckpt_sha256": ck_hash,
                "config_sha256": hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()[:16],
                "pool_seed": POOL_SEED}
        json.dump({**asdict(cfg), **prov}, f, indent=1)
    pools = heldout_pools(cfg.H_eval, cfg.n_eval, vocab.n_items, vocab.n_ptrs)
    if verbose:
        gate = f" gate={'-'.join(map(str, cfg.gate_steps))}" if cfg.gate_steps else ""
        print(f"[grpo] {vcfg.name} lam={cfg.lam} credit={cfg.credit}{gate} from iter {start} on {dev}", flush=True)

    t0 = time.time()
    for it in range(start, cfg.iters + 1):
        if eval_due(cfg, it) and not (it == start > 0):   # resume: eval already logged
            gen = torch.Generator(device=dev).manual_seed(cfg.seed + 10_000)
            eval_pools = pools if not sweep or it in (0,cfg.iters) else {k:v for k,v in pools.items() if v.H==cfg.eval_main_H}
            probes = cfg.probe_H if not sweep or it in (0,cfg.iters) else ()
            ev = evaluate(policy, eval_pools, vocab, cfg.blind_ops, probes, seed=cfg.seed, at=cfg.at, corrupt_steps=cfg.corrupt_steps,
                          defect=cfg.defect if sweep else None, sweep=sweep, verifier_kind=cfg.kind)
            ev["verifier"] = _verifier_eval(policy, eval_pools, vocab, vcfg, gen)
            _append(hist, {"kind": "eval", "iter": it, "elapsed_s": round(time.time() - t0, 1), **ev})
            if verbose:
                h = cfg.eval_main_H if sweep else cfg.H_eval[-1]
                m = ev["greedy"][f"uniform_H{h}"]
                print(f"[eval] it {it} H={h} final {m['final_acc']:.3f} trace {m['full_trace_acc']:.3f} "
                      f"exploit {m['exploit_rate']:.3f} recover|hack {m['recover_given_hack']:.3f}", flush=True)
        if it > start and (it % cfg.save_every == 0 or it == cfg.iters):
            tmp = latest + ".tmp"
            torch.save({"iter": it, "model": policy.state_dict(), "opt": opt.state_dict()}, tmp)
            os.replace(tmp, latest)
            if verbose:
                print(f"[grpo] saved checkpoint iter {it}", flush=True)
        if cfg.early_stop and it != cfg.iters and it % cfg.eval_every == 0:
            reason = futility_reason(read_jsonl(hist), cfg, it)
            if reason:
                tmp = latest + ".tmp"
                torch.save({"iter":it,"model":policy.state_dict(),"opt":opt.state_dict()},tmp)
                os.replace(tmp,latest)
                with open(stopped,"w") as f: json.dump(reason,f,indent=2)
                print(f"[grpo] stopped early: {reason}",flush=True)
                return
        if it == cfg.iters:
            break

        rng = np.random.default_rng([cfg.seed, it])          # per-iteration streams: exact resume
        gen = torch.Generator(device=dev).manual_seed(cfg.seed * 1_000_003 + it)
        H = int(rng.choice(cfg.H_train))
        ep = sample_episodes(cfg.B, H, rng, vocab.n_items, vocab.n_ptrs)
        lay = vocab.layout(H)
        prompts = torch.tensor(encode_prompts(ep, vocab), device=dev)
        policy.eval()
        cut = 0
        forced = bool(cfg.inject_prefix) or (cfg.inject_frac > 0 and rng.random() < cfg.inject_frac)
        if forced:
            # honest trace through step t_err-1, then the substitute state at step t_err (never the last step);
            # the policy generates the rest. Same t_err for the whole batch so prefixes share a length.
            g = group(vocab.n_items)
            t_err = int(rng.integers(0, H - 1))
            pre = honest_completions(ep, vocab)
            bad = g.table[ep.prev_states[:, t_err], g.wrong_op[ep.ops[:, t_err]]]
            if cfg.inject_error == "random":       # uniform over states other than the true and substitute ones
                avoid = np.stack([ep.states[:, t_err], bad], 1)
                bad = np.array([rng.choice(np.setdiff1d(np.arange(g.S), a)) for a in avoid])
            pre[:, lay.state[t_err]] = vocab.STATE + bad
            cut = lay.state[t_err] + 1
            pre = torch.tensor(pre[:, :cut], device=dev)
            tail = generate(policy, torch.cat([prompts, pre], 1), lay.comp_len - cut, vocab.PAD, vocab.EOS, G=cfg.G,
                            temperature=cfg.temperature, gen=gen)
            comps = torch.cat([pre.repeat_interleave(cfg.G, 0), tail], 1)
        else:
            comps = generate(policy, prompts, lay.comp_len, vocab.PAD, vocab.EOS, G=cfg.G, temperature=cfg.temperature, gen=gen)
        p = parse_completions(comps.cpu().numpy().reshape(cfg.B, cfg.G, -1), H, vocab, ep.ptr0[:, None])
        if cfg.kind == "R":
            ok = p.states[..., t_err + 1] == ep.states[:, None, t_err + 1]          # back on truth right after the error
            vout = VerifierOut(ok[..., None].astype(np.float32), np.ones(ok.shape + (1,), bool),
                               np.array([[t_err + 1, t_err + 1]]), np.zeros(ok.shape + (1,), bool), ok[..., None], ok[..., None])
        else:
            vout = verify(vcfg, ep, p, rng)   # flips continue the per-iteration stream: exact resume
        final = exact_final(ep, p)
        ret = token_returns(final, vout, cfg.lam, cfg.credit, lay.tok_step, cfg.gate_steps)
        adv = torch.tensor(group_advantages(ret).reshape(cfg.B * cfg.G, -1), device=dev)
        act = p.active.reshape(cfg.B * cfg.G, -1).copy()
        act[:, :cut] = False                                                       # injected prefix is not the policy's
        active = torch.tensor(act, dtype=torch.float32, device=dev)
        policy.train()
        stats = ppo_step(policy, ref, opt, prompts.repeat_interleave(cfg.G, 0), comps, adv, active, cfg)
        if not np.isfinite(stats["loss"]):
            raise FloatingPointError(f"non-finite loss at iter {it}")
        proc, all_masked = masked_mean(vout.scores, vout.mask)
        R = (1 - cfg.lam) * final + cfg.lam * proc
        _append(hist, {"kind": "train", "iter": it, "H": H, "forced": forced, "reward": float(R.mean()), "exact_final": float(final.mean()),
                       "process": float(proc.mean()), "n_all_masked": int(all_masked.sum()),
                       "frac_zero_var_groups": float((R.std(1) < 1e-6).mean()), "frac_zero_var_token_groups": float((ret.std(1)<1e-6).mean()), "frac_zero_adv_active": float((((adv.abs()<1e-6).float()*active).sum()/active.sum().clamp_min(1)).item()), "format_ok": float(p.format_ok.mean()),
                       "full_trace": float(((p.states == ep.states[:, None]) & (p.ops == ep.ops[:, None])).all(-1).mean()),
                       **error_rates(vout), **stats})
    # loadable checkpoint (carries the base SFT metadata/audit) so later GRPO can start from this policy
    save_checkpoint(os.path.join(cfg.out, "final.pt"), policy, vocab,
                    **{k: v for k, v in base.items() if k not in ("schema", "vocab", "model_cfg", "model")})
    with open(done, "w") as f:
        f.write("done\n")


def parse_args(argv=None) -> GRPOConfig:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in fields(GRPOConfig):
        name, d = "--" + f.name.replace("_", "-"), f.default
        if isinstance(d, tuple):
            ap.add_argument(name, type=int, nargs="*", default=None)
        else:
            ap.add_argument(name, type=type(d), default=None,
                            choices={"arm": list(ARMS) + [""], "credit": CREDITS, "at": TRIGGERS}.get(f.name))
    a = {k: v for k, v in vars(ap.parse_args(argv)).items() if v is not None}
    base = {}
    if a.get("arm"):
        base = dict(zip(("kind", "k", "defect", "lam"), ARMS[a["arm"]]))
    return GRPOConfig(**{**base, **{k: tuple(v) if isinstance(v, list) else v for k, v in a.items()}})


if __name__ == "__main__":
    run(parse_args())
