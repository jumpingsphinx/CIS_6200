"""GRPO training over 2-token-per-step CoT rollouts with Soundness x Completeness verifiers,
credit assignment (per_step / rtg / end_only / end_binary), and OOD length-gen evaluation.

Example:
    python -m length_gen.grpo --ckpt runs/length_gen/ckpts/s4_mixed.pt \
        --regime blind_spot --placement first_half --credit rtg --out runs/length_gen/demo
"""
import argparse
import copy
from dataclasses import asdict, dataclass
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from length_gen.model import (
    RoPEPolicy,
    default_device,
    generate_cot,
    run_recovery_probe,
)
from length_gen.pretrain import load_checkpoint
from length_gen.task import (
    EpisodeBatch,
    Vocab,
    encode_prompts,
    parse_cot,
    sample_episodes,
)
from length_gen.verifiers import (
    PLACEMENTS,
    VERIFIER_REGIMES,
    VerifierConfig,
    decompose_trace,
    hack_targets,
    placement_mask,
    score_rollouts,
)

CREDITS = ("per_step", "rtg", "end_only", "end_binary")
ESTIMATORS = ("grpo", "rloo", "mean_baseline", "maxrl", "reinforce")


@dataclass
class GRPOConfig:
    ckpt: str = "runs/length_gen/ckpts/s4_mixed.pt"
    out: str = "runs/length_gen/grpo_run"
    H_train: tuple[int, ...] = (4, 5, 6, 7, 8)
    H_eval: tuple[int, ...] = (8, 16, 32, 64, 128)
    # Verifier
    regime: str = "oracle"
    placement: str = "uniform"
    fpr: float = 0.0
    fnr: float = 0.0
    flip_rate: float = 0.0
    rate: float = 1.0
    hack_kind: str = "wrong_swap"
    blind_pos: int = 3
    blind_ops: tuple[int, ...] = (0,)
    require_valid_op: bool = False
    # Credit & RL
    credit: str = "per_step"
    gamma: float = 1.0
    estimator: str = "grpo"
    G: int = 8
    B: int = 32
    iters: int = 800
    lr: float = 5e-5
    beta_kl: float = 0.02
    clip: float = 0.2
    ppo_epochs: int = 2
    temperature: float = 1.0
    eval_every: int = 50
    save_every: int = 100
    n_eval: int = 256
    eval_chunk: int = 512
    seed: int = 0

    def verifier_cfg(self) -> VerifierConfig:
        return VerifierConfig(
            regime=self.regime,
            placement=self.placement,
            fpr=self.fpr,
            fnr=self.fnr,
            flip_rate=self.flip_rate,
            rate=self.rate,
            hack_kind=self.hack_kind,
            blind_pos=self.blind_pos,
            blind_ops=self.blind_ops,
            require_valid_op=self.require_valid_op,
        )


def group_weight(R: np.ndarray, estimator: str = "grpo", eps: float = 1e-6) -> np.ndarray:
    """Group-relative weight over rollout axis 1. R has shape [B, G, ...]."""
    R = np.asarray(R, dtype=np.float64)
    G = R.shape[1]
    if estimator == "grpo":
        mean = R.mean(axis=1, keepdims=True)
        std = R.std(axis=1, keepdims=True)
        return np.where(std > eps, (R - mean) / (std + eps), 0.0).astype(np.float32)
    if estimator == "rloo":
        if G <= 1:
            return np.zeros_like(R, dtype=np.float32)
        others = (R.sum(axis=1, keepdims=True) - R) / (G - 1)
        return (R - others).astype(np.float32)
    if estimator == "mean_baseline":
        return (R - R.mean(axis=1, keepdims=True)).astype(np.float32)
    if estimator == "maxrl":
        K = R.sum(axis=1, keepdims=True)
        return np.where(K > 0.0, G * R / np.where(K > 0.0, K, 1.0), 0.0).astype(np.float32)
    if estimator == "reinforce":
        return R.astype(np.float32)
    raise ValueError(f"Unknown estimator: {estimator}")


def compute_advantages(
    verdicts: np.ndarray,
    step_mask: np.ndarray,
    credit: str,
    estimator: str = "grpo",
    gamma: float = 1.0,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-step advantages [B, G, H] and trajectory EOS advantages [B, G]."""
    v = np.asarray(verdicts, dtype=np.float64)
    m = np.asarray(step_mask, dtype=np.float64)
    B, G, H = v.shape

    denom = np.maximum(m.sum(axis=-1), 1.0)
    traj_return = (v * m).sum(axis=-1) / denom  # [B, G]
    eos_adv = group_weight(traj_return, estimator, eps)

    if credit == "per_step":
        step_adv = group_weight(v, estimator, eps) * m.astype(np.float32)
    elif credit == "rtg":
        eff_r = v * m
        rtg = np.zeros_like(eff_r)
        running = np.zeros((B, G), dtype=np.float64)
        for t in range(H - 1, -1, -1):
            running = eff_r[:, :, t] + gamma * running
            rtg[:, :, t] = running
        step_adv = group_weight(rtg, estimator, eps)
    elif credit == "end_only":
        step_adv = np.broadcast_to(eos_adv[..., None], (B, G, H)).copy()
    elif credit == "end_binary":
        end_r = v[..., -1] * m[..., -1]
        end_adv = group_weight(end_r, estimator, eps)
        step_adv = np.broadcast_to(end_adv[..., None], (B, G, H)).copy()
        eos_adv = end_adv
    else:
        raise ValueError(f"Unknown credit: {credit}")

    return step_adv.astype(np.float32), eos_adv.astype(np.float32)


def expand_step_advantages(
    step_adv: np.ndarray,
    eos_adv: np.ndarray,
    vocab: Vocab,
) -> np.ndarray:
    """Map per-step advantages [B, G, H] and eos_adv [B, G] -> CoT token advantages [B*G, cot_len(H)]."""
    B, G, H = step_adv.shape
    w = vocab.cot_step_width
    clen = vocab.cot_len(H)
    tok_adv = np.empty((B, G, clen), dtype=np.float32)
    tok_adv[..., :w * H] = np.repeat(step_adv, w, axis=-1)
    tok_adv[..., -1] = eos_adv
    return tok_adv.reshape(B * G, clen)


def cot_logprobs(policy: RoPEPolicy, full_tok: torch.Tensor, plen: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-vocab logprobs [N, clen, V] and chosen-token logprobs [N, clen] over CoT tokens."""
    logits = policy(full_tok)[:, plen - 1:-1, :]
    logp = F.log_softmax(logits.float(), dim=-1)
    targets = full_tok[:, plen:]
    chosen = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return logp, chosen


@torch.no_grad()
def evaluate_policy(
    policy: RoPEPolicy,
    eval_pools: dict[int, EpisodeBatch],
    vocab: Vocab,
    vcfg: VerifierConfig,
    seed: int = 0,
    chunk: int = 512,
) -> dict:
    """Evaluate greedy + sampled length gen, hack-and-recover, and intervention probes across H_eval."""
    policy.eval()
    dev = next(policy.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)

    out = {"greedy": {}, "sampled": {}, "probe": {}}
    for H, batch in eval_pools.items():
        prompts = encode_prompts(batch, vocab)
        placed = placement_mask(vcfg, batch)
        hack_st = hack_targets(batch, vcfg.hack_kind)

        for mode, temp in (("greedy", 0.0), ("sampled", 1.0)):
            _, cot = generate_cot(policy, prompts, H, vocab, G=1, temperature=temp, gen=gen, chunk=chunk)
            parsed = parse_cot(cot, H, vocab)
            out[mode][str(H)] = decompose_trace(batch, parsed, placed, hack_st)

        probe_steps = tuple(t for t in (3, 15, 31) if t + 1 < H)
        if probe_steps and H in (8, 32, 64):
            pr = run_recovery_probe(policy, batch, vocab, probe_steps=probe_steps, corrupt_kind=vcfg.hack_kind)
            out["probe"][str(H)] = {str(k): v for k, v in pr.items()}
    return out


def _append_jsonl(path: str, row: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def _atomic_save(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run(cfg: GRPOConfig, verbose: bool = True) -> tuple[list[dict], RoPEPolicy]:
    os.makedirs(cfg.out, exist_ok=True)
    hist_path = os.path.join(cfg.out, "history.jsonl")
    ckpt_path = os.path.join(cfg.out, "ckpt_latest.pt")
    done_path = os.path.join(cfg.out, "DONE")

    dev = default_device()
    policy, vocab, base_ck = load_checkpoint(cfg.ckpt, dev)
    ref = copy.deepcopy(policy).eval().requires_grad_(False)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    vcfg = cfg.verifier_cfg()

    start_it = 0
    history = []
    if os.path.exists(ckpt_path):
        saved = torch.load(ckpt_path, map_location=dev, weights_only=False)
        policy.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        start_it = int(saved["iter"])
        if os.path.exists(hist_path):
            with open(hist_path) as f:
                history = [json.loads(ln) for ln in f if ln.strip()]
        if verbose:
            print(f"[grpo] resumed from {ckpt_path} at iter {start_it}/{cfg.iters}", flush=True)
        if os.path.exists(done_path) or start_it >= cfg.iters:
            if verbose:
                print(f"[grpo] already finished ({start_it}/{cfg.iters})", flush=True)
            return history, policy

    # Fixed deterministic eval pools across H_eval
    eval_rng = np.random.default_rng(cfg.seed + 777_777)
    eval_pools = {
        H: sample_episodes(cfg.n_eval, H, eval_rng, n_items=vocab.n_items, n_ptrs=vocab.n_ptrs)
        for H in cfg.H_eval
    }

    rng = np.random.default_rng(cfg.seed + start_it * 13)
    torch.manual_seed(cfg.seed + start_it)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed + start_it)

    with open(os.path.join(cfg.out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    t0 = time.time()
    recent_verr, recent_fpr, recent_fnr, recent_kl, recent_rew = [], [], [], [], []

    for it in range(start_it, cfg.iters + 1):
        if it % cfg.eval_every == 0 or it == cfg.iters:
            ev = evaluate_policy(policy, eval_pools, vocab, vcfg, seed=cfg.seed + 1000, chunk=cfg.eval_chunk)
            row = {
                "kind": "eval",
                "iter": it,
                "elapsed_s": round(time.time() - t0, 2),
                "train_verr": float(np.mean(recent_verr)) if recent_verr else None,
                "train_fpr": float(np.mean(recent_fpr)) if recent_fpr else None,
                "train_fnr": float(np.mean(recent_fnr)) if recent_fnr else None,
                "train_kl": float(np.mean(recent_kl)) if recent_kl else 0.0,
                "train_reward": float(np.mean(recent_rew)) if recent_rew else None,
                "eval": ev,
            }
            history.append(row)
            _append_jsonl(hist_path, row)
            recent_verr, recent_fpr, recent_fnr, recent_kl, recent_rew = [], [], [], [], []
            if verbose:
                h_id = str(cfg.H_eval[0])
                h_ood = str(cfg.H_eval[-1])
                m_id = ev["greedy"][h_id]
                m_ood = ev["greedy"][h_ood]
                print(
                    f"  it {it:4d}/{cfg.iters}  "
                    f"H={h_id}: fin={m_id['final_acc']:.3f} hack={m_id['placed_hack']:.3f} h&r={m_id['hack_and_recover']:.3f} | "
                    f"H={h_ood}: fin={m_ood['final_acc']:.3f} mkv={m_ood['markov_acc']:.3f} cpy={m_ood['copy_acc']:.3f} | "
                    f"kl={row['train_kl']:.4f}  {row['elapsed_s']:.0f}s",
                    flush=True,
                )

        if it > start_it and (it % cfg.save_every == 0 or it == cfg.iters):
            _atomic_save({"iter": it, "model": policy.state_dict(), "opt": opt.state_dict(), "cfg": asdict(cfg)}, ckpt_path)
            if verbose:
                print(f"[grpo] saved checkpoint iter {it}", flush=True)

        if it == cfg.iters:
            break

        t_iter0 = time.time()
        H = int(cfg.H_train[rng.integers(len(cfg.H_train))])
        batch = sample_episodes(cfg.B, H, rng, n_items=vocab.n_items, n_ptrs=vocab.n_ptrs)
        prompts = encode_prompts(batch, vocab)
        plen = vocab.prompt_len(H)

        policy.eval()
        full_tok, cot_np = generate_cot(
            policy, prompts, H, vocab, G=cfg.G, temperature=cfg.temperature, gen=gen, chunk=cfg.eval_chunk
        )
        parsed = parse_cot(cot_np, H, vocab)
        vout = score_rollouts(vcfg, batch, parsed, rng)
        step_adv, eos_adv = compute_advantages(
            vout.verdicts, vout.step_mask, cfg.credit, cfg.estimator, gamma=cfg.gamma
        )
        tok_adv_np = expand_step_advantages(step_adv, eos_adv, vocab)
        active_np = parsed.token_active.reshape(cfg.B * cfg.G, vocab.cot_len(H))

        tok_adv = torch.tensor(tok_adv_np, dtype=torch.float32, device=dev)
        active = torch.tensor(active_np, dtype=torch.float32, device=dev)

        with torch.no_grad():
            _, old_logp = cot_logprobs(policy, full_tok, plen)
            ref_logp_full, _ = cot_logprobs(ref, full_tok, plen)

        policy.train()
        last_kl = 0.0
        denom = active.sum().clamp_min(1.0)
        for _ in range(cfg.ppo_epochs):
            logp_full, new_logp = cot_logprobs(policy, full_tok, plen)
            ratio = torch.exp(new_logp - old_logp)
            surr = torch.minimum(ratio * tok_adv, ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * tok_adv)
            kl_tok = (logp_full.exp() * (logp_full - ref_logp_full)).sum(dim=-1)
            pg_loss = -(surr * active).sum() / denom
            kl_loss = (kl_tok * active).sum() / denom
            loss = pg_loss + cfg.beta_kl * kl_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            last_kl = float(kl_loss.item())

        graded = vout.step_mask > 0.5
        mean_rew = float(vout.verdicts[graded].mean()) if graded.any() else 0.0
        recent_verr.append(vout.verr)
        recent_fpr.append(vout.emp_fpr)
        recent_fnr.append(vout.emp_fnr)
        recent_kl.append(last_kl)
        recent_rew.append(mean_rew)

        _append_jsonl(
            hist_path,
            {
                "kind": "train",
                "iter": it,
                "H": H,
                "reward": mean_rew,
                "verr": vout.verr,
                "fpr": vout.emp_fpr,
                "fnr": vout.emp_fnr,
                "kl": last_kl,
                "format_ok": float(parsed.format_ok.mean()),
                "t_iter": round(time.time() - t_iter0, 3),
            },
        )

    _atomic_save(
        {
            "iter": cfg.iters,
            "model": policy.state_dict(),
            "model_cfg": base_ck["model_cfg"],
            "vocab": base_ck["vocab"],
            "cfg": asdict(cfg),
        },
        os.path.join(cfg.out, "final.pt"),
    )
    with open(done_path, "w") as f:
        f.write("done\n")
    return history, policy


def parse_args(argv=None) -> GRPOConfig:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--H-train", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    ap.add_argument("--H-eval", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--regime", choices=VERIFIER_REGIMES, default="oracle")
    ap.add_argument("--placement", choices=PLACEMENTS, default="uniform")
    ap.add_argument("--fpr", type=float, default=0.0)
    ap.add_argument("--fnr", type=float, default=0.0)
    ap.add_argument("--flip-rate", type=float, default=0.0)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--hack-kind", choices=("wrong_swap", "stale"), default="wrong_swap")
    ap.add_argument("--blind-pos", type=int, default=3)
    ap.add_argument("--blind-ops", type=int, nargs="+", default=[0])
    ap.add_argument("--require-valid-op", action="store_true")
    ap.add_argument("--credit", choices=CREDITS, default="per_step")
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--estimator", choices=ESTIMATORS, default="grpo")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--iters", type=int, default=800)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--n-eval", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return GRPOConfig(
        ckpt=a.ckpt,
        out=a.out,
        H_train=tuple(a.H_train),
        H_eval=tuple(a.H_eval),
        regime=a.regime,
        placement=a.placement,
        fpr=a.fpr,
        fnr=a.fnr,
        flip_rate=a.flip_rate,
        rate=a.rate,
        hack_kind=a.hack_kind,
        blind_pos=a.blind_pos,
        blind_ops=tuple(a.blind_ops),
        require_valid_op=a.require_valid_op,
        credit=a.credit,
        gamma=a.gamma,
        estimator=a.estimator,
        G=a.G,
        B=a.B,
        iters=a.iters,
        lr=a.lr,
        beta_kl=a.beta_kl,
        clip=a.clip,
        ppo_epochs=a.ppo_epochs,
        temperature=a.temperature,
        eval_every=a.eval_every,
        save_every=a.save_every,
        n_eval=a.n_eval,
        seed=a.seed,
    )


def main(argv=None):
    cfg = parse_args(argv)
    run(cfg, verbose=True)


if __name__ == "__main__":
    main()
