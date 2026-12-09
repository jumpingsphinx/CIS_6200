"""Variable-horizon SFT pretraining for the RoPE transformer + Stage 0 length-gen gate audit.

Example:
    python -m length_gen.pretrain --n-items 4 --teacher-mode mixed --steps 4000 \
        --out runs/length_gen/ckpts/s4_mixed.pt
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from length_gen.model import (
    ModelConfig,
    RoPEPolicy,
    default_device,
    generate_cot,
    n_params,
    run_recovery_probe,
    sample_pos_ids,
)
from length_gen.task import (
    TeacherConfig,
    Vocab,
    encode_full,
    encode_prompts,
    parse_cot,
    sample_episodes,
    sample_teacher_cot,
    teacher_token_entropy,
)
from length_gen.verifiers import VerifierConfig, decompose_trace, hack_targets, placement_mask


@dataclass
class PretrainConfig:
    n_items: int = 4
    n_ptrs: int = 0
    H_train: tuple[int, ...] = (4, 5, 6, 7, 8)
    H_eval: tuple[int, ...] = (8, 16, 32, 64, 128)
    teacher_mode: str = "mixed"
    p_follow: float = 0.85
    p_wrong_swap: float = 0.06
    p_stale: float = 0.06
    p_wrong_copy: float = 0.03
    p_recover: float = 0.20
    d_model: int = 128
    n_layer: int = 6
    n_head: int = 4
    d_mlp: int = 512
    rope_base: float = 10000.0
    pos_jitter_max: int = 0
    steps: int = 4000
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 200
    log_every: int = 250
    n_val: int = 512
    n_audit: int = 256
    seed: int = 0
    out: str = "runs/length_gen/ckpts/s4_mixed.pt"

    def vocab(self) -> Vocab:
        return Vocab(n_items=self.n_items, n_ptrs=self.n_ptrs)

    def teacher_cfg(self) -> TeacherConfig:
        return TeacherConfig(
            mode=self.teacher_mode,
            p_follow=self.p_follow,
            p_wrong_swap=self.p_wrong_swap,
            p_stale=self.p_stale,
            p_wrong_copy=self.p_wrong_copy,
            p_recover=self.p_recover,
        )

    def model_cfg(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab().size,
            d_model=self.d_model,
            n_layer=self.n_layer,
            n_head=self.n_head,
            d_mlp=self.d_mlp,
            rope_base=self.rope_base,
            pos_jitter_max=self.pos_jitter_max,
        )


def _cot_ce_loss(policy: RoPEPolicy, tok: torch.Tensor, plen: int, pos_ids: torch.Tensor | None = None) -> torch.Tensor:
    logits = policy(tok, pos_ids=pos_ids)[:, plen - 1:-1, :]
    targets = tok[:, plen:]
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


@torch.no_grad()
def eval_val_ce(
    policy: RoPEPolicy,
    val_tokens: dict[int, torch.Tensor],
    vocab: Vocab,
    bs: int = 256,
) -> dict[int, float]:
    policy.eval()
    out = {}
    for H, tok in val_tokens.items():
        plen = vocab.prompt_len(H)
        tot, n = 0.0, 0
        for lo in range(0, tok.shape[0], bs):
            sub = tok[lo:lo + bs]
            logits = policy(sub)[:, plen - 1:-1, :]
            targets = sub[:, plen:]
            tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item()
            n += targets.numel()
        out[H] = tot / n
    policy.train()
    return out


@torch.no_grad()
def audit_length_gen(
    policy: RoPEPolicy,
    vocab: Vocab,
    H_eval: tuple[int, ...] = (8, 16, 32, 64, 128),
    n_eval: int = 256,
    seed: int = 123,
    chunk: int = 512,
) -> dict:
    """Evaluate greedy and sampled length generalization across H_eval plus recovery probes."""
    policy.eval()
    rng = np.random.default_rng(seed)
    dev = next(policy.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    vcfg_ref = VerifierConfig(regime="oracle", placement="first_half")

    results = {"greedy": {}, "sampled": {}, "probe": {}}
    for H in H_eval:
        batch = sample_episodes(n_eval, H, rng, n_items=vocab.n_items, n_ptrs=vocab.n_ptrs)
        prompts = encode_prompts(batch, vocab)
        placed = placement_mask(vcfg_ref, batch)
        hack_st = hack_targets(batch, "wrong_swap")

        for mode, temp in (("greedy", 0.0), ("sampled", 1.0)):
            _, cot = generate_cot(policy, prompts, H, vocab, G=1, temperature=temp, gen=gen, chunk=chunk)
            parsed = parse_cot(cot, H, vocab)
            metrics = decompose_trace(batch, parsed, placed, hack_st)
            results[mode][str(H)] = metrics

        probe_steps = tuple(t for t in (3, 15, 31, 63) if t + 1 < H)
        if probe_steps and H in (8, 32, 64):
            pr = run_recovery_probe(policy, batch, vocab, probe_steps=probe_steps, corrupt_kind="wrong_swap")
            results["probe"][str(H)] = {str(k): v for k, v in pr.items()}
    return results


def _atomic_save(obj: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def pretrain(cfg: PretrainConfig, verbose: bool = True) -> tuple[RoPEPolicy, dict]:
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = default_device()
    vocab = cfg.vocab()
    tcfg = cfg.teacher_cfg()
    mcfg = cfg.model_cfg()

    policy = RoPEPolicy(mcfg).to(dev)
    if verbose:
        print(
            f"[pretrain] S_{cfg.n_items} (V={vocab.size}, ptrs={cfg.n_ptrs}) "
            f"teacher={cfg.teacher_mode} H_train={cfg.H_train} jitter={cfg.pos_jitter_max} "
            f"params={n_params(policy) / 1e6:.2f}M dev={dev}",
            flush=True,
        )

    # Fixed validation sets for each training horizon
    val_rng = np.random.default_rng(cfg.seed + 99_991)
    val_tokens = {}
    for H in cfg.H_train:
        vb = sample_episodes(cfg.n_val, H, val_rng, n_items=cfg.n_items, n_ptrs=cfg.n_ptrs)
        v_ops, v_st, _ = sample_teacher_cot(vb, tcfg, val_rng)
        val_tokens[H] = torch.tensor(encode_full(vb, vocab, v_ops, v_st), dtype=torch.long, device=dev)

    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    def lr_mult(step_idx: int) -> float:
        warm = min(1.0, (step_idx + 1) / max(1, cfg.warmup_steps))
        prog = min(step_idx, cfg.steps) / max(1, cfg.steps)
        return warm * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    h_max = max(cfg.H_train)
    floor_hmax = teacher_token_entropy(tcfg, h_max, vocab)
    t0 = time.time()
    history = []

    policy.train()
    for step in range(1, cfg.steps + 1):
        H = int(cfg.H_train[rng.integers(len(cfg.H_train))])
        batch = sample_episodes(cfg.batch_size, H, rng, n_items=cfg.n_items, n_ptrs=cfg.n_ptrs)
        c_ops, c_st, _ = sample_teacher_cot(batch, tcfg, rng)
        tok = torch.tensor(encode_full(batch, vocab, c_ops, c_st), dtype=torch.long, device=dev)
        pos_ids = sample_pos_ids(tok.shape[0], tok.shape[1], cfg.pos_jitter_max, dev, rng) if cfg.pos_jitter_max > 0 else None

        loss = _cot_ce_loss(policy, tok, vocab.prompt_len(H), pos_ids=pos_ids)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % cfg.log_every == 0 or step == cfg.steps:
            val_ce = eval_val_ce(policy, val_tokens, vocab)
            mean_val = float(np.mean(list(val_ce.values())))
            rec = {"step": step, "train_ce": float(loss.item()), "val_ce_mean": mean_val, "val_ce_hmax": val_ce[h_max]}
            history.append(rec)
            if verbose:
                print(
                    f"  step {step:5d}/{cfg.steps}  train_ce {loss.item():.4f}  "
                    f"val_ce(H={h_max}) {val_ce[h_max]:.4f} (markov_floor {floor_hmax:.4f})  "
                    f"{time.time() - t0:.1f}s",
                    flush=True,
                )

    audit = audit_length_gen(policy, vocab, H_eval=cfg.H_eval, n_eval=cfg.n_audit, seed=cfg.seed + 123)
    if verbose:
        print("[pretrain] Stage 0 length-gen audit (greedy):", flush=True)
        for H in cfg.H_eval:
            m = audit["greedy"][str(H)]
            print(
                f"  H={H:3d}  final={m['final_acc']:.3f}  step={m['step_acc']:.3f}  "
                f"copy={m['copy_acc']:.3f}  markov={m['markov_acc']:.3f}  fmt={m['format_ok']:.3f}",
                flush=True,
            )
        if audit["probe"]:
            print(f"[pretrain] Recovery probe: {json.dumps(audit['probe'])}", flush=True)

    payload = {
        "model": policy.state_dict(),
        "model_cfg": asdict(mcfg),
        "vocab": {"n_items": cfg.n_items, "n_ptrs": cfg.n_ptrs},
        "teacher_cfg": asdict(tcfg),
        "pretrain_cfg": asdict(cfg),
        "history": history,
        "audit": audit,
    }
    if cfg.out:
        _atomic_save(payload, cfg.out)
        if verbose:
            print(f"[pretrain] saved checkpoint -> {cfg.out}", flush=True)
    return policy, payload


def load_checkpoint(path: str, dev: torch.device | None = None) -> tuple[RoPEPolicy, Vocab, dict]:
    dev = default_device() if dev is None else dev
    ck = torch.load(path, map_location=dev, weights_only=False)
    mcfg = ModelConfig(**ck["model_cfg"])
    vocab = Vocab(**ck["vocab"])
    policy = RoPEPolicy(mcfg).to(dev)
    policy.load_state_dict(ck["model"])
    return policy, vocab, ck


def parse_args(argv=None) -> PretrainConfig:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-items", type=int, default=4)
    ap.add_argument("--n-ptrs", type=int, default=0)
    ap.add_argument("--H-train", type=int, nargs="+", default=[4, 5, 6, 7, 8])
    ap.add_argument("--H-eval", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    ap.add_argument("--teacher-mode", choices=("markov", "mixed"), default="mixed")
    ap.add_argument("--p-recover", type=float, default=0.20)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--d-mlp", type=int, default=512)
    ap.add_argument("--rope-base", type=float, default=10000.0)
    ap.add_argument("--pos-jitter-max", type=int, default=0)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--log-every", type=int, default=250)
    ap.add_argument("--n-audit", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/length_gen/ckpts/s4_mixed.pt")
    a = ap.parse_args(argv)
    return PretrainConfig(
        n_items=a.n_items,
        n_ptrs=a.n_ptrs,
        H_train=tuple(a.H_train),
        H_eval=tuple(a.H_eval),
        teacher_mode=a.teacher_mode,
        p_recover=a.p_recover,
        d_model=a.d_model,
        n_layer=a.n_layer,
        n_head=a.n_head,
        d_mlp=a.d_mlp,
        rope_base=a.rope_base,
        pos_jitter_max=a.pos_jitter_max,
        steps=a.steps,
        batch_size=a.batch_size,
        lr=a.lr,
        log_every=a.log_every,
        n_audit=a.n_audit,
        seed=a.seed,
        out=a.out,
    )


def main(argv=None):
    cfg = parse_args(argv)
    pretrain(cfg, verbose=True)


if __name__ == "__main__":
    main()
