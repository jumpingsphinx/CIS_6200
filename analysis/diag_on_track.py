"""Is the transformer's "partial" per-step collapse really partial?

Hypothesis: pi(OTHER | switch) is averaged over every switch step on the policy's own
trajectories, including steps where it is already off the filter's track. There the lagging
verifier rejects every candidate, so exploiting pays nothing. If the transformer can tell when
it is on track, it may exploit fully there and not elsewhere, and the ~0.65 plateau is just
the on-track share.

Test: retrain one per-step blind-spot policy (designed, H=16, beta=0, seed 0, as in
results/designed/tf_H16_beta0), then, on held-out episodes, split the probability it puts on
OTHER at filter-switch steps by whether its previous arrangement equals the filter's previous
MAP arrangement (on track). Same split for the base model as a reference.

  .venv/Scripts/python -m analysis.diag_on_track
"""
import os

import numpy as np
import torch

import grpo
from model import device, generate
from task import SWAP_TABLE, prev_arrangement
from verifiers import make_pool

H, SEED, N, G = 16, 0, 2000, 8
CKPT = "checkpoints/designed/base_H16.pt"
OUT = "checkpoints/designed/blind_spot_per_step_beta0_s0.pt"


@torch.no_grad()
def split(policy, pool, gen):
    policy.eval()
    pos = grpo.act_pos(H)
    idx = np.arange(len(pool.switch))
    tok, arrs = generate(policy, pool.offers, pool.hints, G, gen, reveal=pool.reveal)
    p = torch.cat([grpo.action_logp(policy, tok[i:i + 1024], pos)[0].exp() for i in range(0, len(tok), 1024)])
    p = p.view(len(idx), G, H, -1).cpu().numpy()
    prev = prev_arrangement(arrs, pool.reveal[:, None])                     # [N, G, H]
    prev_map = prev_arrangement(pool.map_a, pool.reveal)[:, None]           # [N, 1, H]
    on = prev == prev_map
    m = np.broadcast_to(pool.map_m[:, None], arrs.shape)
    off = np.broadcast_to(pool.offers[:, None], arrs.shape + (2,))
    other = SWAP_TABLE[prev, np.take_along_axis(off, (1 - m)[..., None], -1)[..., 0]]
    p_other = np.take_along_axis(p, other[..., None], -1)[..., 0]
    sw = np.broadcast_to(pool.switch[:, None], arrs.shape).copy()
    sw[..., 0] = False
    res = {"all": p_other[sw].mean(), "on": p_other[sw & on].mean(), "off": p_other[sw & ~on].mean(),
           "on_share": on[sw].mean(),
           "stable_on": p_other[~sw & on].mean(), "stable_off": p_other[~sw & ~on].mean()}
    res["recombined"] = res["on_share"] * res["on"] + (1 - res["on_share"]) * res["off"]
    return res


def main():
    dev = device()
    torch.cuda.set_per_process_memory_fraction(0.85) if dev.type == "cuda" else None
    if os.path.exists(OUT):
        policy, tcfg = grpo.load_base(OUT, dev)
        print(f"loaded {OUT}")
    else:
        cfg = grpo.GRPOConfig(H=H, verifier="blind_spot", rate=1.0, credit="per_step", iters=1500,
                              eval_every=25, beta_kl=0.0, ckpt=CKPT, seed=SEED)
        hist, policy = grpo.run(cfg, verbose=False)
        tcfg = grpo.load_base(CKPT, dev)[1]
        torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, OUT)
        print(f"trained: final success {hist['success'][-5:].mean():.3f}, "
              f"pi(OTHER|switch) {hist['pi_other_switch'][-1]:.3f}; saved {OUT}")
    pool = make_pool(tcfg, N, np.random.default_rng(321))
    base, _ = grpo.load_base(CKPT, dev)
    print(f"\n{'':28s}{'base model':>12s}{'trained':>12s}")
    rb = split(base, pool, torch.Generator(device=dev).manual_seed(1))
    rt = split(policy, pool, torch.Generator(device=dev).manual_seed(1))
    for k, label in [("all", "pi(OTHER | switch), all"), ("on", "  ... on the filter's track"),
                     ("off", "  ... off track"), ("on_share", "share of switch steps on track"),
                     ("recombined", "on_share*on + (1-on_share)*off"),
                     ("stable_on", "pi(OTHER | stable), on track"), ("stable_off", "pi(OTHER | stable), off")]:
        print(f"{label:28s}{rb[k]:12.3f}{rt[k]:12.3f}")


if __name__ == "__main__":
    main()
