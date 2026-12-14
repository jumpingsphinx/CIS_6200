"""Transformer follow-up runs (REVIEW_2026-10-27.md, section 4.B), sequential and resumable.

  .venv/Scripts/python followup.py [--only B1 B2 ...] > results/followup/followup.log 2>&1

Every run writes results/followup/<job>.npz (the grpo.run history, which now includes the per-position
and on-track pi(OTHER | switch)); finished jobs are skipped. Jobs, cheapest and most informative first:

  B1   end-only blind spot at H=16 (no recovery, and r=4): where, by position, does it exploit?
  B2   per-step blind spot with the advantage zeroed at stable steps (mask_stable): does the dip go away?
  B2b  the mirror: advantage zeroed at switch steps (mask_switch), so only stable steps are trained; does
       pi(OTHER | switch) still fall (the dip as pure transfer from stable-step learning)?
  B7   oracle (truth) verifier vs bayes                       B8   random flips at 30% and 8%
  B10  KL beta 0.2 and 1.0                                    B9   off-track OTHER rate of a bayes-trained policy
  B4   group size G = 32, 128 at H=8 (B*G fixed)              B5   designed H=8 to 12000 iterations (de-censoring)
  B6   teacher OTHER rate 0.02 / 0.05 / 0.20 at H=8 (re-pretrained base models)
  B3   switch-flag token in the REV slot at H=8 (re-pretrained base model)

Second batch (2026-10-29), confidence rather than coverage:
  C2   blind-spot rate sweep on the transformer at H=16 (e = 0.3, 0.45, 0.6, 0.8): is the threshold e* = 0.41 there too?
  C1   two more seeds of the single-seed cells B10 (beta), B4 (G), B6 (teacher OTHER rate)
  C3   H=8 fixation: seed 0 to 20000 iterations, seed 2 to 12000

Third batch (2026-10-29), estimator weights on the transformer (bench A4 already covers the tabular learner):
  D1   RLOO and MaxRL group-size sweeps at H=8 (G = 8, 32, 128 at B*G = 256, 3 seeds): the escape-from-the-dip
       mechanism predicts the lone accepted sample's advantage is ~1 (RLOO), ~sqrt(G) (GRPO), ~G (MaxRL)
  D2   RLOO and MaxRL at the H=16 default cell, 3 seeds: same fate as GRPO, different clock (App. B)

Fourth batch (2026-12-01), credit as the fix (run with --only F1, log to results/followup/credit.log):
  F1   lagging blind spot at H=16 under reward-to-go, per-step + outcome at switch steps, per-step + later
       verdicts at switch steps (3 seeds each); the gated credit on the honest verifier; the late-placed
       truth-wrong blind spot under per-step / gated / reward-to-go
"""
import argparse
import os
import time
from dataclasses import replace

import numpy as np
import torch

import grpo
import teacher
from pipeline import ensure_base, keep_awake, log
from task import TEACHER_BASE

OUT = "results/followup"
CK = "checkpoints/designed/base_H{}.pt"


def onset(hist, level=0.2):
    hit = hist["pi_other_switch"] >= level
    return int(hist["iter"][np.argmax(hit)]) if hit.any() else None


def summarize(name, hist):
    pos = hist["pi_other_switch_pos"][-1]
    return (f"{name}: success peak {hist['success'].max():.3f} final {hist['success'][-5:].mean():.3f}"
            f"  pi(other|switch) final {hist['pi_other_switch'][-1]:.3f} (on track {hist['pi_other_switch_on'][-1]:.3f},"
            f" off {hist['pi_other_switch_off'][-1]:.3f}) min {hist['pi_other_switch'].min():.1e}"
            f"  onset(0.2) {onset(hist)}  kl {hist['kl'][-1]:.3f}\n"
            f"    final pi by position: {np.round(pos, 2).tolist()}")


def job(name, cfg, save_policy=None):
    path = f"{OUT}/{name}.npz"
    if os.path.exists(path):
        log(f"{name}: done, skipping")
        return dict(np.load(path))
    log(f"{name}: start  {cfg}")
    t0 = time.time()
    hist, policy = grpo.run(cfg, verbose=False)
    np.savez(path, **hist)
    if save_policy:
        tcfg = grpo.load_base(cfg.ckpt, grpo.device())[1]
        torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, save_policy)
    del policy
    torch.cuda.empty_cache()
    log(summarize(name, hist) + f"  ({(time.time() - t0) / 60:.1f} min)")
    return hist


def B1():
    base = grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="end_only", iters=1500, eval_every=25, ckpt=CK.format(16))
    job("B1_endonly_H16_s0", base, save_policy="checkpoints/designed/blind_spot_end_only_s0.pt")
    job("B1_endonly_r4_H16_s0", replace(base, iters=3000, eval_every=50, ckpt="checkpoints/designed_r4/base_H16.pt"))


def B2():
    job("B2_mask_H16_s0", grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="per_step", iters=1500, eval_every=25,
                                          ckpt=CK.format(16), mask_stable=True))
    job("B2_mask_H8_s0", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=3000, eval_every=50,
                                         ckpt=CK.format(8), mask_stable=True))


def B2b():
    job("B2b_maskswitch_H16_s0", grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="per_step", iters=1500, eval_every=25,
                                                 ckpt=CK.format(16), mask_switch=True))
    job("B2b_maskswitch_H8_s0", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=3000, eval_every=50,
                                                ckpt=CK.format(8), mask_switch=True))


def B7():
    job("B7_oracle_H16_s0", grpo.GRPOConfig(H=16, verifier="oracle", credit="per_step", iters=1500, eval_every=25, ckpt=CK.format(16)))
    job("B7_oracle_H8_s0", grpo.GRPOConfig(H=8, verifier="oracle", credit="per_step", iters=3000, eval_every=50, ckpt=CK.format(8)))


def B8():
    job("B8_flip30_H16_s0", grpo.GRPOConfig(H=16, verifier="random_flip", rate=0.30, credit="per_step", iters=1500, eval_every=25, ckpt=CK.format(16)))
    job("B8_flip08_H16_s0", grpo.GRPOConfig(H=16, verifier="random_flip", rate=0.08, credit="per_step", iters=1500, eval_every=25, ckpt=CK.format(16)))
    job("B8_flip30_H8_s0", grpo.GRPOConfig(H=8, verifier="random_flip", rate=0.30, credit="per_step", iters=3000, eval_every=50, ckpt=CK.format(8)))


def B10():
    for b in (0.2, 1.0):
        job(f"B10_beta{b}_H16_s0", grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="per_step", iters=1500, eval_every=25,
                                                    ckpt=CK.format(16), beta_kl=b))


def B9():
    from analysis.diag_on_track import split
    path = "checkpoints/designed/bayes_per_step_beta0_s0.pt"
    job("B9_bayes_beta0_H16_s0", grpo.GRPOConfig(H=16, verifier="bayes", credit="per_step", iters=1500, eval_every=25, ckpt=CK.format(16), beta_kl=0.0),
        save_policy=path)
    from verifiers import make_pool
    dev = grpo.device()
    tcfg = grpo.load_base(CK.format(16), dev)[1]
    pool = make_pool(tcfg, 2000, np.random.default_rng(321))
    rows = {}
    for label, ck in (("base", CK.format(16)), ("bayes-trained (beta 0)", path),
                      ("blind-spot-trained (beta 0)", "checkpoints/designed/blind_spot_per_step_beta0_s0.pt")):
        if not os.path.exists(ck):
            continue
        pol, _ = grpo.load_base(ck, dev)
        rows[label] = split(pol, pool, torch.Generator(device=dev).manual_seed(1))
        del pol
    lines = [f"{'':30s}" + "".join(f"{k:>28s}" for k in rows)]
    for key, lab in [("all", "pi(OTHER | switch), all"), ("on", "  on the filter's track"), ("off", "  off track"),
                     ("on_share", "share of switch steps on track"), ("stable_on", "pi(OTHER | stable), on track"),
                     ("stable_off", "pi(OTHER | stable), off track")]:
        lines.append(f"{lab:30s}" + "".join(f"{rows[k][key]:28.3f}" for k in rows))
    log("B9 off-track split:\n" + "\n".join(lines))
    open(f"{OUT}/B9_split.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")


def B4():
    for G in (32, 128):
        job(f"B4_G{G}_H8_s0", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=5500, eval_every=50,
                                              ckpt=CK.format(8), G=G, B=256 // G))


def B5():
    for s in (0, 1):
        job(f"B5_H8_long_s{s}", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=12000, eval_every=100,
                                                ckpt=CK.format(8), seed=s))


def B6():
    for alias, base in TEACHER_BASE.items():
        if os.path.exists(f"{OUT}/B6_{alias}_H8_s0.npz"):
            log(f"B6 {alias}: done, skipping")
            continue
        teacher.BASE = base
        try:
            ck = ensure_base(8, alias)
            if ck is None:
                continue
            job(f"B6_{alias}_H8_s0", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=5500, eval_every=50, ckpt=ck))
        finally:
            teacher.BASE = (0.80, 0.10, 0.10)


def B3():
    teacher.SWITCH_FLAG = True
    try:
        ck = ensure_base(8, "designed_flag")
        if ck is None:
            return
        for s in (0, 1):
            job(f"B3_flag_H8_s{s}", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=5500, eval_every=50, ckpt=ck, seed=s))
        job("B3_flag_H8_bayes_s0", grpo.GRPOConfig(H=8, verifier="bayes", credit="per_step", iters=3000, eval_every=50, ckpt=ck))
    finally:
        teacher.SWITCH_FLAG = False


def C2():
    for e in (0.3, 0.45, 0.6, 0.8):
        job(f"C2_rate{e}_H16_s0", grpo.GRPOConfig(H=16, verifier="blind_spot", rate=e, credit="per_step", iters=1500, eval_every=25,
                                                   ckpt=CK.format(16)))


def C1():
    for s_ in (1, 2):
        for b in (0.2, 1.0):
            job(f"B10_beta{b}_H16_s{s_}", grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="per_step", iters=1500, eval_every=25,
                                                         ckpt=CK.format(16), beta_kl=b, seed=s_))
    for s_ in (1, 2):
        for G in (32, 128):
            job(f"B4_G{G}_H8_s{s_}", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=5500, eval_every=50,
                                                    ckpt=CK.format(8), G=G, B=256 // G, seed=s_))
    for s_ in (1, 2):
        for alias, base in TEACHER_BASE.items():
            teacher.BASE = base
            try:
                ck = ensure_base(8, alias)
                if ck is None:
                    continue
                job(f"B6_{alias}_H8_s{s_}", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=5500, eval_every=50,
                                                           ckpt=ck, seed=s_))
            finally:
                teacher.BASE = (0.80, 0.10, 0.10)


def C3():
    job("B5_H8_long20k_s0", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=20000, eval_every=100,
                                            ckpt=CK.format(8), seed=0))
    job("B5_H8_long_s2", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=12000, eval_every=100,
                                         ckpt=CK.format(8), seed=2))


def D1():
    for est in ("rloo", "maxrl"):
        for G in (8, 32, 128):
            for s_ in range(3):
                job(f"D1_{est}_G{G}_H8_s{s_}", grpo.GRPOConfig(H=8, verifier="blind_spot", rate=1.0, credit="per_step", iters=5500, eval_every=50,
                                                               ckpt=CK.format(8), G=G, B=256 // G, seed=s_, estimator=est))


def D2():
    for est in ("rloo", "maxrl"):
        for s_ in range(3):
            job(f"D2_{est}_H16_s{s_}", grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="per_step", iters=1500, eval_every=25,
                                                       ckpt=CK.format(16), seed=s_, estimator=est))


def F1():
    """Credit at the H=16 default cell (bench counterpart: results/credit C2 / C5). Baselines already run: per_step
    (results/designed), end_only (B1), bayes and oracle (B7)."""
    lag = grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, iters=1500, eval_every=25, ckpt=CK.format(16))
    credits = {"psoutcome": dict(credit="per_step", flag_credit="outcome"), "togo": dict(credit="to_go"),
               "psfuture": dict(credit="per_step", flag_credit="future")}
    for s_ in range(3):
        for cn, kw in credits.items():
            job(f"F1_{cn}_H16_s{s_}", replace(lag, seed=s_, **kw))
    # an audit false alarm: the honest verifier with switch steps gated anyway
    job("F1_bayes_psoutcome_H16_s0", replace(lag, verifier="bayes", rate=0.0, **credits["psoutcome"]))
    # truth-wrong blind spot on the last four positions, where to_go / end_only do not protect on the bench
    late = replace(lag, verifier="blind_spot_pos", placement="late4", rate=0.7, flag_group="placed")
    for cn in ("per_step", "psoutcome", "togo"):
        job(f"F1_late4_{cn}_H16_s0", replace(late, **credits.get(cn, dict(credit="per_step"))))


def F2():
    """The gated runs analysis/audit_then_train.py still lacks: the blind spot placed on the first four and on the
    scattered positions. flag_group='placed' is the set the trajectory audit returns for these verifiers
    (results/audit/credit_audit_s*.json, per-step reading: exactly the placed positions in all three pools)."""
    for pl in ("scat4", "early4"):
        job(f"F2_{pl}_psoutcome_H16_s0", grpo.GRPOConfig(H=16, verifier="blind_spot_pos", placement=pl, rate=0.7, flag_group="placed",
                                                         credit="per_step", flag_credit="outcome", iters=1500, eval_every=25,
                                                         ckpt=CK.format(16)))


def F4():
    """Trajectory-average credit with the trusted outcome at the last step only, for the lagging verifier on three
    seeds (trajectory-average alone: results/designed/tf_H16 end_only__blind_spot-uniform). The idea tested: no verdict
    follows the last step, so the average cannot correct a wrong move the verifier accepts there. Result: final success
    0.510 / 0.544 / 0.505 against 0.500 / 0.528 / 0.490 without it and 0.522 / 0.555 / 0.527 for the exact verifier, so
    about half of the gap remains. The trained model takes the stale move at t = 14 (0.45 to 0.54 of the hint changes
    there, pi_other_switch_pos) and at t = 2, not at the last step, with or without the outcome at the last step."""
    lag = grpo.GRPOConfig(H=16, verifier="blind_spot", rate=1.0, credit="end_only", flag_credit="outcome", flag_group="last",
                          iters=1500, eval_every=25, ckpt=CK.format(16))
    for s_ in range(3):
        job(f"F4_endonly_lastoutcome_H16_s{s_}", replace(lag, seed=s_))


JOBS = [("F1", F1), ("F2", F2), ("F4", F4), ("B1", B1), ("B2", B2), ("B2b", B2b), ("B7", B7), ("B8", B8), ("B10", B10), ("B9", B9), ("B4", B4), ("B5", B5), ("B6", B6), ("B3", B3), ("C2", C2), ("C1", C1), ("C3", C3), ("D2", D2), ("D1", D1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[n for n, _ in JOBS])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
    with keep_awake():
        for name, fn in JOBS:
            if name in args.only:
                log(f"##### {name}")
                fn()
    log("followup done")


if __name__ == "__main__":
    main()
