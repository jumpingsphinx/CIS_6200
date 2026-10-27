"""Validate verifiers.py on base rollouts.

Kinds are labelled from the TRUE trajectory (the audit), the blind spot is built from the
filter, so the check that the lagging verifier's accepted arrangement is the wrong_mode
kind is an independent one.
"""
import numpy as np

from task import apply_actions, task_config
from verifiers import (KINDS, acceptance_table, aggregate_error, classify_kinds, make_pool,
                       margin_profile, placement_profile, verdicts)

BASE = np.array([0.80, 0.10, 0.10])  # follow filter mode call / other swap / no-op


def base_rollouts(pool, idx, G, rng):
    B, H = len(idx), pool.cfg.H
    k = rng.choice(3, size=(B, G, H), p=BASE)
    m = pool.map_m[idx][:, None, :]
    actions = np.where(k == 0, m, np.where(k == 1, 1 - m, 2))
    offers = np.broadcast_to(pool.offers[idx][:, None], (B, G, H, 2))
    return apply_actions(offers, actions, resync=pool.reveal[idx][:, None, :])


def print_table(name, tab):
    print(f"  {name:12s}" + "".join(f"{k:>18s}" for k in KINDS))
    for c in ("stable", "switch", "all"):
        print(f"  {c:12s}" + "".join(f"{tab[(c, k)][0]:9.3f} (n={tab[(c, k)][1]:6d})" for k in KINDS))


def main(task):
    print(f"=== task: {task}")
    cfg = task_config(task, 8)
    rng = np.random.default_rng(0)
    pool = make_pool(cfg, 4000, rng)
    idx = np.arange(4000)
    G = 8
    cands = base_rollouts(pool, idx, G, rng)
    kind = classify_kinds(pool, idx, cands)
    ctx = np.broadcast_to(pool.switch[idx][:, None], cands.shape)

    # sanity on the kind labels themselves
    true_c = np.broadcast_to(pool.states[idx][:, None], cands.shape)
    assert np.array_equal(kind == 0, cands == true_c)

    print(f"filter MAP == truth: {np.mean(pool.map_a == pool.states):.3f};"
          f" filter-switch rate: {pool.switch[:, 1:].mean():.3f};"
          f" true-switch rate: {np.mean(pool.modes[:, 1:] != pool.modes[:, :-1]):.3f}")

    # margin: thin at switches
    m = pool.margin
    assert np.allclose(m, margin_profile(pool.post_a, pool.states))
    print(f"mean true margin: stable {m[~pool.switch].mean():.3f}, switch {m[pool.switch].mean():.3f}")
    assert m[pool.switch].mean() < m[~pool.switch].mean() - 0.2 * (task == "rebuild") - 0.1 * (task != "rebuild")

    # blind arrangement == wrong_mode kind whenever the filter is right around a true switch
    x, prev = pool.states, np.concatenate([np.zeros((4000, 1), int), pool.states[:, :-1]], 1)
    ok_prev = np.concatenate([np.ones((4000, 1), bool), pool.map_a[:, :-1] == pool.states[:, :-1]], 1)
    sel = pool.switch & (pool.map_m == pool.modes) & ok_prev
    blind_kind = classify_kinds(pool, idx, pool.blind[:, None, :])[:, 0]
    assert sel.sum() > 500 and np.all(blind_kind[sel] == 1)
    print(f"lagging blind spot == wrong_mode kind on all {sel.sum()} clean switch steps")

    v_bayes = verdicts("bayes", pool, idx, cands, 0.0, rng)
    v_blind = verdicts("blind_spot", pool, idx, cands, 1.0, rng)
    assert np.array_equal(v_blind[~ctx], v_bayes[~ctx]), "lagging verifier erred off a switch step"

    tb = acceptance_table(v_bayes, kind, ctx)
    tl = acceptance_table(v_blind, kind, ctx)
    print("per-kind acceptance on base rollouts")
    print_table("bayes", tb)
    print_table("blind_spot", tl)
    # bayes ranks correct above wrong_mode at switch steps on either task
    assert tb[("switch", "wrong_mode")][0] < tb[("switch", "correct")][0]
    # The per-mode-fate quantity against the TRUTH is a property of the task, not the code:
    # on `rebuild` (hint noise 0.05) the lagging verifier clearly inverts the ranking; on
    # `original` (hint noise 0.2) about half of filter-called switches are false alarms, where
    # keeping the previous mode is right, so the inversion is roughly a tie.
    gap = tl[("switch", "wrong_mode")][0] - tl[("switch", "correct")][0]
    print(f"  blind_spot at switch steps: wrong_mode - correct acceptance = {gap:+.3f}")
    if task == "rebuild":
        assert gap > 0.2

    err_blind = aggregate_error(v_blind, v_bayes)
    e_flip = placement_profile("uniform", cfg.H, err_blind)
    v_flip = verdicts("random_flip", pool, idx, cands, e_flip, rng)
    err_flip = aggregate_error(v_flip, v_bayes)
    tf = acceptance_table(v_flip, kind, ctx)
    print_table("random_flip", tf)
    se = np.sqrt(err_blind * (1 - err_blind) / v_flip.size)
    print(f"aggregate error vs bayes: blind_spot {err_blind:.4f}, matched random_flip {err_flip:.4f}"
          f" (se {se:.4f})")
    assert abs(err_flip - err_blind) < 4 * se

    # random_flip corrupts independently of the kind: P(v != v_bayes | kind) = e for all kinds
    for k, kname in enumerate(KINDS):
        sel = kind == k
        r = (v_flip[sel] != v_bayes[sel]).mean()
        tol = 4 * np.sqrt(err_blind * (1 - err_blind) / sel.sum())
        print(f"  random_flip disagreement | {kname:10s}: {r:.4f}")
        assert abs(r - err_blind) < tol

    # placement profiles: thin is per-episode and lands mostly on switch steps
    thin = placement_profile("thin", cfg.H, 1.0, margin=pool.margin)
    print(f"thin placement: P(switch | thin) = {pool.switch[thin > 0].mean():.3f},"
          f" P(switch) = {pool.switch.mean():.3f}")
    print("PASS")


if __name__ == "__main__":
    for task in ("original", "rebuild"):
        main(task)
