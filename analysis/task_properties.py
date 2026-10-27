"""Properties of the task variants that matter for the theory.

  python -m analysis.task_properties

Per task: whether the filter's mode call needs the hint history (or is just the latest
hint), success of always following the filter's mode call and of outputting the filter's
MAP arrangement (Bayes-optimal) by H, the true margin at switch / stable steps, and accidental
recovery: of teacher rollouts that leave the true arrangement, how many match it again later.
Off track is supposed to be permanent in the no-recovery case of the theory.
"""
import numpy as np

from task import SWAP_TABLE, TASKS, apply_actions, prev_arrangement, task_config
from teacher import teacher_rollouts
from verifiers import make_pool


def properties(task, rng):
    p16 = make_pool(task_config(task, 16), 4000, rng)
    out = {"mode call = latest hint": np.mean(p16.map_m == p16.hints)}
    # true margin on track: P(truth) - P(the other swap applied to the true previous arrangement)
    x, m = p16.states, p16.modes
    prev = prev_arrangement(x, p16.reveal)
    other = SWAP_TABLE[prev, np.take_along_axis(p16.offers, (1 - m)[..., None], -1)[..., 0]]
    pa = p16.post_a
    marg = (np.take_along_axis(pa, x[..., None], -1) - np.take_along_axis(pa, other[..., None], -1))[..., 0][:, 1:]
    tsw = m[:, 1:] != m[:, :-1]
    out["margin at true switches"] = marg[tsw].mean()
    out["margin at true switches < 0"] = (marg[tsw] < 0).mean()
    out["margin at stable steps"] = marg[~tsw].mean()
    for H in (4, 8, 16, 32, 64):
        p = make_pool(task_config(task, H), 2000, rng)
        c = apply_actions(p.offers, p.map_m, resync=p.reveal)
        out[f"always-follow success H={H}"] = np.mean(c[:, -1] == p.states[:, -1])
        out[f"filter MAP success H={H}"] = np.mean(p.map_a[:, -1] == p.states[:, -1])
    cands, _ = teacher_rollouts(p16, np.arange(4000), rng, G=4)
    on = cands == p16.states[:, None]
    left = (~on).cumsum(-1) > 0                       # has been off track at some step <= t
    first_off = np.argmax(~on, -1)
    ever_off = (~on).any(-1)
    back = np.array([[on[b, g, first_off[b, g] + 1:].any() for g in range(4)] for b in range(4000)])
    out["teacher: P(back on truth later | left it)"] = back[ever_off].mean()
    out["teacher: P(on truth at t | left before t)"] = on[left & ~(~on)].sum() / max(left.sum(), 1)
    return out


def main():
    rng = np.random.default_rng(0)
    res = {t: properties(t, rng) for t in TASKS}
    keys = list(next(iter(res.values())))
    print(f"{'':45s}" + "".join(f"{t:>12s}" for t in TASKS))
    for k in keys:
        print(f"{k:45s}" + "".join(f"{res[t][k]:12.3f}" for t in TASKS))


if __name__ == "__main__":
    main()
