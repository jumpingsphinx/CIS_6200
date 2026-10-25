"""Properties of the task variants that matter for the theory.

  python task_properties.py

Per task: whether the filter's mode call needs the hint history (or is just the latest
hint), the success of always following the filter (the ceiling) by H, and accidental
recovery: of teacher rollouts that leave the true arrangement, how many match it again later.
Off track is supposed to be permanent in the no-recovery case of the theory.
"""
import numpy as np

from task import TASKS, task_config
from teacher import teacher_rollouts
from verifiers import make_pool


def properties(task, rng):
    p16 = make_pool(task_config(task, 16), 4000, rng)
    out = {"mode call = latest hint": np.mean(p16.map_m == p16.hints)}
    for H in (4, 8, 16, 32, 64):
        p = make_pool(task_config(task, H), 2000, rng)
        from task import apply_actions
        c = apply_actions(p.offers, p.map_m)
        out[f"ceiling H={H}"] = np.mean(c[:, -1] == p.states[:, -1])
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
