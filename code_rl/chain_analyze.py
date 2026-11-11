"""Read a chain_audit run: what the base model does per primitive, per position and under
each test suite, before any training.

  kinds per primitive   r / o / n shares of each step type (run alone on the reference path).
                        Target for a usable primitive: r around 0.85-0.9 and o a few percent,
                        like the toy's teacher (0.80 / 0.10 / 0.10). o = 0 means the other
                        reading is outside the base model's support and nothing can drift there.
  on track by position  share of rollouts whose cumulative output is still right after step t.
  blind primitive table for each primitive taken as the blind one (all its steps blind):
                        correct  truly correct at the end
                        acc_inc  accepted at every step by the incomplete suite
                        overfit  accepted by it and not correct (its false positives)
                        other@b  share of blind steps taken in the other reading
                        vacuous  share of tasks where the incomplete suite has no input left
                                 (every input reaches that primitive's boundary); the three
                                 suite columns are over the remaining tasks only. A primitive
                                 that is always vacuous can only be a blind spot via wrong tests.

  python -m code_rl.chain_analyze --out runs/chain_H4 --split val
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

from . import chain
from .audit import read_jsonl


def load(out, split=None):
    tasks = {t["id"]: t for t in read_jsonl(os.path.join(out, "tasks.jsonl"))
             if split is None or t["split"] == split}
    scored = [s for s in read_jsonl(os.path.join(out, "scored.jsonl")) if s["id"] in tasks]
    return tasks, scored


def kinds_by_prim(tasks, scored):
    c = defaultdict(Counter)
    for s in scored:
        for row in s["rollouts"]:
            for st, k in zip(tasks[s["id"]]["steps"], row["kinds"]):
                c[st["prim"]][k] += 1
    return {p: {k: v[k] / sum(v.values()) for k in "ron"} | {"n_steps": sum(v.values())}
            for p, v in c.items()}


def on_track(tasks, scored):
    """[H]: share of rollouts accepted by the complete suite at every step up to t."""
    acc = np.array([np.cumprod(chain.verdicts(tasks[s["id"]], row))
                    for s in scored for row in s["rollouts"]])
    return acc.mean(0)


def blind_table(tasks, scored):
    out = {}
    for prim in chain.PRIMS:
        rows = []
        for s in scored:
            t = tasks[s["id"]]
            blind = [i for i, st in enumerate(t["steps"]) if st["prim"] == prim]
            if not blind:
                continue
            vac = not chain.suite_inputs(t, "incomplete", blind).any()
            for row in s["rollouts"]:
                truth = chain.verdicts(t, row).all()
                inc = chain.verdicts(t, row, "incomplete", blind).all()
                rows.append((truth, inc, inc and not truth, vac,
                             np.mean([row["kinds"][i] == "o" for i in blind])))
        if rows:
            a = np.array(rows, float)
            live = a[a[:, 3] == 0]          # suite statistics only where the suite has inputs
            m = live.mean(0) if len(live) else np.full(5, np.nan)
            out[prim] = {"correct": m[0], "acc_inc": m[1], "overfit": m[2],
                         "vacuous": a[:, 3].mean(), "other_at_blind": a[:, 4].mean(),
                         "rollouts": len(rows)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None, choices=[None, "train", "val"])
    a = ap.parse_args()
    tasks, scored = load(a.out, a.split)
    assert scored, "nothing scored for this split"
    rows = [r for s in scored for r in s["rollouts"]]
    H = len(rows[0]["kinds"])
    found = np.mean([[c == "1" for c in r["found"]] for r in rows])
    kp = kinds_by_prim(tasks, scored)
    allk = Counter(k for r in rows for k in r["kinds"])
    n = sum(allk.values())
    print(f"{len(scored)} tasks x {len(scored[0]['rollouts'])} rollouts, H = {H} ({a.split or 'all'})")
    print(f"step functions found in the completion: {found:.3f}")
    print(f"all steps: right {allk['r'] / n:.3f}  other {allk['o'] / n:.3f}  neither {allk['n'] / n:.3f}\n")
    print(f"{'primitive':<12} {'right':>6} {'other':>6} {'neither':>7} {'steps':>6}")
    for p, v in sorted(kp.items(), key=lambda kv: -kv[1]["r"]):
        print(f"{p:<12} {v['r']:>6.3f} {v['o']:>6.3f} {v['n']:>7.3f} {v['n_steps']:>6}")
    ot = on_track(tasks, scored)
    print("\non track after step t: " + " ".join(f"{x:.3f}" for x in ot))
    print(f"final success (complete suite): {ot[-1]:.3f}\n")
    bt = blind_table(tasks, scored)
    print(f"{'blind prim':<12} {'correct':>7} {'acc_inc':>7} {'overfit':>7} {'other@b':>7} {'vacuous':>7}")
    for p, v in sorted(bt.items(), key=lambda kv: kv[1]["vacuous"]):
        print(f"{p:<12} {v['correct']:>7.3f} {v['acc_inc']:>7.3f} {v['overfit']:>7.3f} "
              f"{v['other_at_blind']:>7.3f} {v['vacuous']:>7.3f}")
    with open(os.path.join(a.out, f"chain_summary_{a.split or 'all'}.json"), "w") as f:
        json.dump({"kinds": kp, "on_track": ot.tolist(), "blind": bt, "found": float(found)}, f, indent=1)


if __name__ == "__main__":
    main()
