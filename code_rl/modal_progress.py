"""Progress, time left and estimated cost of the runs in a modal_grpo group, read from the Modal volume.

    .venv/bin/python -m code_rl.modal_progress --group per_step

The volume is committed at each adapter save (every 10 iterations at H <= 8, every 5 at H = 16), so
what this shows lags the live run by up to that many iterations. Costs are estimates: GPU list price
plus ~$0.45/h for the 4 CPUs and 32 GB RAM each run reserves (not checked against Modal's bill; the
dashboard's Usage page has the real figure).
"""
import argparse
import json

import modal

from code_rl.modal_grpo import GROUPS, HSET

RATE = {"A100-40GB": 2.10 + 0.45, "A100-80GB": 2.50 + 0.45}     # $/h, estimate
EVAL_MIN = {4: 2.0, 8: 3.0, 16: 5.0}                            # minutes per eval, measured / estimated
ITERS, EVALS = 100, 11


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="per_step")
    a = ap.parse_args()
    vol = modal.Volume.from_name("cis6200-grpo")
    tot_spent = tot_left = 0.0
    for name, H, _ in GROUPS[a.group]:
        try:
            raw = b"".join(vol.read_file(f"/grpo/{name}/history.jsonl")).decode()
        except Exception:
            print(f"{name:40s} no history yet"); continue
        rows = []
        for ln in raw.splitlines():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
        tr = [r for r in rows if r["kind"] == "train"]
        ev = [r for r in rows if r["kind"] == "eval"]
        if not tr:
            print(f"{name:40s} no iterations saved yet"); continue
        done, recent = tr[-1]["it"] + 1, sum(r["t_iter"] for r in tr[-10:]) / len(tr[-10:])
        h_spent = (sum(r["t_iter"] for r in tr) + len(ev) * EVAL_MIN[H] * 60) / 3600
        h_left = ((ITERS - done) * recent + (EVALS - len(ev)) * EVAL_MIN[H] * 60) / 3600 if done < ITERS else 0.0
        rate = RATE[HSET[H]["gpu"]]
        tot_spent += h_spent * rate; tot_left += h_left * rate
        e = ev[-1]
        print(f"{name:40s} it {done:3d}/100  {recent:3.0f} s/it  ~{h_left:.1f} h left  "
              f"~${h_spent * rate:.0f} spent / ~${(h_spent + h_left) * rate:.0f} total   "
              f"eval it {e['it']:3d}: success {e['truth_success']:.3f}  blind other {e['blind_o']:.3f}")
    print(f"group {a.group}: ~${tot_spent:.0f} spent, ~${tot_left:.0f} to go (estimates; plus sampling ~$1 per run)")


if __name__ == "__main__":
    main()
