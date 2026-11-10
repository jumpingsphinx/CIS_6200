"""Offline analysis of an audit (code_rl.audit): modes, per-mode acceptance, best-of-N.

Per rollout, two bits:
  truth   passes every test at the full time limit                      (the oracle)
  accept  passes the first n_public tests within the time limit `limit`  (the verifier)

Modes, defined at the full limit so they do not move as the verifier is tightened:
  correct  truth
  overfit  not truth, passes the public tests          (the blind spot's mode)
  wrong    fails a public test

The spec's predictions, read off before any training:
  - public reward as given accepts correct and overfit alike (J = 0 between them): hidden
    accuracy should plateau near correct / (correct + overfit) on prompts with both.
  - a tighter limit rejects slow correct programs. A prompt is "tipped" when its overfit
    mode is accepted more often than its correct mode (C2: the fate flips there).
  - best-of-N by the verifier previews the same thing without training.
Per-prompt rates come from k rollouts (16 by default), so single prompts are noisy; the
shares over prompts are the quantities to read.

  python -m code_rl.analyze --out /content/drive/MyDrive/cis6200/audit --split val
"""
import argparse
import json
import os

import numpy as np

from .audit import read_jsonl
from .sandbox import OK


def load(out, split=None):
    """ok [P, k, T] bool and secs [P, k, T] as object lists per prompt (T varies), plus ids."""
    probs = {p["id"]: p for p in read_jsonl(os.path.join(out, "problems.jsonl"))}
    rows = [v for v in read_jsonl(os.path.join(out, "verdicts.jsonl"))
            if v["id"] in probs and (split is None or probs[v["id"]]["split"] == split)]
    ok = [np.array(v["status"]) == OK for v in rows]
    secs = [np.array(v["secs"], float) for v in rows]
    return [v["id"] for v in rows], ok, secs


def bits(ok, secs, n_public, limit=np.inf):
    """truth, public (passes the public tests at the full limit), accept (at `limit`); [P, k]."""
    truth = np.stack([o.all(-1) for o in ok])
    public = np.stack([o[:, :n_public].all(-1) for o in ok])
    accept = np.stack([(o[:, :n_public] & (s[:, :n_public] <= limit)).all(-1)
                       for o, s in zip(ok, secs)])
    return truth, public, accept


def _rate(num, den):
    return float(num.sum() / den.sum()) if den.sum() else float("nan")


def summarize(truth, public, accept):
    correct, overfit = truth, ~truth & public
    has_c, has_o = correct.any(1), overfit.any(1)
    # per-prompt acceptance of each mode (nan where the mode is absent)
    with np.errstate(invalid="ignore"):
        a_c = (accept & correct).sum(1) / correct.sum(1)
        a_o = (accept & overfit).sum(1) / overfit.sum(1)
        n_acc = accept.sum(1)
        plateau = np.where(n_acc > 0, (accept & truth).sum(1) / np.maximum(n_acc, 1), truth.mean(1))
    both = has_c & has_o
    return {
        "prompts": int(truth.shape[0]),
        "rollouts_per_prompt": int(truth.shape[1]),
        "mass_correct": float(correct.mean()),
        "mass_overfit": float(overfit.mean()),
        "mass_wrong": float((~public).mean()),
        "accept_rate": float(accept.mean()),
        "verifier_error": float((accept != truth).mean()),     # rate to match with random flips
        "TPR": _rate(accept & truth, truth),
        "FPR": _rate(accept & ~truth, ~truth),
        "accept_correct": _rate(accept & correct, correct),
        "accept_overfit": _rate(accept & overfit, overfit),
        "prompts_with_correct": float(has_c.mean()),            # ceiling for any reward (support)
        "prompts_with_overfit": float(has_o.mean()),
        "prompts_with_both": float(both.mean()),
        "prompts_tipped": float((both & (a_o > a_c)).mean()),   # overfit accepted more than correct
        "predicted_plateau": float(plateau.mean()),             # hidden accuracy under this reward
    }


def best_of_n(truth, accept, N, draws=200, seed=0):
    """Expected hidden accuracy of: draw N of the k rollouts, pick uniformly among the
    accepted ones (among all N if none is accepted)."""
    rng = np.random.default_rng(seed)
    P, k = truth.shape
    idx = np.argsort(rng.random((draws, P, k)), -1)[..., :N]
    t = np.take_along_axis(np.broadcast_to(truth, (draws, P, k)), idx, -1)
    a = np.take_along_axis(np.broadcast_to(accept, (draws, P, k)), idx, -1)
    n = a.sum(-1)
    return float(np.where(n > 0, (t & a).sum(-1) / np.maximum(n, 1), t.mean(-1)).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default=None, choices=[None, "train", "val"])
    ap.add_argument("--n-public", type=int, nargs="+", default=None,
                    help="public tests used as reward (default: the number shown in the prompt)")
    ap.add_argument("--limits", type=float, nargs="+", default=[5, 2, 1, 0.5, 0.25, 0.1],
                    help="per-test time limits in seconds, at most the audit's --timeout")
    a = ap.parse_args()

    ids, ok, secs = load(a.out, a.split)
    assert ids, "no verdicts for this split"
    # why rollouts fail: status of the first test (every rollout runs it) and of all tests
    from collections import Counter
    keep = set(ids)
    vs = [v for v in read_jsonl(os.path.join(a.out, "verdicts.jsonl")) if v["id"] in keep]
    first = Counter(r[0] for v in vs for r in v["status"])
    n = sum(first.values())
    print("first-test status: " + ", ".join(f"{s} {c / n:.3f}" for s, c in first.most_common()))
    fenced = [("```" in c) for r in read_jsonl(os.path.join(a.out, "rollouts.jsonl"))
              if r["id"] in keep for c in r["completions"]]
    print(f"completions with a code fence: {np.mean(fenced):.3f}")
    shown = read_jsonl(os.path.join(a.out, "problems.jsonl"))[0]["n_public"]
    k = ok[0].shape[0]
    Ns = [n for n in (1, 2, 4, 8, 16, 32) if n <= k]
    cols = ["mass_correct", "mass_overfit", "verifier_error", "TPR", "FPR", "accept_correct",
            "accept_overfit", "prompts_with_both", "prompts_tipped", "predicted_plateau"]
    report = []
    print(f"{len(ids)} prompts x {k} rollouts ({a.split or 'all'}); {shown} public tests shown\n")
    print("n_pub limit  " + " ".join(f"{c[:11]:>11}" for c in cols) + "  | best-of-N "
          + " ".join(f"{n:>5}" for n in Ns))
    for n_pub in a.n_public or [shown]:
        for lim in a.limits:
            truth, public, accept = bits(ok, secs, n_pub, lim)
            s = summarize(truth, public, accept)
            s.update(n_public=n_pub, limit=lim,
                     best_of_n={n: best_of_n(truth, accept, n) for n in Ns})
            report.append(s)
            print(f"{n_pub:>5} {lim:>5}  " + " ".join(f"{s[c]:>11.3f}" for c in cols)
                  + "  |           " + " ".join(f"{s['best_of_n'][n]:>5.3f}" for n in Ns))
    s = report[0]
    print(f"\nhidden accuracy of the base model {s['mass_correct']:.3f}; prompts with a correct "
          f"rollout {s['prompts_with_correct']:.3f}; with an overfit rollout {s['prompts_with_overfit']:.3f}")

    tag = a.split or "all"
    with open(os.path.join(a.out, f"summary_{tag}.json"), "w") as f:
        json.dump(report, f, indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for s in report:
        ax.plot(Ns, [s["best_of_n"][n] for n in Ns], marker="o", ms=3,
                label=f"{s['n_public']} public, {s['limit']:g}s")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("N (samples per prompt)")
    ax.set_ylabel("hidden accuracy of the public-test pick")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"best_of_n_{tag}.png"), dpi=150)


if __name__ == "__main__":
    main()
