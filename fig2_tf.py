"""Figure 2 of main.pdf on the TRANSFORMER (per-position Theorem 3, neural learner).

The bench reproduced Fig. 2 in A10 (analysis/theory_sweeps.py). This runs the same design on the 1.2M
transformer: a truth-wrong, position-placed blind spot (verifier `blind_spot_pos`, the paper's Fig. 2 blind
spot) at e = 0.7 on four positions placed early / scattered / late, under per-step and end-only credit, without
recovery (task `designed`) and with recovery every step (`designed_r1`). H = 16 as in the paper.

Predictions (Fig. 2):
  (a) per-step, no recovery : every placement collapses, EARLY FIRST; success -> low.
  (b) per-step, recovery=1  : all placements collapse at the same time; only a late placement harms success.
  (c) end-only, no recovery : only the LATE placement is exploited; early/scattered stay on the honest curve.
  (d) end-only, recovery=1  : every placement is exploitable again; recovery hides it from success but the late one.

  python fig2_tf.py --phase norec   # panels (a,c): pretrains designed H16 if needed, runs the no-recovery cells
  python fig2_tf.py --phase rec     # panels (b,d): pretrains designed_r1 H16, runs the recovery cells
  python fig2_tf.py --plot          # build results/designed/fig2_tf/fig2.png from whatever npz exist

One seed per cell (Fig. 2 is illustrative, like the paper's). Resumable: existing checkpoints and npz are skipped.
"""
import argparse
import os

import numpy as np   # plotting needs only numpy + matplotlib; torch/grpo/model are imported lazily below

OUT = "results/designed/fig2_tf"
H = 16
E = 0.7
PLACEMENTS = ("early4", "scat4", "late4")
PRETRAIN_STEPS = 6000


def ensure_base(task):
    """Pretrain checkpoints/{task}/base_H16.pt if missing or still an untrained stub (val CE > 1.5)."""
    import torch
    import pretrain as pt
    from model import device, n_params
    path = f"checkpoints/{task}/base_H{H}.pt"
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        import torch.nn.functional as F
        from model import Policy
        from teacher import act_pos
        from verifiers import make_pool
        pol = Policy(ck["model_cfg"]); pol.load_state_dict(ck["model"]); pol.eval()
        rng = np.random.default_rng(0); pool = make_pool(ck["task_cfg"], 300, rng); pos = act_pos(H)
        tot = nt = 0
        with torch.no_grad():
            for tok, tgt in pt.batches(pool, rng, 150):
                lg = pol.arr_logits(torch.tensor(tok), pos)
                tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), torch.tensor(tgt).reshape(-1), reduction="sum").item()
                nt += tgt.size
        if tot / nt < 1.5:
            print(f"[{task}] base_H{H} already trained (val CE {tot/nt:.3f})", flush=True)
            return path
        print(f"[{task}] base_H{H} is a stub (val CE {tot/nt:.3f}); retraining", flush=True)
    print(f"[{task}] pretraining base_H{H} ({PRETRAIN_STEPS} steps) on {device()}", flush=True)
    policy, tcfg, ce = pt.pretrain(H, PRETRAIN_STEPS, task=task)
    os.makedirs(f"checkpoints/{task}", exist_ok=True)
    torch.save({"model": policy.state_dict(), "model_cfg": policy.cfg, "task_cfg": tcfg}, path)
    print(f"[{task}] saved {path} (val CE {ce:.4f}, {n_params(policy)/1e6:.2f}M)", flush=True)
    return path


def run_cell(task, credit, placement, iters, seed=0):
    """One Fig. 2 cell. placement None = the bayes (no-blind-spot) baseline."""
    import grpo
    from grpo import GRPOConfig
    tag = f"{'rec' if task == 'designed_r1' else 'norec'}__{credit}__{placement or 'bayes'}__s{seed}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        print(f"skip {tag} (exists)", flush=True)
        return
    ckpt = f"checkpoints/{task}/base_H{H}.pt"
    if placement is None:
        cfg = GRPOConfig(H=H, verifier="bayes", credit=credit, iters=iters, seed=seed, ckpt=ckpt)
    else:
        cfg = GRPOConfig(H=H, verifier="blind_spot_pos", placement=placement, rate=E,
                         credit=credit, iters=iters, seed=seed, ckpt=ckpt)
    print(f"=== {tag}: {cfg.verifier} {placement or ''} e={E if placement else 0} {credit} {iters}it ===", flush=True)
    hist, _ = grpo.run(cfg, verbose=True)
    os.makedirs(OUT, exist_ok=True)
    np.savez(out, **hist)
    print(f"SAVED {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["norec", "rec"], default="norec")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--iters_norec", type=int, default=1500)
    ap.add_argument("--iters_rec", type=int, default=2500)
    args = ap.parse_args()
    if args.plot:
        plot(); return
    os.makedirs(OUT, exist_ok=True)
    if args.phase == "norec":
        ensure_base("designed")
        run_cell("designed", "per_step", None, args.iters_norec)          # shared baseline
        for pl in PLACEMENTS:
            run_cell("designed", "per_step", pl, args.iters_norec)        # panel (a)
        for pl in PLACEMENTS:
            run_cell("designed", "end_only", pl, args.iters_norec)        # panel (c)
    else:
        ensure_base("designed_r1")
        run_cell("designed_r1", "per_step", None, args.iters_rec)
        for pl in PLACEMENTS:
            run_cell("designed_r1", "per_step", pl, args.iters_rec)       # panel (b)
        for pl in PLACEMENTS:
            run_cell("designed_r1", "end_only", pl, args.iters_rec)       # panel (d)
    print("PHASE DONE", flush=True)


def plot():
    import glob
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    def load(tag):
        fs = glob.glob(f"{OUT}/{tag}__s0.npz")
        return dict(np.load(fs[0])) if fs else None
    col = {"early4": "C1", "scat4": "C2", "late4": "C0"}
    panels = [("norec", "per_step", "(a) per-step, no recovery"), ("rec", "per_step", "(b) per-step, recovery=1"),
              ("norec", "end_only", "(c) end-only, no recovery"), ("rec", "end_only", "(d) end-only, recovery=1")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (rec, credit, title) in zip(axes.ravel(), panels):
        b = load(f"{rec}__per_step__bayes")
        if b is not None:
            ax.plot(b["iter"], b["success"], color="0.5", lw=2.5, label="no blind spot")
        for pl in PLACEMENTS:
            d = load(f"{rec}__{credit}__{pl}")
            if d is not None:
                ax.plot(d["iter"], d["success"], color=col[pl], lw=1.8, label=pl)
        ax.set_title(title, fontsize=11); ax.set_xlabel("GRPO iteration"); ax.set_ylabel("truth success")
        ax.set_ylim(0, 1.0); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.suptitle("Figure 2 on the transformer (H=16, blind_spot_pos e=0.7): placement x credit x recovery", fontsize=12)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig2.png", dpi=140)
    print(f"wrote {OUT}/fig2.png")


if __name__ == "__main__":
    main()
