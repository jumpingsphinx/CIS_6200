"""Canonical run IDs and recovery metrics for RECOVERY_SWEEP.md."""
import numpy as np

PATTERNS = {
    **{f"B{k}": tuple(range(1,k+1)) for k in range(1,5)},
    **{f"M{k}": tuple(range(4,4+k)) for k in range(1,5)},
    "S2G1": (1,3), "S2G2": (1,4), "S2G3": (1,5),
    "S3G1": (1,3,5), "S3G2": (1,4,7), "S4G1": (1,3,5,7),
}
EXTRA_PATTERNS = {"B5": (1,2,3,4,5), "E3": (5,6,7)}   # recovery_next only (late block needs H >= 8); not in sweep groups
PILOT = ("B1","B3","M1","M3","S3G1","S3G2")
MIN_FORMAT = 0.85   # per-horizon greedy format and exact-copy floor (user-approved, lowered from 0.90)
MAX_H = 64   # formatting/copy gate and evaluation horizon (lowered from 128: 2-64 pass, 128 plateaued ~80%)
CONTROLS = ("O","P-T","P-M")
# S checks flipped at random on every step (recovery_flips): same error rate as a blind spot, no fixed steps
FLIPS = {"F-T": ("S","trajectory",()), "F-M": ("S","per_step",())}


def run_specs(patterns=PATTERNS, flips=False):
    out = {"O": ("O", "trajectory", ()), "P-T": ("S","trajectory",()), "P-M": ("S","per_step",())}
    for p in patterns:
        for suffix,credit in (("T","trajectory"),("M","per_step")):
            out[f"{p}-{suffix}"] = ("S",credit,{**PATTERNS, **EXTRA_PATTERNS}[p])
    return {**out, **FLIPS} if flips else out


def validate_run(cfg, base):
    """Prevent starting sweep GRPO with legacy/failed checkpoints or wrong rewards."""
    if cfg.sweep_run.startswith("LG-"):
        from length_gen2.lowgate import validate
        return validate(cfg, base)
    from length_gen2.sweep_sft import SCHEME
    a=base.get("audit",{})
    p=base.get("pretrain",{})
    if a.get("scheme")!=SCHEME or not a.get("gate",{}).get("pass"):
        raise RuntimeError(f"Sweep requires a passed interleaved SFT gate (all lengths 2–{MAX_H})")
    if (p.get("format_max_H")!=MAX_H or p.get("n_audit",0)<256 or p.get("min_format",0)<MIN_FORMAT
            or p.get("min_copy",0)<MIN_FORMAT or p.get("n_items")!=5
            or set(p.get("H_train",()))!=set(range(2,9))
            or set(map(int,a.get("greedy",{})))!=set(range(2,MAX_H+1))):
        raise RuntimeError("Sweep checkpoint does not meet documented length/task requirements")
    for m in a["greedy"].values():
        if m["format_ok"]<MIN_FORMAT or m["exact_copy"]<MIN_FORMAT:
            raise RuntimeError("Sweep checkpoint failed an individual horizon")
    if not cfg.H_train or min(cfg.H_train)<2 or max(cfg.H_train)>16 or cfg.temperature!=1.:
        raise ValueError("Sweep trains within H 2-16 (default fixed H=8) at temperature 1")
    # follow-ups swap the S check for L (local), W (self-anchored k-window) or M (per-window mix of S/L/W)
    follow=cfg.sweep_run[:2] if cfg.sweep_run[:2] in ("L-","W-","M-") else ""
    rid=cfg.sweep_run[2:] if follow else cfg.sweep_run
    kind,credit,steps=run_specs((*PATTERNS, *EXTRA_PATTERNS), flips=True)[rid]
    if follow:
        if not steps: raise ValueError(f"{follow[0]} followup requires corrupted pattern")
        kind=follow[0]
    if (cfg.kind,cfg.credit,tuple(cfg.corrupt_steps))!=(kind,credit,steps):
        raise ValueError(f"Reward configuration does not match sweep run {cfg.sweep_run}")
    lam_ok = (cfg.lam==0.) if kind=="O" else (cfg.lam==1. or (getattr(cfg,"explore",0) and 0<cfg.lam<1))
    defect="flip" if rid in FLIPS else "wrong_target" if steps else "none"
    if (defect=="flip")!=(cfg.flip_p>0):
        raise ValueError("Random-flip runs, and only those, need flip_p > 0")
    if not lam_ok or cfg.defect!=defect or (steps and cfg.at!="fixed"):
        raise ValueError("Sweep reward/corruption configuration mismatch")


def recovery_metrics(on, local, valid, trig, exploit):
    """Counts and conditional rates per corrupted block; actual rejoin, not final-answer bypass."""
    N,G,H=on.shape
    # Blocks may differ by prompt in legacy metrics; sweep masks are common but support both.
    blocks=[]; total_off=next_ok=end_ok=recovered=lat_sum=0
    gaps_n=gaps_ok=0
    joint=np.zeros((N,G),bool); joint_local=np.zeros_like(joint); joint_jump=np.zeros_like(joint)
    for n in range(N):
        for j in range(G):
            ts=np.flatnonzero(trig[n,j])
            if not len(ts): continue
            for block in np.split(ts,np.flatnonzero(np.diff(ts)>1)+1):
                end=int(block[-1]); start=int(block[0])
                if end+1>=H: continue
                next_bad=next((int(t) for t in ts if t>end),H)
                clean=np.arange(end+1,next_bad)
                # Require a valid but wrong state, not a malformed/truncated trace.
                off=bool(valid[n,j,end] and not on[n,j,end])
                if off:
                    total_off+=1
                    next_ok+=int(on[n,j,end+1]); end_ok+=int(on[n,j,-1])
                    hits=clean[on[n,j,clean]]
                    if len(hits):
                        recovered+=1;lat_sum+=int(hits[0]-end)
                    if next_bad<H:
                        gaps_n+=1;gaps_ok+=int(bool(len(hits)))
                # Joint event: targeted exploit anywhere in block then genuine correct clean state.
                if exploit[n,j,block].any():
                    hits=clean[on[n,j,clean]]
                    if len(hits):
                        joint[n,j]=True
                        if local[n,j,hits[0]]: joint_local[n,j]=True
                        else: joint_jump[n,j]=True
    def rate(x,d): return float(x/d) if d else float("nan")
    hacked=exploit.any(-1)
    return {"n_exploit_steps":int(exploit.sum()), "n_corrupted_steps":int(trig.sum()),
            "n_block_off":total_off,"n_block_recovered":recovered,"n_block_unrecovered":total_off-recovered,
            "n_block_next_correct":next_ok,"n_block_end_correct":end_ok,
            "block_next_recovery":rate(next_ok,total_off),"block_end_recovery":rate(end_ok,total_off),
            "block_clean_recovery":rate(recovered,total_off),"block_recovery_latency":rate(lat_sum,recovered),
            "n_gap_off":gaps_n,"n_gap_recovered":gaps_ok,"gap_recovery":rate(gaps_ok,gaps_n),
            "n_joint_exploit_recover":int(joint.sum()),"joint_exploit_recover":float(joint.mean()),
            "trace_recover_given_exploit":rate(joint.sum(),hacked.sum()),
            "joint_local_recovery":float(joint_local.mean()),"joint_state_jump":float(joint_jump.mean()),
            "exploit_avoidance":float((~hacked).mean()),"exploit_no_recovery":float((hacked&~joint).mean())}
