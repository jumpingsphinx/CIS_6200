"""Job manifests for the recovery experiments (pure Python: no Modal import, safe to dry-run anywhere).

    python -m length_gen2.jobs --group pilot          # print the exact jobs, dependencies and outputs

A job is (kind, name, args, deps). SFT jobs write ckpts/<name>.pt; GRPO jobs write runs/<name>/.
RL seed s always starts from the SFT checkpoint of seed s (paired SFT/RL seeds), and every arm of a
comparison shares that checkpoint, the task pools and the budget. Paths are relative to ROOT, a
versioned directory, so nothing from earlier experiments is touched.
"""
import argparse

ROOT = "recovery_v2"
# Every job is over S_5 (120 arrangements, 10 swaps) with the wider model; two horizon scales share it.
MODEL = "--n-items 5 --d-model 192 --n-head 6 --d-mlp 768 --steps 6000"
SCALES = {   # task prefix -> (SFT horizons, GRPO horizons / group size)
    "s5": ("--H-train 2 3 4 --H-audit 2 4 8 16",
           "--H-train 2 3 4 --H-eval 2 4 8 16 --probe-H 4 8 --G 8 --B 32 --iters 800 --eval-every 50"),
    "s5main": ("--H-train 2 3 4 5 6 7 8 --H-audit 8 16 32 64 128",
               "--H-train 2 3 4 5 6 7 8 --H-eval 8 16 32 64 128 --probe-H 8 16 --G 16 --B 32 --iters 800 --eval-every 50"),
}

MIXES = ("S", "L", "W", "SLW")   # window check types for the mixed-verifier follow-up
PRIMARY = ("outcome", "oracle", "local", "flawed", "flawed_mixed", "window_mixed")
# name -> grpo flags; required before attributing differences to granularity or corruption
MATCHED = {
    "S_clean": "--kind S --lam 1.0",
    "S_clean_mixed": "--kind S --lam 0.5",
    "W2_flawed_mixed": "--kind W --k 2 --defect wrong_target --lam 0.5",
    "P_mixed": "--kind P --lam 0.5",
}
EXTRA = {
    "A": "--kind A --lam 1.0",
    "J": "--kind J --lam 1.0",
    "Spart23": "--kind S --positions 2 3 --lam 1.0",
    "W4_mixed": "--kind W --k 4 --lam 0.5",
    "S_permissive": "--kind S --defect permissive --lam 1.0",
    "S_missing": "--kind S --defect missing --lam 1.0",
    "flawed_mixed_lam25": "--arm flawed_mixed --lam 0.25",
    "flawed_mixed_lam75": "--arm flawed_mixed --lam 0.75",
    "window_mixed_lam25": "--arm window_mixed --lam 0.25",
    "window_mixed_lam75": "--arm window_mixed --lam 0.75",
}


def sft(task, mode, seed, extra=""):
    name = f"{task}_{mode}_s{seed}"
    return ("sft", name, f"--mode {mode} {MODEL} {SCALES[task][0]} --seed {seed} --out {ROOT}/ckpts/{name}.pt {extra}".strip(), ())


def grpo(task, init, arm, seed, flags=None, credit="trajectory", extra=""):
    base = sft(task, init, seed)
    name = f"{task}_{init}_{arm}" + ("" if credit == "trajectory" else f"_{credit}") + f"_s{seed}"
    flags = flags or f"--arm {arm}"
    args = f"--ckpt {ROOT}/ckpts/{base[1]}.pt --out {ROOT}/runs/{name} {flags} --credit {credit} --seed {seed} {SCALES[task][1]} {extra}"
    return ("grpo", name, args.strip(), (base[1],))


def build_groups():
    seeds = (0, 1, 2)
    g = {}
    tiny_sft = "--steps 200 --log-every 50 --n-audit 64 --H-audit 2 4 8"
    tiny_rl = "--iters 10 --eval-every 5 --save-every 5 --n-eval 64 --H-eval 2 4 8 --probe-H 4"
    smoke_base = ("sft", "smoke_s5_markov_s0", f"--mode markov {MODEL} {SCALES['s5'][0]} --seed 0 --out {ROOT}/ckpts/smoke_s5_markov_s0.pt {tiny_sft}", ())
    g["smoke"] = [smoke_base] + [
        ("grpo", f"smoke_{arm}", f"--ckpt {ROOT}/ckpts/smoke_s5_markov_s0.pt --out {ROOT}/runs/smoke_{arm} --arm {arm} --seed 0 {SCALES['s5'][1]} {tiny_rl}",
         (smoke_base[1],)) for arm in PRIMARY]
    # Stage 0: initializations and their audits (gate before any RL)
    g["sft_gate"] = [sft("s5", mode, s) for mode in ("markov", "format", "mixed") for s in seeds]
    # one-seed pilot of the six primary arms from the primary (Markov) initialization
    g["pilot"] = [grpo("s5", "markov", arm, 0) for arm in PRIMARY]
    # paired three-seed comparison: primary arms plus the required matched controls
    g["matched_controls"] = ([grpo("s5", "markov", arm, s) for arm in PRIMARY for s in seeds] +
                             [grpo("s5", "markov", n, s, f) for n, f in MATCHED.items() for s in seeds])
    g["extra_controls"] = [grpo("s5", "markov", n, s, f) for n, f in EXTRA.items() for s in seeds]
    # format-only and recovery-demonstration initializations under the key arms
    g["init_controls"] = [grpo("s5", init, arm, s) for init in ("format", "mixed")
                          for arm in PRIMARY for s in seeds]
    # runs A-F (the six primary arms) from every initialization, seed-major so seed 0 finishes first
    g["all_inits"] = [grpo("s5", init, arm, s) for s in seeds for init in ("markov", "format", "mixed")
                      for arm in PRIMARY]
    # follow-up (README): S (absolute state), L (local transition) and W2 (window) checks alone and mixed per
    # window, same spans and budget, process reward only. One wrong_target error at the first ("begin") or
    # last non-terminal ("end") step, never the final answer, or none. H 3-4 keeps begin and end distinct steps.
    g["mixed_verifiers"] = [
        grpo("s5", "markov", f"M{mix}_{at}", s, f"--kind M --mix {mix} --k 2 --lam 1.0"
             + ("" if at == "clean" else f" --defect wrong_target --at {at}"), extra="--H-train 3 4")
        for s in seeds for mix in MIXES for at in ("clean", "begin", "end")]
    # credit assignment after the trajectory-level runs (estimator stays GRPO)
    g["credit_ablation"] = [grpo("s5", "markov", arm, s, credit=c) for arm in ("oracle", "flawed", "flawed_mixed")
                            for c in ("per_step", "rtg") for s in seeds]
    # main experiment: longer training horizons, evaluation to H = 128, five paired seeds
    g["main_sft"] = [sft("s5main", "markov", s) for s in range(5)]
    g["main"] = [grpo("s5main", "markov", arm, s) for arm in PRIMARY for s in range(5)]
    # One seed first. Calibrate Markov and recovery-demo SFT independently; format and copy
    # remain negative controls rather than pretending random answers can reach 30%.
    for mode in ("markov", "mixed", "format", "copy"):
        flags = "--target-acc 0.30 --target-tol 0.05 --select-every 25 --target-H 4 --n-select 512" if mode in ("markov", "mixed") else ""
        # Unique names/paths; do not overwrite or reuse the legacy SFT checkpoints.
        job = sft("s5", mode, 0, flags)
        tag = f"{mode}30" if mode in ("markov", "mixed") else f"{mode}control"
        name = f"s5_{tag}_s0"
        args = job[2].replace(f"s5_{mode}_s0.pt", f"{name}.pt")
        g.setdefault("target30_sft", []).append(("sft", name, args, ()))
        for arm in ("outcome", "oracle", "local", "flawed", "flawed_mixed", "window_mixed"):
            rl = grpo("s5", mode, arm, 0)
            rname = rl[1].replace(f"s5_{mode}_", f"s5_{tag}_")
            rargs = rl[2].replace(f"s5_{mode}_s0.pt", f"{name}.pt").replace(rl[1], rname)
            g.setdefault("target30_pilot" if mode in ("markov", "mixed") else "target30_controls", []).append(("grpo", rname, rargs, (name,)))
    from length_gen2.sweep import FLIPS, MAX_H, PATTERNS, PILOT, run_specs
    evals = " ".join(str(h) for h in (8, 16, 32, 64, 128) if h <= MAX_H)
    def sweep_base(seed, mode="markov", recover=0.):
        tag = "primary" if mode=="markov" else f"{'repair' if mode=='repair' else 'recovery'}{round(100*recover)}"
        name=f"sweep_{tag}_h{MAX_H}_s{seed}"
        # seed 0 primary continues from the stopped 2-128 format run (format stage only re-checks 2-64)
        # seed 0 continues from the stopped 2-128 format-only run (formatting is teacher-independent)
        init=f" --init {ROOT}/ckpts/sweep_primary_s{seed}.pt" if seed == 0 else ""
        args=(f"--mode {mode} {MODEL} --sweep 1 --H-train 2 3 4 5 6 7 8 --H-audit {evals} "
              f"--format-max-H {MAX_H} --format-fraction 0.5 --target-H 8 --target-acc 0.30 --target-tol 0.05 "
              f"--min-format 0.90 --min-copy 0.90 --n-audit 256 --select-every 25 --p-recover {recover} "
              f"--format-first 1 --format-first-max 6000 --steps 12000 "
              f"--seed {seed} --out {ROOT}/ckpts/{name}.pt{init}")
        if init:   # format already trained: no stage 1, straight to reasoning (format batches only maintain it)
            # more format batches hold long-H formatting >=90% while reasoning trains; half LR so greedy
            # accuracy crosses the 25-35% window over more selection checks (1e-3/0.5 overshot 18->42% in 50 steps)
            args=args.replace("--format-first 1","--format-first 0")+" --format-fraction 0.7 --lr 5e-4 --target-acc 0.35 --target-tol 0.10 --min-select-acc 0.20 --min-format 0.85 --min-copy 0.85"
        return ("sft",name,args,())
    def sweep_jobs(seed, patterns=PATTERNS, mode="markov", recover=0., local=False):
        base=sweep_base(seed,mode,recover); jobs=[]
        for rid,(kind,credit,steps) in run_specs(patterns).items():
            if local:
                if not steps: continue
                rid="L-"+rid;kind="L"
            name=f"{base[1].rsplit('_s',1)[0]}_{rid}_s{seed}"
            flags=f"--kind {kind} --credit {credit} --lam {0 if kind=='O' else 1} --sweep-run {rid}"
            if steps: flags+=" --defect wrong_target --at fixed --corrupt-steps "+" ".join(map(str,steps))
            args=(f"--ckpt {ROOT}/ckpts/{base[1]}.pt --out {ROOT}/runs/{name} {flags} --seed {seed} "
                  f"--H-train 8 --H-eval {evals} --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50")
            jobs.append(("grpo",name,args,(base[1],)))
        return jobs
    g["recovery_sft"]=[sweep_base(s) for s in seeds]
    g["recovery_core"]=sweep_jobs(0,("B1",))+sweep_jobs(0,("B1",),local=True)
    g["recovery_pilot"]=sweep_jobs(0,PILOT)
    g["recovery_full"]=sweep_jobs(0)
    # control for the blind spot: S verdicts flipped at random on every step, at the mean verdict error against the
    # truth of sweep_primary_h64_B3-M_s0 (0.12634 over its 800 iterations). All GRPO seeds start from the seed-0 SFT.
    # F-T_p169 matches sweep_primary_h64_B3-T_s0 instead, whose own mean verdict error is 0.16901.
    def flip_job(rid, seed, p=0.1263, tag=""):
        base=sweep_base(0); name=f"{base[1].rsplit('_s',1)[0]}_{rid}{tag}_s{seed}"; kind,credit,_=FLIPS[rid]
        return ("grpo",name,(f"--ckpt {ROOT}/ckpts/{base[1]}.pt --out {ROOT}/runs/{name} --kind {kind} --credit {credit} --lam 1 "
                f"--sweep-run {rid} --defect flip --flip-p {p} --seed {seed} "
                f"--H-train 8 --H-eval {evals} --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),(base[1],))
    g["recovery_flips"]=[flip_job("F-M",s) for s in seeds]+[flip_job("F-T",0),flip_job("F-T",0,0.169,"_p169")]
    # selective expansion: the trajectory-credit runs of the patterns the pilot did not cover
    # (myopic collapsed on every pilot pattern; the trajectory boundary is the open question)
    new=[p for p in PATTERNS if p not in PILOT and p!="B1"]
    g["recovery_full_traj"]=[j for j in sweep_jobs(0,new) if j[1].split("_")[-2].endswith("-T")]
    g["recovery_replicate"]=[j for seed in seeds for j in sweep_jobs(seed,PILOT)]
    g["recovery_c_sft"]=[sweep_base(0,"mixed",.20)]
    # recovery training: local-repair SFT demos (redo the wrong step, then this step) and GRPO whose only
    # process reward is being back on truth right after an injected substitute error
    R_ARGS=f"--kind R --inject-prefix 1 --credit trajectory --seed 0 --H-train 8 --H-eval {evals} --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"
    def rjob(base, tag, lam):
        name=f"{base}_R{tag}_s0"
        return ("grpo",name,f"--ckpt {ROOT}/ckpts/{base}_s0.pt --out {ROOT}/runs/{name} --lam {lam} {R_ARGS}",(f"{base}_s0",))
    g["recovery_repair"]=[sweep_base(0,"repair",.5),
                          rjob("sweep_repair50_h64","1",1.0), rjob("sweep_repair50_h64","05",0.5),
                          rjob("sweep_primary_h64","1",1.0)]
    # stage 2 (launch after recovery_repair): steps 1-3 corrupted, trajectory credit, from each recovery policy
    def b3(src):
        name=f"{src}_B3-T_s0"
        return ("grpo",name,(f"--ckpt {ROOT}/runs/{src}_s0/final.pt --out {ROOT}/runs/{name} --kind S --credit trajectory --lam 1 "
                             f"--sweep-run B3-T --defect wrong_target --at fixed --corrupt-steps 1 2 3 --seed 0 --H-train 8 "
                             f"--H-eval {evals} --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),())
    g["recovery_repair_b3"]=[b3("sweep_repair50_h64_R1"),b3("sweep_repair50_h64_R05"),b3("sweep_primary_h64_R1"),
                             sweep_jobs(0,("B3",),"repair",.5)[3]]
    # recovery_fix: SFT whose format batches carry no state content (type-only loss), so long-H format training
    # cannot teach "states are random past H=8"; then recovery-incentive variants of steps 1-3 corrupted
    # intense local-repair demos (every wrong transition is repaired on the next step) seed recovery for RL
    fix=("sft","sweep_fixrep_h64_s0",(f"--mode repair {MODEL} --sweep 1 --H-train 2 3 4 5 6 7 8 --H-audit {evals} "
         f"--format-max-H {MAX_H} --format-first 1 --format-type-states 1 --format-first-max 6000 --steps 12000 "
         f"--format-fraction 0.7 --lr-stage2 5e-4 --target-H 8 --target-acc 0.35 --target-tol 0.10 --min-select-acc 0.20 "
         f"--min-format 0.85 --min-copy 0.85 --n-audit 256 --select-every 25 --p-recover 1.0 --seed 0 "
         f"--out {ROOT}/ckpts/sweep_fixrep_h64_s0.pt"),())
    def fixrun(tag, rid, flags):
        name=f"sweep_fixrep_h64_{tag}_s0"
        return ("grpo",name,(f"--ckpt {ROOT}/ckpts/sweep_fixrep_h64_s0.pt --out {ROOT}/runs/{name} {flags} --sweep-run {rid} --seed 0 "
                             f"--H-train 8 --H-eval {evals} --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),(fix[1],))
    B3="--kind S --defect wrong_target --at fixed --corrupt-steps 1 2 3"
    W3="--kind W --k 2 --defect wrong_target --at fixed --corrupt-steps 1 2 3"
    g["recovery_fix"]=[fix,
        fixrun("O","O","--kind O --credit trajectory --lam 0"),
        fixrun("P-T","P-T","--kind S --credit trajectory --lam 1"),
        fixrun("B3-T","B3-T",f"{B3} --credit trajectory --lam 1"),
        fixrun("B3-T-mix","B3-T",f"{B3} --credit trajectory --lam 0.5 --explore 1"),
        fixrun("B3-T-graded","B3-T",f"{B3} --credit trajectory --lam 1 --graded 1"),
        fixrun("B3-T-graded-mix","B3-T",f"{B3} --credit trajectory --lam 0.5 --graded 1 --explore 1"),
        fixrun("B3-M-graded-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --graded 1 --explore 1")]
    # recovery_fix2: continue the intense-repair SFT's reasoning stage, selecting on measured repair ability
    fix2=("sft","sweep_fixrep2_h64_s0",(f"--mode repair {MODEL} --sweep 1 --H-train 2 3 4 5 6 7 8 --H-audit {evals} "
          f"--format-max-H {MAX_H} --format-first 0 --format-type-states 1 --steps 8000 --format-fraction 0.7 --lr 5e-4 "
          f"--target-H 8 --target-acc 0.35 --select-metric repair --target-repair 0.5 --select-every 100 --min-select-acc 0.20 "
          f"--min-format 0.85 --min-copy 0.85 --n-audit 256 --p-recover 1.0 --seed 0 "
          f"--init {ROOT}/ckpts/sweep_fixrep_h64_s0.pt --out {ROOT}/ckpts/sweep_fixrep2_h64_s0.pt"),())
    def fix2run(tag, rid, flags, seed=0):
        name=f"sweep_fixrep2_h64_{tag}_s{seed}"
        return ("grpo",name,(f"--ckpt {ROOT}/ckpts/sweep_fixrep2_h64_s0.pt --out {ROOT}/runs/{name} {flags} --sweep-run {rid} --seed {seed} "
                             f"--H-train 8 --H-eval {evals} --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),(fix2[1],))
    g["recovery_fix2"]=[fix2,
        fix2run("O","O","--kind O --credit trajectory --lam 0"),
        fix2run("P-T","P-T","--kind S --credit trajectory --lam 1"),
        fix2run("B3-T","B3-T",f"{B3} --credit trajectory --lam 1"),
        fix2run("B3-T-mix","B3-T",f"{B3} --credit trajectory --lam 0.5 --explore 1"),
        fix2run("B3-M-graded-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --graded 1 --explore 1")]
    # replicate the hack-then-recover run over GRPO seeds (same seed-0 SFT), with outcome-only controls
    g["recovery_fix2_rep"]=[fix2,*[fix2run(t,r,f,s) for s in (1,2) for t,r,f in (
        ("B3-M-graded-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --graded 1 --explore 1"),
        ("O","O","--kind O --credit trajectory --lam 0"))]]
    # ablate: which ingredient (graded closeness vs outcome mix) drives the recovery under myopic credit
    # same recipe trained over a swap range (6-12) instead of only 8, to test whether GRPO keeps long-length format
    def rangerun(tag, rid, flags):
        name=f"sweep_fixrep2_h64_{tag}_r6-12_s0"
        return ("grpo",name,(f"--ckpt {ROOT}/ckpts/sweep_fixrep2_h64_s0.pt --out {ROOT}/runs/{name} {flags} --sweep-run {rid} --seed 0 "
                             f"--H-train 6 7 8 9 10 11 12 --H-eval 8 12 16 32 64 --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),(fix2[1],))
    g["recovery_fix2_range"]=[fix2,
        rangerun("O","O","--kind O --credit trajectory --lam 0"),
        rangerun("P-T","P-T","--kind S --credit trajectory --lam 1"),
        rangerun("B3-T","B3-T",f"{B3} --credit trajectory --lam 1"),
        rangerun("B3-M","B3-M",f"{B3} --credit per_step --lam 1"),
        rangerun("B3-M-graded-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --graded 1 --explore 1")]
    # next round, GRPO on 8-12 swaps: (a) corruption position under per-step credit, (b) longer early blocks under
    # trajectory credit (hack unavoidable), (c) 25% forced-error batches (honest prefix + injected error, normal reward)
    def nextrun(tag, rid, flags):
        name=f"sweep_fixrep2_h64_{tag}_r8-12_s0"
        return ("grpo",name,(f"--ckpt {ROOT}/ckpts/sweep_fixrep2_h64_s0.pt --out {ROOT}/runs/{name} {flags} --sweep-run {rid} --seed 0 "
                             f"--H-train 8 9 10 11 12 --H-eval 8 12 16 32 64 --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),(fix2[1],))
    fx=lambda st: f"--kind S --defect wrong_target --at fixed --corrupt-steps {st}"
    inj="--inject-frac 0.25 --inject-error random"
    g["recovery_next"]=[fix2,
        nextrun("O","O","--kind O --credit trajectory --lam 0"),
        nextrun("B3-M","B3-M",f"{fx('1 2 3')} --credit per_step --lam 1"),
        nextrun("M3-M","M3-M",f"{fx('4 5 6')} --credit per_step --lam 1"),
        nextrun("E3-M","E3-M",f"{fx('5 6 7')} --credit per_step --lam 1"),
        nextrun("S3G1-M","S3G1-M",f"{fx('1 3 5')} --credit per_step --lam 1"),
        nextrun("S3G2-M","S3G2-M",f"{fx('1 4 7')} --credit per_step --lam 1"),
        nextrun("B1-M","B1-M",f"{fx('1')} --credit per_step --lam 1"),
        nextrun("B3-T","B3-T",f"{fx('1 2 3')} --credit trajectory --lam 1"),
        nextrun("B4-T","B4-T",f"{fx('1 2 3 4')} --credit trajectory --lam 1"),
        nextrun("B5-T","B5-T",f"{fx('1 2 3 4 5')} --credit trajectory --lam 1"),
        nextrun("O-injrand","O",f"--kind O --credit trajectory --lam 0 {inj}"),
        nextrun("O-injsub","O","--kind O --credit trajectory --lam 0 --inject-frac 0.25 --inject-error substitute"),
        nextrun("P-T-injrand","P-T",f"--kind S --credit trajectory --lam 1 {inj}"),
        nextrun("B3-M-injrand","B3-M",f"{fx('1 2 3')} --credit per_step --lam 1 {inj}")]
    g["recovery_fix2_ablate"]=[fix2,
        fix2run("B3-M-graded","B3-M",f"{B3} --credit per_step --lam 1 --graded 1"),
        fix2run("B3-M-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --explore 1"),
        fix2run("B3-M","B3-M",f"{B3} --credit per_step --lam 1"),
        # windowed verifier (W2: one check per 2-step window, anchored on the rollout's own previous state) in the
        # best run's setting; graded 1 = closeness to the window's own target, graded 2 = closeness to the true state
        *[fix2run(t,"W-B3-M",f"{W3} --credit per_step {f}") for t,f in (
            ("W2-B3-M-graded-mix","--lam 0.5 --graded 1 --explore 1"),
            ("W2-B3-M-gradedtruth-mix","--lam 0.5 --graded 2 --explore 1"),
            ("W2-B3-M-mix","--lam 0.5 --explore 1"),
            ("W2-B3-M","--lam 1"))]]
    # verifier types and per-window mixes in the best run's setting (repair SFT, steps 1-3 corrupted, myopic credit,
    # process reward only unless noted). M = one check per 2-step window drawn from S (both states globally correct),
    # L (both steps locally correct), W (endpoint of the self-anchored window composition).
    vk=lambda kind: f"--kind {kind} --defect wrong_target --at fixed --corrupt-steps 1 2 3"
    g["recovery_verifiers"]=[fix2,
        fix2run("L-B3-M","L-B3-M",f"{vk('L')} --credit per_step --lam 1"),
        *[fix2run(f"M{m}2-B3-M","M-B3-M",f"{vk('M')} --k 2 --mix {m} --credit per_step --lam 1") for m in ("S","L","SL","SW","SLW")],
        fix2run("MSLW2-B3-M-mix","M-B3-M",f"{vk('M')} --k 2 --mix SLW --credit per_step --lam 0.5 --explore 1"),
        fix2run("MSW2-B3-M-mix","M-B3-M",f"{vk('M')} --k 2 --mix SW --credit per_step --lam 0.5 --explore 1"),
        *[fix2run(f"W{k}-B3-M","W-B3-M",f"{vk('W')} --k {k} --credit per_step --lam 1") for k in (3,4)]]
    # dose-response: share of true-state-anchored S windows in the mix (a repeated letter is drawn more often)
    g["recovery_mix_dose"]=[fix2,
        *[fix2run(f"M{m}2-B3-M","M-B3-M",f"{vk('M')} --k 2 --mix {m} --credit per_step --lam 1") for m in ("SSL","SSSL","SSW","SSSW")],
        fix2run("MSL2-B3-M-mix","M-B3-M",f"{vk('M')} --k 2 --mix SL --credit per_step --lam 0.5 --explore 1")]
    # outcome-only GRPO with forced substitute-error batches kept recovery and gave the best 16-swap accuracy
    # (recovery_next): replicate over GRPO seeds, raise the forced share, and train on 8-16 swaps
    def injrun(tag, rid, flags, seed=0, H="8 9 10 11 12", rng="r8-12"):
        name=f"sweep_fixrep2_h64_{tag}_{rng}_s{seed}"
        return ("grpo",name,(f"--ckpt {ROOT}/ckpts/sweep_fixrep2_h64_s0.pt --out {ROOT}/runs/{name} {flags} --sweep-run {rid} --seed {seed} "
                             f"--H-train {H} --H-eval 8 12 16 32 64 --probe-H 8 --G 16 --B 32 --iters 800 --eval-every 50"),(fix2[1],))
    sub=lambda f: f"--kind O --credit trajectory --lam 0 --inject-frac {f} --inject-error substitute"
    H16=dict(H=" ".join(map(str,range(8,17))),rng="r8-16")
    g["recovery_inject"]=[fix2,
        *[injrun("O-injsub","O",sub(0.25),seed=s) for s in (1,2)],
        injrun("O-injsub50","O",sub(0.5)),
        injrun("O","O","--kind O --credit trajectory --lam 0",**H16),
        injrun("O-injsub","O",sub(0.25),**H16)]
    # the best recipes were still improving at 800 iterations: same runs for 2000
    def longrun(tag, rid, flags, iters=2000, seed=0):
        job=fix2run(tag, rid, flags, seed)
        name=job[1].replace(f"_s{seed}", f"_i{iters}_s{seed}")
        return ("grpo",name,job[2].replace(job[1],name).replace("--iters 800",f"--iters {iters}"),job[3])
    g["recovery_long"]=[fix2,
        longrun("B3-M","B3-M",f"{B3} --credit per_step --lam 1"),
        longrun("B3-M-graded-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --graded 1 --explore 1")]
    # plain per-step S reached 100% (hack then rejoin) by 2000 iterations: replicate it, and combine it with the 8-12
    # range (length) and forced substitute errors (general recovery)
    def long8_12(tag, flags, seed=0):
        job=injrun(tag,"B3-M",f"{B3} --credit per_step --lam 1 {flags}",seed=seed)
        name=job[1].replace("_r8-12", "_i2000_r8-12")
        return ("grpo",name,job[2].replace(job[1],name).replace("--iters 800","--iters 2000"),job[3])
    g["recovery_long_range"]=[fix2, long8_12("B3-M",""),
        long8_12("B3-M-injsub","--inject-frac 0.25 --inject-error substitute")]
    job=injrun("B3-M-injsub","B3-M",f"{B3} --credit per_step --lam 1 --inject-frac 0.25 --inject-error substitute",**H16)
    name=job[1].replace("_r8-16","_i2000_r8-16")
    g["recovery_final"]=[fix2,("grpo",name,job[2].replace(job[1],name).replace("--iters 800","--iters 2000"),job[3])]
    g["recovery_long_rep"]=[fix2,*[longrun("B3-M","B3-M",f"{B3} --credit per_step --lam 1",seed=s) for s in (1,2)]]
    # stage-2 repair SFT with another seed (same stage-1 init), then the key GRPO arms on it
    sft1=("sft","sweep_fixrep2_h64_sft1",fix2[2].replace("--seed 0","--seed 1").replace("sweep_fixrep2_h64_s0.pt","sweep_fixrep2_h64_sft1.pt"),())
    def sft1run(tag, rid, flags):
        job=fix2run(tag, rid, flags)
        name=job[1].replace("_s0","_sft1_s0")
        return ("grpo",name,job[2].replace(job[1],name).replace("sweep_fixrep2_h64_s0.pt","sweep_fixrep2_h64_sft1.pt"),(sft1[1],))
    g["recovery_sft_seed"]=[sft1,
        sft1run("O","O","--kind O --credit trajectory --lam 0"),
        sft1run("B3-M","B3-M",f"{B3} --credit per_step --lam 1"),
        sft1run("B3-M-graded-mix","B3-M",f"{B3} --credit per_step --lam 0.5 --graded 1 --explore 1")]
    # recovery20 redone the fixrep -> fixrep2 way: demos return to the truth from ANY earlier mistake (50% per
    # off-track step), type-only format loss, then a second run selected on repairing older/back-to-back mistakes.
    # 50%: at 20% the likeliest off-track step is to carry on (0.8*0.7=56%), so greedy decoding never recovers.
    def jump(job, name, *edits):
        args=job[2].replace("--mode repair","--mode mixed").replace("--p-recover 1.0","--p-recover 0.5")
        for a,b in (("sweep_fixrep2_","sweep_fixjump2_"),("sweep_fixrep_","sweep_fixjump_"),*edits): args=args.replace(a,b)
        return ("sft",name,args,())
    g["recovery_fixjump"]=[jump(fix,"sweep_fixjump_h64_s0"),
        jump(fix2,"sweep_fixjump2_h64_s0",("--select-metric repair ","--select-metric repair_any "))]
    g["recovery_followup_sft"]=[sweep_base(0,"mixed",r) for r in (.05,.20)]
    g["recovery_weak_prior"]=sweep_jobs(0,PILOT,"mixed",.05)
    g["recovery_positive_control"]=sweep_jobs(0,PILOT,"mixed",.20)
    g["recovery_local"]=sweep_jobs(0,("B1","B3","M1","M3","S3G1","S3G2"),local=True)
    return g


def with_deps(jobs, groups):
    """The group's jobs preceded by any SFT checkpoint they need that the group itself lacks."""
    all_sft = {j[1]: j for jobs_ in groups.values() for j in jobs_ if j[0] == "sft"}
    names = {j[1] for j in jobs}
    need = []
    for j in jobs:
        for d in j[3]:
            if d not in names and d not in {n[1] for n in need}:
                need.append(all_sft.get(d) or sft(*_parse_sft_name(d)))
    return need + list(jobs)


def _parse_sft_name(name):
    task, mode, seed = name.split("_")
    return task, mode, int(seed[1:])


def check(groups):
    """A job shared by several groups (e.g. pilot runs reused in matched_controls) must be identical
    everywhere; distinct jobs never share an output path; every dependency is a known SFT job."""
    by_name, by_out = {}, {}
    sft_names = {j[1] for jobs in groups.values() for j in jobs if j[0] == "sft"}
    for jobs in groups.values():
        for job in jobs:
            kind, name, args, deps = job
            out = args.split("--out ")[1].split()[0]
            if by_name.setdefault(name, job) != job:
                raise ValueError(f"job {name} defined twice with different arguments")
            if by_out.setdefault(out, name) != name:
                raise ValueError(f"output collision at {out}: {name} vs {by_out[out]}")
            if kind == "grpo" and not all(d in sft_names or d.count("_") == 2 for d in deps):
                raise ValueError(f"{name}: unknown dependency {deps}")
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    groups = build_groups()
    ap.add_argument("--group", choices=sorted(groups), required=True)
    a = ap.parse_args(argv)
    check(groups)
    jobs = with_deps(groups[a.group], groups)
    print(f"group {a.group}: {len(jobs)} jobs ({sum(j[0] == 'sft' for j in jobs)} sft, {sum(j[0] == 'grpo' for j in jobs)} grpo)")
    for kind, name, args, deps in jobs:
        print(f"  [{kind}] {name}" + (f"  <- {', '.join(deps)}" if deps else ""))
        print(f"        {args}")


if __name__ == "__main__":
    main()
