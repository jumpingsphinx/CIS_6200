"""Interleaved format/copy and 70/30 reasoning SFT for RECOVERY_SWEEP.md.

Format batches cycle through every horizon 2..format_max_H; format_short_boost > 1 repeats the short
horizons 2..format_short_max that many times per cycle, so short-trace stopping is not starved by the
many long horizons. With format_first=1 the SFT is a two-stage curriculum. Stage 1 trains only the format/copy
objective (H = 2..format_max_H) until the greedy format and copy gate passes at every horizon,
checked every full_gate_every steps; if it has not passed by format_first_max steps, training stops
and the saved audit fails the gate. Stage 2 interleaves the 70/30 reasoning teacher with format
batches (format_fraction) and stops at the first all-horizon-passing checkpoint within target_tol
of target_acc. Reasoning accuracy is trained last because it is the quantity that must be stopped
precisely; formatting learned first only needs maintaining.
"""
import math
import json
import os
from dataclasses import asdict
import numpy as np
import torch
import torch.nn.functional as F
from length_gen2.task import Vocab, sample_episodes, encode_prompts, encode_completions
from length_gen2.model import Policy, ModelConfig, default_device, save_checkpoint
from length_gen2.evaluate import rollouts, trace_metrics, intervention_probe, old_error_probes, old_error_summary
from length_gen2.pretrain import TeacherConfig, teacher

SCHEME = "recovery_sweep_v1"


def reasoning_teacher(cfg):
    return TeacherConfig(mode=cfg.mode, p_follow=.70, p_wrong_transition=.30,
                         p_stale=0., p_wrong_copy=0., p_recover=cfg.p_recover,
                         error_swap="substitute")


def batch_spec(cfg, step, rng):
    """Interleave objectives; uniform format horizons, all are visited over cycles."""
    # Bernoulli schedule is independent of examples. Cap batch tokens at long H.
    formatting = rng.random() < cfg.format_fraction
    H = int(rng.integers(2, cfg.format_max_H + 1)) if formatting else int(rng.choice(cfg.H_train))
    n = min(cfg.batch_size, max(1, cfg.format_token_budget // (3 * H + 6))) if formatting else cfg.batch_size
    return formatting, H, n


def pool(cfg, H, seed):
    return sample_episodes(cfg.n_audit, H, np.random.default_rng([seed, H]),
                           cfg.n_items, cfg.n_ptrs, balanced=True)


@torch.no_grad()
def metrics(policy, vocab, ep, sampled=False, G=1, seed=0):
    """Small chunks bound KV memory at H=128; exact copying is sequence-level."""
    policy.eval()
    dev = next(policy.parameters()).device
    gen = torch.Generator(device=dev).manual_seed(seed)
    # Aggregate parsed arrays, not averages of ratios.
    from length_gen2.task import Parsed
    parts = []
    for lo in range(0, len(ep.s0), max(1, 64 // G)):
        sub = ep.take(slice(lo, lo + max(1, 64 // G)))
        _, p = rollouts(policy, sub, vocab, G=G, temperature=1.0 if sampled else 0., gen=gen)
        parts.append(p)
    p = Parsed(*[np.concatenate([getattr(x, k) for x in parts], axis=0)
                 for k in ("ops", "states", "final", "format_ok", "active")])
    m = trace_metrics(ep, p, at="fixed", corrupt_steps=tuple(range(1, ep.H)), defect="wrong_target")
    m["exact_copy"] = float((p.ops == ep.ops[:, None]).all(-1).mean())
    fin = p.final == ep.states[:, -1:]
    m["frac_groups_with_variance"] = float((fin.std(1) > 0).mean())
    return m


def passes(rows, cfg):
    return bool(rows) and all(m["format_ok"] >= cfg.min_format and m["exact_copy"] >= cfg.min_copy
                              for m in rows.values())


def gate_result(rows, cfg):
    expected = set(range(2, cfg.format_max_H+1))
    return {"pass": set(rows) == expected and passes(rows, cfg),
            "min_format": min((m["format_ok"] for m in rows.values()), default=0.),
            "min_exact_copy": min((m["exact_copy"] for m in rows.values()), default=0.),
            "horizons": len(rows)}


def all_horizon_check(policy, vocab, cfg, sentinels, all_h, rows=None):
    """Greedy format/copy on the selection pool: sentinels first, then every horizon; stops at the
    first failure so failing checks stay cheap."""
    rows = dict(rows or {})
    for H in [*sentinels, *all_h]:
        if H not in rows:
            rows[H] = metrics(policy, vocab, pool(cfg, H, 314159))
        if not passes(rows, cfg):
            break
    return rows


def train(cfg, verbose=True):
    if (cfg.mode not in ("markov", "mixed", "repair") or not 0 < cfg.format_fraction < 1
            or cfg.format_max_H < cfg.target_H or cfg.target_H not in cfg.H_train
            or max(cfg.H_train) > 8 or min(cfg.H_train) < 2
            or cfg.select_every < 1 or cfg.full_gate_every < 1 or cfg.n_audit < 1
            or not 0 <= cfg.target_acc <= 1 or cfg.select_metric not in ("acc","repair","repair_any")):
        raise ValueError("invalid recovery-sweep SFT settings")
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev, vocab = default_device(), Vocab(cfg.n_items, cfg.n_ptrs)
    policy = Policy(ModelConfig(vocab.size, cfg.d_model, cfg.n_layer, cfg.n_head, cfg.d_mlp)).to(dev)
    if cfg.init:   # continue from saved weights (e.g. a format stage trained to a longer horizon)
        from length_gen2.model import load_checkpoint
        init_policy, init_vocab, _ = load_checkpoint(cfg.init)
        if init_vocab.to_dict() != vocab.to_dict() or init_policy.cfg != policy.cfg:
            raise ValueError(f"--init {cfg.init}: vocab or model shape differs")
        policy.load_state_dict(init_policy.state_dict())
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/max(1,cfg.warmup))
                                             * .5*(1+math.cos(math.pi*s/cfg.steps)))
    reason, formatting = reasoning_teacher(cfg), TeacherConfig(mode="copy")
    all_h = range(2,cfg.format_max_H+1)
    sentinels = sorted({h for h in (2, cfg.target_H, 16, 32, 64, cfg.format_max_H) if h <= cfg.format_max_H})
    history, selection = [], []
    best, best_state = None, None
    counts = {"format": 0, "reasoning": 0}
    # Cycle through all format lengths to guarantee balanced coverage over each cycle.
    format_lengths = []
    format_seen = set()
    stage1 = bool(cfg.format_first)
    format_stage = {"enabled": stage1, "passed": not stage1, "end_step": None, "checks": []}
    for step in range(1,cfg.steps+1):
        is_fmt, H, n = batch_spec(cfg, step, rng)
        is_fmt = is_fmt or stage1
        if is_fmt:
            if not format_lengths:
                cycle = np.concatenate([np.arange(2, cfg.format_max_H+1)] + [np.arange(2, min(cfg.format_short_max, cfg.format_max_H)+1)]*(cfg.format_short_boost-1))
                format_lengths = list(rng.permutation(cycle))
            H = int(format_lengths.pop())
            format_seen.add(H)
            n = min(cfg.batch_size,max(1,cfg.format_token_budget//(3*H+6)))
        counts["format" if is_fmt else "reasoning"] += 1
        ep = sample_episodes(n,H,rng,cfg.n_items,cfg.n_ptrs)
        ops,states,final,_ = teacher(ep,formatting if is_fmt else reason,rng)
        prompt=torch.tensor(encode_prompts(ep,vocab),device=dev)
        comp=torch.tensor(encode_completions(ops,states,final,vocab,ep.ptr0),device=dev)
        policy.train()
        logits=policy(torch.cat([prompt,comp],1))[:,prompt.shape[1]-1:-1]
        if is_fmt and cfg.format_type_states:
            # format batches carry no state content: state/final slots are trained only to hold *some* state
            # token (log of the total STATE probability), so long-H format training cannot teach "states are random"
            lay=vocab.layout(H); typ=np.zeros(comp.shape[1],bool); typ[lay.state]=True; typ[lay.final]=True
            logp=F.log_softmax(logits,-1)
            tok=-logp.gather(-1,comp[...,None])[...,0]
            st=-torch.logsumexp(logp[...,vocab.STATE:vocab.STATE+vocab.g.S],-1)
            loss=torch.where(torch.tensor(typ,device=dev)[None],st,tok).mean()
        else:
            loss=F.cross_entropy(logits.reshape(-1,vocab.size),comp.reshape(-1))
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite SFT loss")
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.);opt.step();sched.step()
        if step%cfg.log_every==0 or step==cfg.steps:
            row={"step":step,"loss":float(loss.item()),**counts};history.append(row)
            if verbose: print("[sweep SFT]",json.dumps(row),flush=True)
        if stage1:
            if step % cfg.full_gate_every == 0 and len(format_seen) == len(all_h):
                rows = all_horizon_check(policy, vocab, cfg, sentinels, all_h)
                check = {"step": step, **gate_result(rows, cfg)}
                format_stage["checks"].append(check)
                if verbose: print("[format stage]", json.dumps(check), flush=True)
                if check["pass"]:
                    stage1 = False
                    format_stage.update(passed=True, end_step=step)
                    if cfg.lr_stage2 > 0:
                        sched.base_lrs = [cfg.lr_stage2 for _ in sched.base_lrs]
            if stage1 and step >= cfg.format_first_max:
                if verbose: print(f"[format stage] gate not passed by step {step}; stopping SFT", flush=True)
                break
            continue
        if step%cfg.select_every!=0 and step!=cfg.steps: continue
        # Cheap screen before expensive all-horizon validation.
        sel_pool=pool(cfg,cfg.target_H,314159)
        short=metrics(policy,vocab,sel_pool)
        distance=abs(short["final_acc"]-cfg.target_acc)
        rec={"step":step,"final_acc":short["final_acc"],"format_ok":short["format_ok"],"exact_copy":short["exact_copy"]}
        hit=distance<=cfg.target_tol
        if cfg.select_metric=="repair":
            # next state back on truth right after an injected substitute error, averaged over error positions
            rr=float(np.mean([intervention_probe(policy,sel_pool,vocab,t,"inject",seed=314159)["next_recompute"]
                              for t in range(cfg.target_H-1)]))
            rec["repair"]=rr; distance=max(0.,cfg.target_repair-rr); hit=rr>=cfg.target_repair
        if cfg.select_metric=="repair_any":
            # next state back on truth 1-3 steps after the first mistake, incl. back-to-back mistakes
            by=old_error_summary(old_error_probes(policy,sel_pool,vocab))
            rr=by["mean"];rec["repair"]=rr;rec["repair_by_variant"]=by
            distance=max(0.,cfg.target_repair-rr);hit=rr>=cfg.target_repair
        rec["distance"]=distance
        selection.append(rec)
        eligible=(passes({cfg.target_H:short},cfg) and len(format_seen)==len(all_h)
                  and short["final_acc"]>=cfg.min_select_acc)
        if eligible and (best is None or distance<best["distance"]) and (hit or step%cfg.full_gate_every==0 or step==cfg.steps):
            rows=all_horizon_check(policy,vocab,cfg,sentinels,all_h,{cfg.target_H:short})
            rec["selection_gate"]=gate_result(rows,cfg)
            if rec["selection_gate"]["pass"]:
                best=rec.copy();best_state={k:v.detach().cpu().clone() for k,v in policy.state_dict().items()}
                if hit: break
        if verbose: print("[select]",json.dumps(rec),flush=True)
    if best_state is not None: policy.load_state_dict(best_state)
    # Independent audit: all integer horizons, free greedy and temperature-1 sampling.
    greedy,sampled={},{}
    for H in all_h:
        ep=pool(cfg,H,271828)
        greedy[H]=metrics(policy,vocab,ep)
        sampled[H]=metrics(policy,vocab,ep,True,G=cfg.G_audit if H==cfg.target_H else 1,seed=H+271828)
        if verbose and (H%8==0 or H==cfg.format_max_H):
            print(f"[format audit] H={H} greedy={greedy[H]['format_ok']:.3f} copy={greedy[H]['exact_copy']:.3f}",flush=True)
    gate=gate_result(greedy,cfg)
    gate["selection_pass"]=best is not None
    gate["format_coverage"]=len(format_seen)==len(all_h)
    gate["format_stage"]=format_stage["passed"]
    gate["min_accuracy"]=greedy[cfg.target_H]["final_acc"]>=cfg.min_select_acc
    gate["reward_variance"]=sampled[cfg.target_H]["frac_groups_with_variance"]>=cfg.sweep_min_variance
    gate["target_error_support"]=sampled[cfg.target_H]["exploit_rate"]>0
    gate["pass"]=all((gate["pass"],gate["selection_pass"],gate["format_coverage"],gate["format_stage"],gate["min_accuracy"],gate["reward_variance"],gate["target_error_support"]))
    probe_ep=pool(cfg,cfg.target_H,271828)
    probes=[intervention_probe(policy,probe_ep,vocab,t,v,seed=271828,temperature=temp)
            for t in range(cfg.target_H-1) for v in ("clean","inject","inject_unseen") for temp in (0.,1.)]
    res={"scheme":SCHEME,"gate":gate,"greedy":greedy,"sampled":sampled,"probe":probes,
         "selection":selection,"selected":best,"target_met":abs(greedy[cfg.target_H]["final_acc"]-cfg.target_acc)<=cfg.target_tol,
         "format_horizons_seen":sorted(format_seen),"training_batches":counts,"format_stage":format_stage}
    if cfg.select_metric=="repair_any":
        res["old_error_probe"]=[r for temp in (0.,1.) for r in old_error_probes(policy,probe_ep,vocab,temp,271828)]
    save_checkpoint(cfg.out,policy,vocab,mode=cfg.mode,teacher=asdict(reason),pretrain=asdict(cfg),history=history,audit=res)
    with open(cfg.out+".audit.json","w") as f: json.dump(res,f,indent=2)
    if verbose: print("[sweep gate]",json.dumps(gate),flush=True)
    return policy,res
