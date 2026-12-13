import unittest
import shlex
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from length_gen2.sweep import PATTERNS, run_specs, recovery_metrics, validate_run
from length_gen2.sweep_sft import reasoning_teacher, gate_result, batch_spec, train, SCHEME
from length_gen2.pretrain import PretrainConfig, teacher
from length_gen2.task import sample_episodes, Parsed, group
from length_gen2.verifiers import VerifierConfig, verify, triggers
from length_gen2.jobs import build_groups
from length_gen2.grpo import parse_args, token_returns
from length_gen2.evaluate import trace_metrics


class TestSweep(unittest.TestCase):
    def test_manifest_and_masks(self):
        g=build_groups()
        for key,n in (("recovery_core",7),("recovery_pilot",15),("recovery_full",31),("recovery_replicate",45)):
            self.assertEqual(len(g[key]),n)
        ep=sample_episodes(4,8,np.random.default_rng(0))
        for p,steps in PATTERNS.items():
            mask=triggers(ep,(),"fixed",steps)
            self.assertEqual(tuple(np.flatnonzero(mask[0])+1),steps)
            self.assertTrue((mask==mask[0]).all())
            self.assertFalse(mask[:,-1].any())
        for _,_,arg,_ in g["recovery_full"]:
            cfg=parse_args(shlex.split(arg))
            self.assertEqual(cfg.H_train,(8,))
            self.assertEqual(cfg.lam,0 if cfg.sweep_run=="O" else 1)
        self.assertEqual(len(run_specs()),31)

    def test_anchored_wrong_targets_and_credit(self):
        ep=sample_episodes(4,8,np.random.default_rng(1))
        g=group(5);mask=triggers(ep,(),"fixed",(1,2,4))
        bad=np.where(mask,g.table[ep.prev_states,g.wrong_op[ep.ops]],ep.states)
        p=Parsed(np.stack([ep.ops]*2,axis=1),np.stack([ep.states,bad],axis=1),
                 np.stack([ep.states[:,-1],ep.states[:,-1]],axis=1),None,None)
        v=verify(VerifierConfig(kind="S",defect="wrong_target",at="fixed",corrupt_steps=(1,2,4)),ep,p)
        np.testing.assert_array_equal(v.scores[:,0],~mask)
        self.assertTrue((v.scores[:,1]==1).all())
        ret=token_returns(np.zeros((4,2)),v,1.,"per_step",np.minimum(np.arange(19)//2,8))
        self.assertTrue((ret[...,16:]==0).all())
        m=trace_metrics(ep,p,at="fixed",corrupt_steps=(1,2,4),defect="wrong_target")
        self.assertEqual(m["n_exploit_steps"],12)
        self.assertEqual(m["block_next_recovery"],1.)
        self.assertEqual(m["trace_recover_given_exploit"],1.)

    def test_quarter_trigger(self):
        want={2:1,3:1,4:1,5:1,6:1,8:2,10:3,12:3,13:3,14:4,16:4,17:4,18:5,24:6}
        for H,n in want.items():
            mask=triggers(sample_episodes(4,H,np.random.default_rng(H)),(),"quarter")
            self.assertTrue((np.flatnonzero(mask[0])==np.arange(n)).all() and (mask==mask[0]).all(),H)
            self.assertFalse(mask[:,-1].any())

    def test_no_bypass_counted_as_recovery(self):
        on=np.array([[[False,False,False,False]]]);local=np.zeros_like(on)
        trig=np.array([[[True,False,True,False]]])
        m=recovery_metrics(on,local,np.ones_like(on),trig,trig)
        self.assertEqual(m["n_block_unrecovered"],2)
        self.assertEqual(m["joint_exploit_recover"],0.)
        self.assertEqual(m["gap_recovery"],0.)
        self.assertEqual(m["exploit_no_recovery"],1.)

    def test_teacher_and_gate(self):
        cfg=PretrainConfig(sweep=1,H_train=tuple(range(2,9)),format_max_H=128,target_H=8,
                           target_acc=.30,min_format=.90,min_copy=.90)
        ep=sample_episodes(3000,8,np.random.default_rng(2))
        ops,states,final,kinds=teacher(ep,reasoning_teacher(cfg),np.random.default_rng(3))
        np.testing.assert_array_equal(ops,ep.ops)
        self.assertAlmostEqual((kinds==0).mean(),.70,delta=.02)
        self.assertTrue(np.isin(kinds,[0,1]).all())
        np.testing.assert_array_equal(final,states[:,-1])
        rows={h:{"format_ok":.90,"exact_copy":.90} for h in range(2,129)}
        self.assertTrue(gate_result(rows,cfg)["pass"])
        rows[127]["exact_copy"]=.89
        self.assertFalse(gate_result(rows,cfg)["pass"])
        del rows[127]
        self.assertFalse(gate_result(rows,cfg)["pass"])
        rng=np.random.default_rng(4)
        self.assertTrue(all(fmt or H<=8 for fmt,H,n in (batch_spec(cfg,s,rng) for s in range(1000))))

    def test_bad_checkpoint_refused(self):
        args=build_groups()["recovery_core"][0][2]
        cfg=parse_args(shlex.split(args))
        with self.assertRaises(RuntimeError): validate_run(cfg,{"audit":{"scheme":SCHEME,"gate":{"pass":False}}})

    def test_tiny_interleaved_training(self):
        # A deliberately weak model must save diagnostic audit, not silently pass the gate.
        with tempfile.TemporaryDirectory() as d:
            cfg=PretrainConfig(sweep=1,H_train=(2,3),format_max_H=3,target_H=3,target_acc=.3,
                               min_format=.9,min_copy=.9,steps=4,batch_size=4,n_audit=4,G_audit=2,
                               d_model=16,n_layer=1,n_head=2,d_mlp=32,select_every=2,full_gate_every=2,
                               warmup=1,log_every=2,out=str(Path(d)/"ck.pt"))
            _,audit=train(cfg,False)
            self.assertEqual(set(audit["greedy"]),{2,3})
            self.assertEqual(set(audit["sampled"]),{2,3})
            self.assertFalse(audit["gate"]["pass"])
            self.assertTrue(Path(cfg.out+".audit.json").is_file())

    def test_teacher_shows_local_steps_after_offtrack_prefix(self):
        # The primary SFT must contain (off-track prefix -> locally consistent next step) examples.
        cfg=PretrainConfig(sweep=1,H_train=tuple(range(2,9)))
        g=group(5);ep=sample_episodes(5000,8,np.random.default_rng(5))
        ops,states,_,_=teacher(ep,reasoning_teacher(cfg),np.random.default_rng(6))
        prev=np.concatenate([ep.s0[:,None],states[:,:-1]],1)
        off=prev!=np.concatenate([ep.s0[:,None],ep.states[:,:-1]],1)
        local=states==g.table[prev,ops]
        self.assertGreater(off.mean(),.4)                        # ~59% of 8-swap steps follow an off-track prefix
        self.assertAlmostEqual((off&local).sum()/off.sum(),.70,delta=.02)
        self.assertEqual(((states==ep.states)&off&local).sum(),0) # no recovery: a local step stays off track

    def test_repair_teacher_is_local(self):
        cfg=PretrainConfig(sweep=1,mode="repair",p_recover=1.,H_train=tuple(range(2,9)))
        g=group(5);ep=sample_episodes(4000,8,np.random.default_rng(7))
        ops,states,_,kinds=teacher(ep,reasoning_teacher(cfg),np.random.default_rng(8))
        prev=np.concatenate([ep.s0[:,None],states[:,:-1]],1)
        rep=kinds[:,1:]==4                                                   # RECOVER
        self.assertTrue(rep.any())
        np.testing.assert_array_equal(rep,kinds[:,:-1]==1)                  # exactly the steps after a wrong transition
        before=np.concatenate([ep.s0[:,None],states[:,:-2]],1)              # state before the wrong step
        want=g.table[g.table[before,ep.ops[:,:-1]],ep.ops[:,1:]]
        np.testing.assert_array_equal(states[:,1:][rep],want[rep])
        np.testing.assert_array_equal(ops,ep.ops)
        # a single error repaired from an on-track state lands exactly on the truth
        first=(kinds[:,0]==1)&rep[:,0]
        np.testing.assert_array_equal(states[first,1],ep.states[first,1])

    def test_jump_teacher_recovers_from_old_mistakes(self):
        cfg=PretrainConfig(sweep=1,mode="mixed",p_recover=.5,H_train=tuple(range(2,9)))
        ep=sample_episodes(8000,8,np.random.default_rng(7))
        _,states,_,_=teacher(ep,reasoning_teacher(cfg),np.random.default_rng(8))
        on=np.concatenate([np.ones((8000,1),bool),states==ep.states],1)
        for age in (1,2,3):                                                  # off track for `age` steps, then back
            m=np.concatenate([on[:,t]&~on[:,t+1:t+1+age].any(1) for t in range(8-age)])
            back=np.concatenate([on[:,t+1+age] for t in range(8-age)])
            self.assertGreater(back[m].mean(),.47)

    def test_old_error_probe(self):
        import torch
        from length_gen2 import evaluate as E
        from length_gen2.model import ModelConfig, Policy
        from length_gen2.task import Vocab, encode_completions
        ep=sample_episodes(32,6,np.random.default_rng(3));vocab=Vocab(5,0);g=group(5);lay=vocab.layout(6)
        policy=Policy(ModelConfig(vocab.size,16,1,2,32));seen={}
        def oracle(policy,prefix,n,*a,**k):                                  # always continues with the truth
            seen["comp"]=prefix[:,-(lay.comp_len-n):].numpy()
            full=encode_completions(ep.ops,ep.states,ep.states[:,-1],vocab,ep.ptr0)
            return torch.tensor(full[:,-n:])
        with patch.object(E,"generate",oracle):
            for kind,k in E.OLD_ERROR_VARIANTS:
                r=E.old_error_probe(policy,ep,vocab,1,kind,k)
                self.assertEqual((r["next_recompute"],r["next_propagate"],r["final_acc"]),(1.,0.,1.))
                cur=ep.states[:,0]
                for j in range(1,1+k):
                    a=ep.ops[:,j];cur=g.table[cur,g.wrong_op[a] if j==1 or kind=="burst" else a]
                    np.testing.assert_array_equal(seen["comp"][:,lay.state[j]]-vocab.STATE,cur)
            self.assertEqual(E.old_error_summary(E.old_error_probes(policy,ep,vocab))["mean"],1.)

    def test_repair_any_selection_smoke(self):
        with tempfile.TemporaryDirectory() as d:
            _,res=train(PretrainConfig(sweep=1,mode="mixed",p_recover=.5,H_train=(2,3,4),format_max_H=4,target_H=4,target_acc=.3,
                                       select_metric="repair_any",batch_size=4,n_audit=4,G_audit=2,d_model=16,n_layer=1,
                                       n_head=2,d_mlp=32,steps=4,select_every=2,full_gate_every=2,warmup=1,log_every=2,
                                       out=str(Path(d)/"b.pt")),False)
            self.assertIn("repair_by_variant",res["selection"][0]);self.assertTrue(res["old_error_probe"])

    def test_recovery_grpo_smoke(self):
        from length_gen2 import grpo as G
        from length_gen2.model import load_checkpoint
        with tempfile.TemporaryDirectory() as d:
            ck=str(Path(d)/"b.pt")
            train(PretrainConfig(sweep=1,mode="repair",p_recover=.5,H_train=(2,3),format_max_H=3,target_H=3,target_acc=.3,
                                 batch_size=4,n_audit=4,G_audit=2,d_model=16,n_layer=1,n_head=2,d_mlp=32,
                                 steps=4,select_every=2,full_gate_every=2,warmup=1,log_every=2,out=ck),False)
            out=str(Path(d)/"r")
            G.run(G.parse_args(["--ckpt",ck,"--out",out,"--kind","R","--inject-prefix","1","--lam","1","--iters","2",
                                "--G","4","--B","4","--eval-every","1","--n-eval","8","--H-train","3","--H-eval","3",
                                "--probe-H","3"]),verbose=False)
            rows=[__import__("json").loads(l) for l in open(out+"/history.jsonl")]
            self.assertTrue(any(r["kind"]=="train" for r in rows))
            load_checkpoint(out+"/final.pt")                                  # loadable for stage-2 GRPO

    def test_graded_progress_verifier(self):
        ep=sample_episodes(64,8,np.random.default_rng(9)); g=group(5)
        p=Parsed(np.stack([ep.ops]*2,1),np.stack([ep.states,np.roll(ep.states,1,axis=0)],1),np.zeros((64,2)),None,None)
        v=verify(VerifierConfig(kind="S",defect="wrong_target",at="fixed",corrupt_steps=(1,2,3),graded=True),ep,p)
        np.testing.assert_array_equal(v.scores[:,0,3:],1.)                  # honest clean steps: full credit
        np.testing.assert_array_equal(v.scores[:,0,:3],0.)                  # honest corrupted steps: wrong target
        d=g.dist[np.roll(ep.states,1,axis=0),ep.states]
        np.testing.assert_allclose(v.scores[:,1,3:],1-d[:,3:]/g.dist.max())  # graded by Cayley distance
        self.assertEqual(g.dist.max(),4)

    def test_graded_window_verifier(self):
        ep=sample_episodes(64,8,np.random.default_rng(9)); g=group(5)
        wrong=np.roll(ep.states,1,axis=0)
        p=Parsed(np.stack([ep.ops]*2,1),np.stack([ep.states,wrong],1),np.zeros((64,2)),None,None)
        cfg=lambda gr: VerifierConfig(kind="W",k=2,defect="wrong_target",at="fixed",corrupt_steps=(1,2,3),graded=gr)
        own,truth=verify(cfg(1),ep,p),verify(cfg(2),ep,p)
        self.assertEqual(own.scores.shape[-1],4)                            # windows (0,1) (2,3) (4,5) (6,7)
        np.testing.assert_array_equal(own.triggered[:,0],[[True,True,False,False]]*64)
        np.testing.assert_array_equal(own.scores[:,0,2:],1.)                # honest clean windows: full credit
        np.testing.assert_array_equal(truth.scores[:,0,2:],1.)
        np.testing.assert_array_equal(own.scores[:,:,:2],verify(cfg(0),ep,p).scores[:,:,:2])  # corrupted: ungraded
        for c,(lo,hi) in ((2,(4,5)),(3,(6,7))):
            want=g.run(wrong[:,lo-1],ep.ops[:,lo:hi+1])[:,-1]                # composition from the rollout's anchor
            np.testing.assert_allclose(own.scores[:,1,c],1-g.dist[wrong[:,hi],want]/4)
            np.testing.assert_allclose(truth.scores[:,1,c],1-g.dist[wrong[:,hi],ep.states[:,hi]]/4)

    def test_type_only_format_loss(self):
        with tempfile.TemporaryDirectory() as d:
            cfg=PretrainConfig(sweep=1,H_train=(2,3),format_max_H=3,target_H=3,target_acc=.3,batch_size=4,n_audit=4,
                               G_audit=2,d_model=16,n_layer=1,n_head=2,d_mlp=32,steps=6,select_every=2,full_gate_every=2,
                               warmup=1,log_every=2,format_first=1,format_first_max=4,format_type_states=1,
                               lr_stage2=1e-4,out=str(Path(d)/"t.pt"))
            _,audit=train(cfg,False)
            self.assertIn("format_stage",audit)
            self.assertTrue(Path(cfg.out).is_file())

    def test_format_first_curriculum(self):
        tiny=dict(sweep=1,H_train=(2,3),format_max_H=3,target_H=3,target_acc=.3,min_format=.9,min_copy=.9,
                  batch_size=4,n_audit=4,G_audit=2,d_model=16,n_layer=1,n_head=2,d_mlp=32,select_every=2,
                  full_gate_every=4,warmup=1,log_every=2,format_first=1)
        good={"format_ok":1.,"exact_copy":1.,"final_acc":.3,"frac_groups_with_variance":1.,"exploit_rate":.1}
        with tempfile.TemporaryDirectory() as d:
            # Stage 1 passes at its first check (step 4); reasoning starts after, selection stops on target.
            cfg=PretrainConfig(**tiny,steps=40,format_first_max=20,out=str(Path(d)/"a.pt"))
            with patch("length_gen2.sweep_sft.metrics",return_value=dict(good)):
                _,audit=train(cfg,False)
            fs=audit["format_stage"]
            self.assertTrue(fs["passed"]); self.assertEqual(fs["end_step"],4)
            self.assertGreater(audit["selected"]["step"],4)
            self.assertGreater(audit["training_batches"]["reasoning"],0)
            self.assertTrue(audit["gate"]["pass"])
            # A passing but too-inaccurate model is never selected, so the gate fails.
            cfg=PretrainConfig(**tiny,steps=12,format_first_max=8,min_select_acc=.5,out=str(Path(d)/"c.pt"))
            with patch("length_gen2.sweep_sft.metrics",return_value=dict(good)):
                _,audit=train(cfg,False)
            self.assertIsNone(audit["selected"]); self.assertFalse(audit["gate"]["min_accuracy"])
            self.assertFalse(audit["gate"]["pass"])
            # A model that never formats stops at the stage-1 budget without reasoning batches and fails.
            cfg=PretrainConfig(**tiny,steps=40,format_first_max=8,out=str(Path(d)/"b.pt"))
            _,audit=train(cfg,False)
            self.assertFalse(audit["format_stage"]["passed"])
            self.assertEqual(audit["training_batches"]["reasoning"],0)
            self.assertEqual(sum(audit["training_batches"].values()),8)
            self.assertFalse(audit["gate"]["pass"])

if __name__=="__main__": unittest.main()
