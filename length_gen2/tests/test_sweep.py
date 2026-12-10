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

if __name__=="__main__": unittest.main()
