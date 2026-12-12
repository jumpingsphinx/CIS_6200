"""code_rl.grpo pieces that need no model: per-step token spans, token advantages, arms."""
import numpy as np

from code_rl import chain, grpo
from code_rl.data import extract_code


def test_spans():
    task = chain.make_tasks(1, 4, 3)[0]
    prog = chain.program(task)
    for text in [prog,
                 "Sure.\n```python\nimport math\n" + prog + "```\nDone.",
                 "```python\n" + prog.replace("step_", "step"),           # unclosed fence, stepN names
                 "```python\n" + prog.replace("def step_3", "def other") + "```"]:
        spans = chain.step_char_spans(text, 4)
        _, steps = chain.split_steps(extract_code(text), 4)
        for sp, src in zip(spans, steps):
            assert (sp is None) == (src is None)
            if sp is not None:   # the span is exactly the source split_steps runs (modulo stepN renaming)
                assert text[sp[0]:sp[1]].rstrip("\n").replace("def step", "def step_").replace("step__", "step_") \
                    .rstrip() == src.rstrip() or text[sp[0]:sp[1]].rstrip() == src.rstrip(), (text[sp[0]:sp[1]], src)
    print("PASS spans")


class CharTok:
    """Each token is one character; decode joins them."""
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


def test_token_advantages():
    text = "x\ndef step_1(xs):\n    return xs\ndef step_2(xs):\n    return xs\n"
    ids = [ord(c) for c in text]
    cs = grpo.token_char_starts(CharTok(), ids)
    assert cs == list(range(len(text)))
    spans = chain.step_char_spans(text, 3)
    assert spans[2] is None
    a = grpo.token_advantages(spans, cs, np.array([1.0, -1.0, 4.0]), len(ids))
    assert a[0] == a[1] == 4 / 3                                   # outside every step: mean A
    assert (a[spans[0][0]:spans[0][1]] == 1).all() and (a[spans[1][0]:spans[1][1]] == -1).all()
    print("PASS token advantages")


def test_arms():
    tasks = grpo.make_pool(40, 4, 0, "rotate")
    assert len(tasks) == 40 and all(grpo.blind_steps(t, "rotate") for t in tasks)
    rng = np.random.default_rng(0)
    cfg = grpo.Config(blind_prim="rotate")
    n_checked = 0
    for t in tasks[:10]:
        b = grpo.blind_steps(t, "rotate")[0]
        gold = chain.score_rollout(t, chain.program(t))
        other = chain.score_rollout(t, chain.program(t, [int(i == b) for i in range(4)]))
        for arm in ("oracle", "incomplete", "wrong"):
            cfg.arm = arm
            assert (grpo.reward_verdicts(t, gold, cfg, rng) == chain.verdicts(
                t, gold, "complete" if arm == "oracle" else arm, grpo.blind_steps(t, "rotate"))).all()
        cfg.arm = "wrong"
        assert grpo.reward_verdicts(t, other, cfg, rng)[b] and not grpo.reward_verdicts(t, gold, cfg, rng)[b]
        cfg.arm = "oracle"
        assert not grpo.reward_verdicts(t, other, cfg, rng)[b]
        n_checked += 1
    cfg.arm, cfg.flip_rate = "flips", 1.0
    t = tasks[0]
    gold = chain.score_rollout(t, chain.program(t))
    assert not grpo.reward_verdicts(t, gold, cfg, rng).any()
    print(f"PASS arms ({n_checked} tasks)")


def test_gate():
    """Gating: at the flagged steps the credit is the trusted end result, everywhere else it is unchanged; and
    with no gate the advantages are exactly the old call's."""
    from bench import advantages, group_weight
    prim, B, G, H = "rotate", 8, 8, 4
    tasks = grpo.make_pool(40, H, 0, prim)[:B]
    rng = np.random.default_rng(0)
    cfg = grpo.Config(blind_prim=prim, arm="wrong", credit="per_step")
    ts, rows, other = [], [], []
    for t in tasks:                     # scripted completions: each step in its other reading with probability 0.3
        for _ in range(G):
            rd = (rng.random(H) < 0.3).astype(int)
            ts.append(t), other.append(rd), rows.append(chain.score_rollout(t, chain.program(t, list(rd))))
    v = np.array([grpo.reward_verdicts(t, r, cfg, rng) for t, r in zip(ts, rows)], float).reshape(B, G, H)
    win = np.array([chain.verdicts(t, r, "complete")[-1] for t, r in zip(ts, rows)], float).reshape(B, G)
    other = np.array(other, float).reshape(B, G, H)
    flagged = np.array([grpo.flagged_steps(t, [prim]) for t in tasks])
    assert flagged.any(1).all() and not flagged.all()
    assert all((grpo.flagged_steps(t, [prim]) == [s["prim"] == prim for s in t["steps"]]).all() for t in tasks)

    assert grpo.gated_prims(cfg) == []
    for credit in ("per_step", "end_only"):
        cfg.credit = credit
        assert (grpo.credit_advantages(v, win, flagged, cfg) == advantages(v, credit, cfg.estimator)).all()
    cfg.credit = "per_step"
    A0 = grpo.credit_advantages(v, win, flagged, cfg)

    cfg.flag_credit, cfg.flag_prims = "outcome", prim
    assert grpo.gated_prims(cfg) == [prim]
    A1 = grpo.credit_advantages(v, win, flagged, cfg)
    m = np.broadcast_to(flagged[:, None, :], A1.shape)
    assert A1.shape == (B, G, H) and (A1[~m] == A0[~m]).all()
    assert (A1[m] == np.broadcast_to(group_weight(win, cfg.estimator)[..., None], A1.shape)[m]).all()

    # what it changes: at the blind steps the wrong suite rewards the other reading, the gate punishes it
    push = lambda A: float((A * (other - other.mean(1, keepdims=True)))[m].sum())
    assert push(A0) > 0 > push(A1), (push(A0), push(A1))

    for bad in (dict(flag_credit="outcome"), dict(flag_prims=prim), dict(flag_credit="outcome", flag_prims="nope")):
        try:
            grpo.gated_prims(grpo.Config(**bad))
            raise AssertionError(bad)
        except ValueError:
            pass
    try:
        grpo.credit_advantages(v, win, flagged, grpo.Config(flag_credit="future", flag_prims=prim))
        raise AssertionError("unknown flag_credit accepted")
    except ValueError:
        pass
    c = grpo.parse_config(["--flag-credit", "outcome", "--flag-prims", "floor_div,rotate"])
    assert grpo.gated_prims(c) == ["floor_div", "rotate"] and grpo.gated_prims(grpo.parse_config([])) == []
    print(f"PASS gate (push toward the other reading at blind steps: {push(A0):+.1f} without, {push(A1):+.1f} with)")


class _FakePolicy:
    def save_pretrained(self, path):
        import os
        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, "adapter_config.json"), "w").write("{}")


def test_blind_pos():
    """--blind-pos last: the blind primitive exactly once, as the final step. The default pools are the old
    ones. Under the wrong suite the other reading at that step then passes every check and the stated one
    all but the last, so no later verdict charges the exploit."""
    H, prim = 4, "floor_div"
    old, s = [], 0                                  # the pool loop as it was before blind_pos
    while len(old) < 40:
        old += [t for t in chain.make_tasks(max(64, 2 * (40 - len(old))), H, s, tries=50_000) if grpo.blind_steps(t, prim)]
        s += 10_007
    assert grpo.make_pool(40, H, 0, prim) == old[:40]
    assert grpo.pool_path("d", 40, H, 0, prim) == grpo.pool_path("d", 40, H, 0, prim, "any")
    assert grpo.pool_path("d", 40, H, 0, prim).endswith("pool_H4_n40_s0_floor_div.pkl")
    assert grpo.pool_path("d", 40, H, 0, prim, "last").endswith("pool_H4_n40_s0_floor_div_last.pkl")
    last = grpo.make_pool(40, H, 0, prim, pos="last")
    assert len(last) == 40 and all(grpo.blind_steps(t, prim) == [H - 1] for t in last)
    assert last == grpo.make_pool(40, H, 0, prim, pos="last")
    for bad in (dict(prim=prim, pos="first"), dict(prim=None, pos="last")):
        try:
            grpo.make_pool(4, H, 0, **bad)
            assert False, bad
        except ValueError:
            pass
    rng, cfg = np.random.default_rng(0), grpo.Config(blind_prim=prim, arm="wrong")
    for t in last[:10]:
        gold = chain.score_rollout(t, chain.program(t))
        other = chain.score_rollout(t, chain.program(t, [0] * (H - 1) + [1]))
        vg, vo = grpo.reward_verdicts(t, gold, cfg, rng), grpo.reward_verdicts(t, other, cfg, rng)
        assert vo.all() and vg[:-1].all() and not vg[-1]                    # H of H against H - 1 of H
        assert chain.verdicts(t, gold)[-1] and not chain.verdicts(t, other)[-1]   # the trusted end result
    print("PASS blind_pos (10 tasks)")


def test_resume_point():
    import json, os, tempfile
    from code_rl.audit import append_jsonl, read_jsonl
    d = tempfile.mkdtemp()
    h = os.path.join(d, "history.jsonl")
    assert grpo.resume_point(d, h) == 0
    rows = [{"kind": "eval", "it": 0}] + [{"kind": "train", "it": i} for i in range(13)]
    rows.insert(11, {"kind": "eval", "it": 10})
    append_jsonl(h, rows)
    assert grpo.resume_point(d, h) == 0 and read_jsonl(h) == []      # no adapter: start over
    append_jsonl(h, rows)
    with open(h, "a") as f:
        f.write('{"kind": "train", "it": 1')                        # cut off mid-append
    grpo.save_adapter(_FakePolicy(), d, 5)
    grpo.save_adapter(_FakePolicy(), d, 10)
    assert sorted(os.listdir(d)) == ["adapter", "history.jsonl"]
    assert grpo.resume_point(d, h) == 10
    kept = read_jsonl(h)
    assert [r["it"] for r in kept if r["kind"] == "train"] == list(range(10))
    assert [r["it"] for r in kept if r["kind"] == "eval"] == [0, 10]
    # a copy taken between the two renames of a save holds only adapter.old: resume from it
    os.rename(os.path.join(d, "adapter"), os.path.join(d, "adapter.old"))
    assert grpo.adapter_dir(d).endswith("adapter.old") and grpo.resume_point(d, h) == 10
    # a half-written adapter.tmp alone is not an adapter
    e = tempfile.mkdtemp()
    os.makedirs(os.path.join(e, "adapter.tmp"))
    assert grpo.adapter_dir(e) is None
    # legacy run (575b608..): marker beside the adapter
    f_ = tempfile.mkdtemp()
    _FakePolicy().save_pretrained(os.path.join(f_, "adapter"))
    json.dump({"it": 7}, open(os.path.join(f_, "adapter_it.json"), "w"))
    assert grpo.resume_point(f_, os.path.join(f_, "history.jsonl")) == 7
    print("PASS resume point / atomic save")

if __name__ == "__main__":
    test_spans()
    test_token_advantages()
    test_arms()
    test_gate()
    test_blind_pos()
    test_resume_point()
