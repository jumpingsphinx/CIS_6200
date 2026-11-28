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


class _FakePolicy:
    def save_pretrained(self, path):
        import os
        os.makedirs(path, exist_ok=True)
        open(os.path.join(path, "adapter_config.json"), "w").write("{}")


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
    test_resume_point()
