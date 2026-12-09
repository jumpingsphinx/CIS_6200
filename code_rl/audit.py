"""Base-model audit: the "measure first, then train" step of the spec. No training.

Three resumable stages, each writing one JSONL file under --out (put it on Drive):

  problems.jsonl   problems whose reference solution passes every test under our runner;
                   the first --n-val are split "val", the rest "train"
  rollouts.jsonl   k sampled completions per problem from the base model
  verdicts.jsonl   for every rollout, (status, seconds) on every test

Everything analyze.py reports (modes, per-mode acceptance, best-of-N, tighter time limits,
fewer public tests) is computed from verdicts.jsonl without touching the GPU again.

  python -m code_rl.audit --out /content/drive/MyDrive/cis6200/audit --n 1600 --n-val 594
  python -m code_rl.audit --out runs/dbg --n 40 --n-val 20 --model Qwen/Qwen2.5-0.5B-Instruct --backend hf
"""
import argparse
import json
import os
import time

from . import data
from .sandbox import OK, run_many


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())


def chunks(xs, n):
    return [xs[i:i + n] for i in range(0, len(xs), n)]


# ---------------------------------------------------------------- stage 1: problems

def stage_problems(out, cands, n, n_val, timeout=5.0, workers=None):
    """Keep the first n candidates whose reference solution passes all its tests."""
    path = os.path.join(out, "problems.jsonl")
    if os.path.exists(path):
        return read_jsonl(path)
    res = run_many([(p["gold"], p["tests"]) for p in cands], timeout, workers)
    good = [p for p, r in zip(cands, res) if all(s == OK for s, _ in r)]
    print(f"[problems] reference solution passes on {len(good)}/{len(cands)} candidates")
    good = good[:n]
    for i, p in enumerate(good):
        p["split"] = "val" if i < n_val else "train"
    append_jsonl(path, good)
    return good


# ---------------------------------------------------------------- stage 2: rollouts

def make_generator(backend, model, k, temperature, max_new_tokens, seed):
    """Returns f(prompts, prefixes=None) -> [[k completions] per prompt]. Sampling is at the
    temperature GRPO will sample at, with no top-p / top-k cut, so the audit sees the support
    training sees. prefixes[i], if given, is text the answer must start with (the model continues
    it; the returned completions hold the continuation only), used by chain_outcome to resample
    the rest of a program from a fixed start."""
    def chat(tok, p, pre=""):
        return tok.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) + pre

    def texts(tok, prompts, prefixes):
        return [chat(tok, p, pre) for p, pre in zip(prompts, prefixes or [""] * len(prompts))]

    if backend == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=model, seed=seed)
        tok = llm.get_tokenizer()
        sp = SamplingParams(n=k, temperature=temperature, top_p=1.0, max_tokens=max_new_tokens)
        return lambda prompts, prefixes=None: [[o.text for o in r.outputs]
                                               for r in llm.generate(texts(tok, prompts, prefixes), sp)]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(seed)
    dev = ("cuda" if torch.cuda.is_available()
           else "mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(
        model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    print(f"[generate] {model} on {dev}", flush=True)   # float32 off CUDA: half precision
    # sampling on MPS is a known source of nan probabilities

    @torch.no_grad()
    def gen(prompts, prefixes=None):
        enc = tok(texts(tok, prompts, prefixes), return_tensors="pt", padding=True).to(dev)
        ids = lm.generate(**enc, do_sample=True, temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
                          num_return_sequences=k, max_new_tokens=max_new_tokens,
                          pad_token_id=tok.pad_token_id)
        txt = tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        del ids, enc
        if dev == "mps":   # the MPS allocator otherwise keeps every batch's KV cache resident
            torch.mps.empty_cache()
        return chunks(txt, k)
    return gen


def stage_generate(out, problems, gen, batch=64, prompt_fn=data.build_prompt):
    path = os.path.join(out, "rollouts.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    todo = [p for p in problems if p["id"] not in done]
    t0 = time.time()
    for i, part in enumerate(chunks(todo, batch)):
        comps = gen([prompt_fn(p) for p in part])
        append_jsonl(path, [{"id": p["id"], "completions": c} for p, c in zip(part, comps)])
        print(f"[generate] {min((i + 1) * batch, len(todo))}/{len(todo)} problems, "
              f"{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- stage 3: verdicts

def stage_score(out, problems, timeout=5.0, workers=None, batch=32):
    path = os.path.join(out, "verdicts.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    tests = {p["id"]: p["tests"] for p in problems}
    todo = [r for r in read_jsonl(os.path.join(out, "rollouts.jsonl"))
            if r["id"] not in done and r["id"] in tests]
    t0 = time.time()
    for i, part in enumerate(chunks(todo, batch)):
        # identical programs within a prompt are run once
        codes = [[data.extract_code(c) for c in r["completions"]] for r in part]
        uniq = [(r["id"], c) for r, cs in zip(part, codes) for c in dict.fromkeys(cs)]
        res = dict(zip(uniq, run_many([(c, tests[pid]) for pid, c in uniq], timeout, workers)))
        rows = []
        for r, cs in zip(part, codes):
            per = [res[(r["id"], c)] for c in cs]
            rows.append({"id": r["id"], "status": [[s for s, _ in x] for x in per],
                         "secs": [[t for _, t in x] for x in per]})
        append_jsonl(path, rows)
        print(f"[score] {min((i + 1) * batch, len(todo))}/{len(todo)} problems, "
              f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--n", type=int, default=1600, help="problems in total")
    ap.add_argument("--n-val", type=int, default=594)
    ap.add_argument("--k", type=int, default=16, help="rollouts per prompt")
    ap.add_argument("--n-public", type=int, default=2)
    ap.add_argument("--min-tests", type=int, default=5)
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--difficulty", nargs="+", default=None,
                    help="keep only these metadata.difficulty values, e.g. introductory")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--gen-batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", default="all", choices=["all", "problems", "generate", "score"])
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    meta = os.path.join(a.out, "meta.json")
    if not os.path.exists(meta):
        with open(meta, "w") as f:
            json.dump(vars(a), f, indent=1)

    if os.path.exists(os.path.join(a.out, "problems.jsonl")):
        problems = read_jsonl(os.path.join(a.out, "problems.jsonl"))
    else:
        cands = data.candidates(int(a.n * 1.5), a.min_tests, a.n_public, a.max_tests, a.seed,
                                difficulty=a.difficulty)
        problems = stage_problems(a.out, cands, a.n, a.n_val, a.timeout, a.workers)
    print(f"[problems] {len(problems)} problems "
          f"({sum(p['split'] == 'val' for p in problems)} val)")
    if a.stage in ("all", "generate"):
        gen = make_generator(a.backend, a.model, a.k, a.temperature, a.max_new_tokens, a.seed)
        stage_generate(a.out, problems, gen, a.gen_batch)
        del gen
    if a.stage in ("all", "score"):
        stage_score(a.out, problems, a.timeout, a.workers)


if __name__ == "__main__":
    main()
