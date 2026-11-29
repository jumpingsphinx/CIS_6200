"""Base-model audit on the generated pipeline tasks (code_rl.chain). No training.

Stages, each resumable, one JSONL file each under --out:
  tasks.jsonl     generated tasks (first --n-val are split "val")
  rollouts.jsonl  k completions per task
  scored.jsonl    per rollout: kind of every step, and per step / input whether the
                  cumulative output matches the reference and the wrong-test expectation

  python -m code_rl.chain_audit --out runs/chain_H4 --H 4 --n 300 --backend hf
  python -m code_rl.chain_analyze --out runs/chain_H4
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from . import chain
from .audit import append_jsonl, chunks, make_generator, read_jsonl, stage_generate
from .data import extract_code


def stage_tasks(out, n, H, n_val, seed=0, tries=500):
    path = os.path.join(out, "tasks.jsonl")
    if os.path.exists(path):
        return read_jsonl(path)
    tasks = chain.make_tasks(n, H, seed, tries=tries)
    for i, t in enumerate(tasks):
        t["split"] = "val" if i < n_val else "train"
    # the reference program must score as all-right on its own task before anything else is trusted
    for t in tasks[:20]:
        row = chain.score_rollout(t, chain.program(t))
        assert set(row["kinds"]) == {"r"} and chain.verdicts(t, row).all(), t["id"]
    append_jsonl(path, tasks)
    return tasks


def stage_score(out, tasks, workers=None, batch=16, limit=1.0):
    path = os.path.join(out, "scored.jsonl")
    done = {r["id"] for r in read_jsonl(path)}
    by_id = {t["id"]: t for t in tasks}
    todo = [r for r in read_jsonl(os.path.join(out, "rollouts.jsonl"))
            if r["id"] not in done and r["id"] in by_id]
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        for i, part in enumerate(chunks(todo, batch)):
            jobs = [(by_id[r["id"]], extract_code(c)) for r in part for c in r["completions"]]
            res = iter(list(ex.map(lambda j: chain.score_rollout(j[0], j[1], limit), jobs)))
            append_jsonl(path, [{"id": r["id"], "rollouts": [next(res) for _ in r["completions"]]}
                                for r in part])
            print(f"[score] {min((i + 1) * batch, len(todo))}/{len(todo)} tasks, "
                  f"{time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--backend", default="hf", choices=["vllm", "hf"])
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--n", type=int, default=300, help="tasks")
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--k", type=int, default=16, help="rollouts per task")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="default 96 per step + 64")
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tries", type=int, default=500, help="generator attempts per task (H = 32 needs ~5000)")
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2", "v3"], help="chain.step_text versions")
    ap.add_argument("--stage", default="all", choices=["all", "tasks", "generate", "score"])
    a = ap.parse_args()
    a.max_new_tokens = a.max_new_tokens or 96 * a.H + 64

    os.makedirs(a.out, exist_ok=True)
    meta = os.path.join(a.out, "meta.json")
    if not os.path.exists(meta):
        with open(meta, "w") as f:
            json.dump(vars(a), f, indent=1)
    tasks = stage_tasks(a.out, a.n, a.H, a.n_val, a.seed, a.tries)
    print(f"[tasks] {len(tasks)} tasks, H = {len(tasks[0]['steps'])}")
    if a.stage in ("all", "generate"):
        gen = make_generator(a.backend, a.model, a.k, a.temperature, a.max_new_tokens, a.seed)
        stage_generate(a.out, tasks, gen, a.gen_batch, prompt_fn=lambda t: chain.build_prompt(t, a.prompt))
        del gen
    if a.stage in ("all", "score"):
        stage_score(a.out, tasks, a.workers)


if __name__ == "__main__":
    main()
