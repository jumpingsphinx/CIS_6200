"""python -m tests: run every test module's main block in dependency order."""
import runpy

for name in ("test_task", "test_verifiers", "test_bench", "test_model", "test_grpo", "test_outcome_audit", "test_code_rl", "test_chain",
             "test_chain_outcome", "test_code_grpo"):
    print(f"== {name}")
    runpy.run_module(f"tests.{name}", run_name="__main__")
