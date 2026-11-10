"""Code instantiation of the verifier-error project (spec: "Code instantiation").

  sandbox.py   run a program on stdin/stdout tests, with per-test status and wall time
  data.py      open-r1 problems, our own public / hidden test split, prompt, code extraction
  audit.py     base-model audit: sample k programs per prompt, run every test, store everything
  analyze.py   modes, per-mode acceptance, best-of-N and the time-limit knob, all offline
"""
