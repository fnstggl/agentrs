"""Shared evaluation helpers for every ServiceLab learner (identical measures across AMAGO / Dreamer / LightZero arms)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import HOME  # noqa: F401
from cam_reuse.envs.servicelab import TRAIN_FEATURES, FEATURES  # noqa: E402


def parse_range(s: str):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def summarize(rec: Path, out: Path, tag: str, env_steps: int) -> dict:
    """Summary of one evaluation's attempt records (achieved / return / chosen progress, split train vs held-out
    features); appended to ``out/eval_summary.jsonl``."""
    rows = [json.loads(l) for l in open(rec)] if Path(rec).exists() else []
    test = set(FEATURES) - set(TRAIN_FEATURES)
    s = {"tag": tag, "env_steps": env_steps, "n": len(rows)}
    for name, sel in (("all", rows), ("train_feat", [r for r in rows if r["feature"] not in test]),
                      ("test_feat", [r for r in rows if r["feature"] in test])):
        if sel:
            s[f"{name}_achieved"] = sum(r["achieved"] for r in sel)
            s[f"{name}_n"] = len(sel)
            s[f"{name}_return"] = float(np.mean([r["return"] for r in sel]))
            s[f"{name}_progress"] = float(np.mean([r["chosen_progress"] for r in sel]))
    with open(Path(out) / "eval_summary.jsonl", "a") as f:
        f.write(json.dumps(s) + "\n")
    print("EVAL", json.dumps(s), flush=True)
    return s
