"""Online Experiential Learning (microsoft/LMOps oel/ @ 6f53ef41, MIT; arXiv 2603.16856) pieces, loaded verbatim from
the vendored upstream sources in ``cam_reuse/third_party/oel`` (``core_algos.py.orig``, ``ray_trainer.py.orig``,
sha256 in SHA256SUMS) by AST extraction, so the objective and prompts are upstream's by construction:

* ``kl_penalty`` - core_algos.py:831, the consolidation objective (mode ``"full"``: sum_k p_s (log p_s - log p_t)
  over the top-k indices, the reverse KL of the student from the experience-conditioned teacher);
* ``EXPERIENCE_UPDATE_PROMPT`` - ray_trainer.py:1683 (textgame, prompt_version v4), the experience extractor;
* ``_truncate_experience`` - ray_trainer.py:723 (keeps complete ``- EXPERIENCE ITEM:`` items from the end);
* the experience parser (ray_trainer.py:1306-1316, v4 marker branch) and the multi-round history format
  (ray_trainer.py:1235-1239: ``RoundN_Input`` / ``RoundN_Output`` plus the final feedback) - re-typed, a few lines;
* the teacher-context template (ray_trainer.py:1880: "Your decisions are based on the experience you have learned
  about the game's rules or strategies. This experience is only a guess ...") with "game" -> "environment".
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, List, Sequence, Tuple

import torch

import cam_reuse

_SRC = cam_reuse.THIRD_PARTY / "oel"


def _function(path: Path, name: str, glb: dict) -> Callable:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            src = ast.get_source_segment(path.read_text(), node)
            import textwrap
            ns: dict = {}
            exec(textwrap.dedent(src), glb, ns)
            return ns[name]
    raise KeyError(name)


def _string_assignments(path: Path, target: str) -> List[str]:
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target for t in node.targets):
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                out.append(node.value.value)
    return out


kl_penalty = _function(_SRC / "core_algos.py.orig", "kl_penalty", {"torch": torch})

_PROMPTS = _string_assignments(_SRC / "ray_trainer.py.orig", "EXPERIENCE_UPDATE_PROMPT")
EXPERIENCE_UPDATE_PROMPT = next(p for p in _PROMPTS if "1-2 concise, high-level, and widely applicable" in p)
assert EXPERIENCE_UPDATE_PROMPT.startswith("You are an AI language model that continuously refines its internal "
                                           "experience.\nHere is the interaction history")
MARKER = "- EXPERIENCE ITEM:"

_truncate_impl = _function(_SRC / "ray_trainer.py.orig", "_truncate_experience", {"print": lambda *a, **k: None})


def truncate_experience(experience: str, max_tokens: int, tokenizer) -> str:
    shim = SimpleNamespace(tokenizer=tokenizer, config=SimpleNamespace(trainer=SimpleNamespace(prompt_version="v4")))
    out = _truncate_impl(shim, experience, max_tokens)
    return experience if out is None else out


def parse_experience(exp_text: str) -> str:
    """ray_trainer.py:1306-1316 (v4): the ``- EXPERIENCE ITEM:`` lines of the extractor's answer."""
    if "</think>" in exp_text:
        exp_text = exp_text.split("</think>")[-1]
    exp_lines = [line for line in exp_text.split("\n") if MARKER in line]
    result_lines = []
    for line in exp_lines:
        parts = line.split(MARKER)[1:]
        result_lines.extend([MARKER + p.rstrip() for p in parts if p.strip()])
    return "\n".join(result_lines).strip()


def format_history(rounds: Sequence[Tuple[str, str]], final_feedback: str = "") -> str:
    """ray_trainer.py:1235-1243: ``\\nRound{n}_Input: {obs}\\n\\nRound{n}_Output: {raw_response}`` per round, then
    the final feedback (``textgame_wfeedback=True`` in every upstream script)."""
    h = ""
    for n, (obs, resp) in enumerate(rounds):
        h += f"\nRound{n}_Input: {obs}\n\nRound{n}_Output: {resp}"
    if final_feedback:
        h += f"\n\n\n{final_feedback}\n"
    return h


def extraction_prompt(history: str, previous: str = "") -> str:
    return EXPERIENCE_UPDATE_PROMPT.format(PREVIOUS_EXPERIENCE=previous or "No previous experience.",
                                           LATEST_EXPERIENCE=history)


def teacher_context(experience: str) -> str:
    """ray_trainer.py:1880's injected block ("game" -> "environment")."""
    return ("Your decisions are based on the experience you have learned about the environment's rules or "
            "strategies. This experience is only a guess of how the environment works, and the rules and strategies "
            f"may be incomplete or incorrect.\n\nGiven experience for rules or strategies you have learned:\n{experience}")


def accumulate(previous: str, new_items: str, tokenizer, max_tokens: int = 8192) -> str:
    """ray_trainer.py:1318-1326: append the parsed items, then truncate (experience_max_length 8192 upstream)."""
    if previous and previous != "No previous experience." and new_items:
        exp = previous + "\n" + new_items
    elif new_items:
        exp = new_items
    else:
        exp = previous
    return truncate_experience(exp, max_tokens, tokenizer) if exp else exp
