"""Conventional persistent memory notes (evaluation baseline R1; ``SWMConfig.notes_memory``).

After each learning task ONE learner-LLM call sees the task, the actions with their results and the scalar feedback
(nothing else: no rubric) and replies with free-text notes; they are appended to ``<root>/notes.md``. The next
task's system prompt carries the whole file, truncated to ``notes_tokens`` (the most recent notes are kept). No
retrieval, no structure, no selection -- this is the baseline the structured system is compared to."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from swm2.knowledge.schema import approx_tokens
from swm2.runtime.loop import BasePlugin

NOTES_HEAD = "=== Your notes from earlier tasks ==="
NOTES_SYSTEM = ("You keep a notes file for an agent that operates software through tools. You are shown one finished "
                "task: the request, the tool calls with their results, and the reviewer's verdict. Reply with at most "
                "five short notes (one per line, starting with '- ') that would help with FUTURE tasks: what worked, "
                "what failed and why, where needed information was found. Reply with the notes only.")
MATERIAL_MARK = "TASK RECORD"


class NotesPlugin(BasePlugin):
    name = "notes"

    def __init__(self, memory: "NotesMemory", trace: dict[str, Any] | None = None) -> None:
        self.memory = memory
        self.trace = trace if trace is not None else {}

    def brief(self, task: Any) -> str:
        body = self.memory.text()
        self.trace.update(tokens=approx_tokens(body), budget=self.memory.budget, file_chars=self.memory.size())
        return f"{NOTES_HEAD}\n{body}" if body else ""


class NotesMemory:
    def __init__(self, root: str | Path, budget_tokens: int = 800) -> None:
        self.path = Path(root) / "notes.md"
        self.budget = int(budget_tokens)

    def size(self) -> int:
        return self.path.stat().st_size if self.path.exists() else 0

    def read(self) -> str:
        return self.path.read_text() if self.path.exists() else ""

    def text(self) -> str:
        """The notes file cut to the budget: whole lines from the end (the newest notes survive)."""
        raw = self.read().strip()
        room = self.budget - approx_tokens(NOTES_HEAD + "\n")
        if approx_tokens(raw) <= room:
            return raw
        keep: list[str] = []
        used = approx_tokens("[older notes cut]\n")
        for line in reversed(raw.splitlines()):
            n = approx_tokens(line + "\n")
            if used + n > room:
                break
            keep.append(line)
            used += n
        return "[older notes cut]\n" + "\n".join(reversed(keep))

    def plugin(self, trace: dict[str, Any] | None = None) -> NotesPlugin:
        return NotesPlugin(self, trace)

    @staticmethod
    def material(*, instruction: str, transitions: list[dict[str, Any]], final: str, feedback_text: str,
                 limit: int = 12000) -> str:
        lines = [f"{MATERIAL_MARK}", f"REQUEST: {' '.join(str(instruction).split())[:2000]}"]
        for n, tr in enumerate(transitions):
            args = str(tr.get("args"))[:240]
            obs = " ".join(str(tr.get("observation") or "").split())[:240]
            lines.append(f"ACTION {n + 1}: {tr.get('action')} {args} -> {'ok' if tr.get('ok') else 'ERR'} {obs}")
        text = "\n".join(lines)[:limit]
        return text + f"\nFINAL: {' '.join(str(final).split())[:500]}\nVERDICT: {feedback_text}"

    def update(self, llm: Any, *, episode: str, instruction: str, transitions: list[dict[str, Any]], final: str,
               feedback_text: str, max_tokens: int = 400) -> dict[str, Any]:
        """One learner call; its reply is appended under a heading. An API failure appends nothing."""
        mat = self.material(instruction=instruction, transitions=transitions, final=final,
                            feedback_text=feedback_text)
        try:
            res = llm.chat([{"role": "system", "content": NOTES_SYSTEM}, {"role": "user", "content": mat}],
                           purpose="notes", max_tokens=max_tokens, meta={"episode": episode})
        except Exception as ex:  # noqa: BLE001 -- recorded, never hidden
            return {"appended": False, "error": f"{type(ex).__name__}: {ex}"[:300]}
        note = str(getattr(res, "text", "") or "").strip()
        if not note:
            return {"appended": False, "error": "empty reply"}
        block = f"## {episode}\n{note}\n\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, block.encode())
        finally:
            os.close(fd)
        return {"appended": True, "chars": len(block), "file_chars": self.size()}


class ScriptedNotesLearner:
    """Deterministic fake of the notes learner (tests; no API): one note built from the material it is shown."""

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, Any]], **kw: Any) -> Any:
        from swm.llm import ChatResult, Usage  # noqa: PLC0415
        self.calls += 1
        mat = str(messages[-1].get("content", ""))
        acts = [ln for ln in mat.splitlines() if ln.startswith("ACTION ")]
        errs = [ln for ln in acts if "-> ERR" in ln]
        verdict = mat.rsplit("VERDICT:", 1)[-1].strip()
        ok = "NOT" not in verdict
        text = f"- {len(acts)} tool calls, {len(errs)} failed; the task {'passed' if ok else 'did not pass'}."
        if errs:
            name = errs[-1].split(":", 1)[1].split()[0]
            text += f"\n- {name} failed last time: check its arguments before calling it."
        return ChatResult(text, "", Usage(prompt_tokens=len(mat) // 4, completion_tokens=len(text) // 4, calls=1),
                          {"choices": [{"message": {"content": text}}]}, [])


__all__ = ["MATERIAL_MARK", "NOTES_HEAD", "NOTES_SYSTEM", "NotesMemory", "NotesPlugin", "ScriptedNotesLearner"]
