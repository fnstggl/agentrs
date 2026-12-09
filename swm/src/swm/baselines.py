"""Comparison memories that share the agent loop with the SWM so only the memory differs.

* ``NoMemory``          -- condition A: frozen model, nothing persists.
* ``NotesMemory``       -- condition B: Markdown "memory notes" (the NeoCognition baseline): after every episode the
                           model appends lessons to a notes file; the whole file goes into the prompt (expansive).
                           ``consolidate_every`` > 0 gives B' -- the fairer variant that periodically rewrites the
                           notes into a bounded document (so the comparison is not against a straw man).
* ``EpisodicRAG``       -- condition C: stores each episode's summary + outcome + feedback; retrieves the top-k
                           most similar past episodes (BM25) into the prompt.

All of them receive exactly the same post-episode information as the SWM learner (episode trace, outcome,
feedback), so feedback richness is matched across conditions.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .agent import Episode, Task
from .learner import Outcome
from .llm import LLMClient, Usage
from .store import approx_tokens, tokenize


class Memory:
    name = "base"

    def __init__(self) -> None:
        self.usage = Usage()
        self.episodes = 0
        self.log: list[dict[str, Any]] = []

    def context(self, task: Task) -> str:
        return ""

    def learn(self, ep: Episode, outcome: Outcome) -> dict[str, Any]:
        self.episodes += 1
        return {"episode": ep.task.id, "cost_usd": 0.0, "size_tokens": self.size_tokens()}

    def size_tokens(self) -> int:
        return 0

    def save(self, directory: Path) -> None:
        pass


class NoMemory(Memory):
    name = "none"


NOTES_PROMPT = """You keep a Markdown notes file of lessons for doing this job better next time. Here is the latest episode.
Write NEW notes (bullet points) worth remembering: what worked, mistakes to avoid, how the tools behave, what the
reviewer/customer expects. Do not repeat notes that are already in the file.

CURRENT NOTES FILE:
{notes}

EPISODE:
{episode}
OUTCOME: {outcome}
FEEDBACK: {feedback}

Reply with only the new bullet points (Markdown), or "NONE"."""

NOTES_REWRITE_PROMPT = """Rewrite this Markdown notes file into a concise, well-organised version of at most {limit} words that keeps
every distinct lesson (including rare exceptions) and removes repetition.

NOTES FILE:
{notes}

Reply with only the rewritten notes."""


class NotesMemory(Memory):
    name = "notes"

    def __init__(self, llm: LLMClient, consolidate_every: int = 0, word_limit: int = 1200) -> None:
        super().__init__()
        self.llm = llm
        self.notes = ""
        self.consolidate_every = consolidate_every
        self.word_limit = word_limit
        if consolidate_every:
            self.name = "notes_consolidated"

    def context(self, task: Task) -> str:
        if not self.notes.strip():
            return ""
        return "## Your notes from past episodes\n" + self.notes

    def learn(self, ep: Episode, outcome: Outcome) -> dict[str, Any]:
        self.episodes += 1
        before = self.usage.cost_usd
        oc = "PASSED" if outcome.success else ("FAILED" if outcome.success is False else "UNKNOWN")
        prompt = NOTES_PROMPT.format(notes=self.notes or "(empty)", episode=ep.summary_text()[:16000], outcome=oc,
                                     feedback=outcome.feedback[:3000] or "none")
        added = ""
        try:
            res = self.llm.chat([{"role": "user", "content": prompt}], purpose="learn_notes", max_tokens=3000,
                                meta={"episode": ep.task.id})
            self.usage.add(res.usage)
            added = res.text.strip()
        except Exception as e:  # noqa: BLE001
            self.log.append({"episode": ep.task.id, "error": str(e)})
        if added and added.upper() != "NONE":
            self.notes = (self.notes + f"\n<!-- after {ep.task.id} -->\n" + added).strip()
        rewritten = False
        if self.consolidate_every and self.episodes % self.consolidate_every == 0 and self.notes:
            try:
                res = self.llm.chat([{"role": "user", "content": NOTES_REWRITE_PROMPT.format(
                    notes=self.notes, limit=self.word_limit)}], purpose="consolidate_notes", max_tokens=4000)
                self.usage.add(res.usage)
                if res.text.strip():
                    self.notes = res.text.strip()
                    rewritten = True
            except Exception as e:  # noqa: BLE001
                self.log.append({"episode": ep.task.id, "error": str(e)})
        rec = {"episode": ep.task.id, "cost_usd": self.usage.cost_usd - before, "added": added[:2000],
               "rewritten": rewritten, "size_tokens": self.size_tokens()}
        self.log.append(rec)
        return rec

    def size_tokens(self) -> int:
        return approx_tokens(self.notes) if self.notes else 0

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "notes.md").write_text(self.notes)


class EpisodicRAG(Memory):
    name = "rag"

    def __init__(self, k: int = 3, max_chars: int = 2500) -> None:
        super().__init__()
        self.k = k
        self.max_chars = max_chars
        self.items: list[dict[str, Any]] = []

    def context(self, task: Task) -> str:
        if not self.items:
            return ""
        q = tokenize(task.instruction + " " + task.context)
        docs = [tokenize(it["key"]) for it in self.items]
        n = len(docs)
        avgdl = sum(map(len, docs)) / n
        df = Counter(t for d in docs for t in set(d))
        scored = []
        for it, d in zip(self.items, docs):
            tf = Counter(d)
            s = sum(math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * 2.2 /
                    (tf[t] + 1.2 * (0.25 + 0.75 * len(d) / avgdl)) for t in q if t in tf)
            scored.append((s, it))
        scored.sort(key=lambda x: -x[0])
        parts = ["## Similar past episodes (your own experience)"]
        for _, it in scored[: self.k]:
            parts.append(it["text"][: self.max_chars])
        return "\n\n".join(parts)

    def learn(self, ep: Episode, outcome: Outcome) -> dict[str, Any]:
        self.episodes += 1
        oc = "PASSED" if outcome.success else ("FAILED" if outcome.success is False else "UNKNOWN")
        text = ep.summary_text(200) + f"\nOUTCOME: {oc}\nFEEDBACK: {outcome.feedback[:1500]}"
        self.items.append({"key": ep.task.instruction + " " + ep.task.context, "text": text})
        rec = {"episode": ep.task.id, "cost_usd": 0.0, "size_tokens": self.size_tokens()}
        self.log.append(rec)
        return rec

    def size_tokens(self) -> int:
        return sum(approx_tokens(it["text"]) for it in self.items)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "episodes.jsonl").write_text("\n".join(json.dumps(i) for i in self.items))
