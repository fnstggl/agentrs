"""Task loading. The learner only ever receives a `Task`: demo pairs and test INPUTS (plus, for experience tasks,
optional alternative demonstration sets). Generator metadata (concept/layout/selector/action), task ids' semantics
and test outputs are kept out of it; scoring code reads test outputs separately via `test_outputs`."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .grid import DT

CA100 = Path("/home/user/carc/ca100")


def opaque(tid: str) -> str:
    """Opaque handle for a task id (benchmark ids embed concept names; the learner only ever sees this hash)."""
    return "t" + hashlib.sha256(tid.encode()).hexdigest()[:12]


@dataclass
class Task:
    uid: str                                  # opaque handle (bookkeeping only, never a feature)
    demo_in: list
    demo_out: list
    test_in: list
    alt_demos: list = field(default_factory=list)   # list of support sets, each a list of (in, out)

    def colors(self) -> set:
        s = set()
        for g in self.demo_in + self.demo_out + self.test_in:
            s |= set(np.unique(g).tolist())
        return s


def _g(a):
    return np.asarray(a, dtype=DT)


class TaskStore:
    def __init__(self, root: Path = CA100, alt: bool = True):
        self._raw = json.loads((root / "tasks.json").read_text())
        self.split = json.loads((root / "ws_split.json").read_text())
        p = root / "ws_alt_supports.json"
        self._alt = json.loads(p.read_text()) if (alt and p.exists()) else {}

    def task(self, tid: str, with_alt: bool = False) -> Task:
        r = self._raw[tid]
        alt = []
        if with_alt:
            for sup in self._alt.get(tid, []):
                alt.append([(_g(i), _g(o)) for i, o in sup])
        return Task(opaque(tid), [_g(i) for i, _ in r["train"]], [_g(o) for _, o in r["train"]],
                    [_g(i) for i, _ in r["test"]], alt)

    def test_outputs(self, tid: str) -> list:
        """SCORING ONLY."""
        return [_g(o) for _, o in self._raw[tid]["test"]]

    def meta(self, tid: str) -> dict:
        """ANALYSIS ONLY (generator metadata); never passed to the learner."""
        r = self._raw[tid]
        return {k: r[k] for k in ("concept", "layout", "selector", "action") if k in r}
