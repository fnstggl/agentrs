"""In-memory model of the artefacts the observatory displays.

A ``Run`` is one learner x seed x stream with a retention matrix in the observatory's canonical orientation:
``R[k, i]`` = independently evaluated score of task/capability ``i`` after training through task ``row_time[k]``
(0-based training index), higher is better (sources that report lower-is-better errors are transformed by their
adapter, and the transform is declared in ``score_note``). ``NaN`` = not evaluated. ``learned_at[i]`` is the training
index at which capability i was trained. ``revised`` marks cells whose ground truth was intentionally revised
(PROTOCOL v1 mask); legacy sources carry no revision mask.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .prov import Src


@dataclass
class Run:
    exp_id: str
    learner: str
    seed: str
    family: str
    R: np.ndarray
    row_time: np.ndarray
    learned_at: np.ndarray
    src: Src
    ptr: str                                  # JSON pointer of R inside the source file ("" for npz)
    revised: Optional[np.ndarray] = None
    diag: Optional[np.ndarray] = None         # score right after learning task i (source field, else None)
    curves: Optional[list] = None             # within-task learning curves (source field)
    fresh_diag: Optional[np.ndarray] = None   # same tasks learned by a fresh learner (source field)
    resources: Optional[list] = None          # per evaluated row (list of dicts) or None
    resources_final: Optional[dict] = None
    privileged: str = ""                      # non-empty: privileged information used (oracle task id, codes, ...)
    extras: dict = field(default_factory=dict)  # name -> (value, pointer) of additional source fields
    stream: str = ""
    completed: bool = True

    @property
    def key(self) -> str:
        return f"{self.exp_id}|{self.learner}|{self.seed}"

    @property
    def T(self) -> int:
        return int(self.R.shape[1])


@dataclass
class Check:
    """One numerical-integrity measurement read from a source file."""
    exp_id: str
    category: str          # bitwise | drift | residual | condition | symmetry | orthogonality | fresh-process | state
    name: str
    scope: str             # what was checked (from the source / adapter description)
    src: Src
    ptr: str               # pointer to the measured value
    criterion: str         # pass rule as declared (source flag or observatory threshold, stated)
    passed: Optional[bool]  # None = no criterion available
    ptr_flag: str = ""     # pointer to a boolean pass flag in the source, when the source declares one
    claimed: bool = True   # True: a guarantee claimed/pre-registered by the team; False: a measured property or an
                           # ablation/baseline configuration (its verdict is shown but never counted as a failure)


@dataclass
class Series:
    """A generic measured series read from a source (growth, mechanism counts, ...)."""
    exp_id: str
    kind: str              # e.g. growth.params, mech.modules
    label: str
    x: list
    y: list
    src: Src
    ptr: str
    seed: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class Experiment:
    id: str
    title: str
    team: str
    kind: str                      # "protocol-v1" | "legacy"
    question: str = ""
    metric: str = ""
    score_note: str = ""
    stream: str = ""
    setting: str = ""
    manifest: Optional[str] = None  # path relative to research root
    report: Optional[str] = None
    status: str = "completed"       # completed | running | failed | registered
    reproduced: Optional[str] = None
    notes: list = field(default_factory=list)
    runs: list = field(default_factory=list)
    checks: list = field(default_factory=list)
    series: list = field(default_factory=list)
    highlight: list = field(default_factory=list)   # learner-name regexes highlighted in comparisons
    regress_tol: float = 0.02
    code_rev: Optional[str] = None  # git revision recorded inside the artefact (if any)

    @property
    def slug(self) -> str:
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in self.id)

    def learners(self) -> list:
        seen = []
        for r in self.runs:
            if r.learner not in seen:
                seen.append(r.learner)
        return seen

    def sources(self) -> list:
        out, seen = [], set()
        for obj in list(self.runs) + list(self.checks) + list(self.series):
            if obj.src.path not in seen:
                seen.add(obj.src.path)
                out.append(obj.src)
        return out


@dataclass
class Collection:
    root: Any
    reg: Any                                 # prov.SourceRegistry
    experiments: dict = field(default_factory=dict)
    registry_rows: list = field(default_factory=list)   # experiments/REGISTRY.jsonl rows (PROTOCOL v1)
    repro: list = field(default_factory=list)            # parsed reviews/repro/*_INDEX.md rows
    repro_files: list = field(default_factory=list)
    inventory: list = field(default_factory=list)        # (path pattern, n files, adapted?, note)
    state_files: list = field(default_factory=list)      # persisted learner state files found (Src)
    warnings: list = field(default_factory=list)

    def add(self, exp: Experiment) -> Experiment:
        if exp.id in self.experiments:
            raise ValueError(f"duplicate experiment id {exp.id}")
        self.experiments[exp.id] = exp
        return exp

    def run(self, key: str) -> Run:
        exp_id, learner, seed = key.split("|", 2)
        for r in self.experiments[exp_id].runs:
            if r.learner == learner and r.seed == seed:
                return r
        raise KeyError(key)

    def all_runs(self):
        for e in self.experiments.values():
            yield from e.runs

    def all_checks(self):
        for e in self.experiments.values():
            yield from e.checks
