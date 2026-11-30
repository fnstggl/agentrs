"""CAM Reuse - the common experience contract shared by every learner in this architecture.

One :class:`Step` is one decision: the state the agent acted in, the complete candidate set it chose from (with the
actual semantics of every candidate), what it executed, how the behaviour policy produced it, what happened next,
and every piece of feedback that arrived about it (immediate, delayed, independently verified). Steps are grouped in
episodes (one objective attempt) and lifetimes (one persistent learner).

Design rules (CAM_REUSE.md section 4):

* ``source`` keeps real interaction, observational data and imagined transitions apart. Imagined steps are never
  written to the store; the field exists so a learner that logs model rollouts must say so.
* Actions are identified by their canonical text, never by their position in a candidate list. The candidate set is
  stored with every step because it is state-dependent in general.
* Behaviour-policy information is stored in the form each learner needs: candidate probabilities for scoring
  policies, token-level log-probabilities of the generated completion for language-model policies.
* Feedback that arrives later is appended (``feedback`` table) and never rewrites the step.

The CAM Live record classes (``cam_live.contracts``) are reused where they fit: ``ActionSpec`` is the executable
action, and :func:`to_cam_live_record` converts a step into CAM Live's ``ExperienceRecord`` so CAM Live's tools can
read CAM Reuse experience (and the other way round for historical data).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

SOURCES = ("real", "observational", "imagined")


@dataclass
class Candidate:
    """One executable action the agent could take in this state."""
    text: str                                   # canonical text (semantic identity of the action)
    op: str = ""
    args: Dict[str, Any] = field(default_factory=dict)
    provenance: str = ""                        # who proposed it: "walker" | "ornith" | "skill" | ...


@dataclass
class Behaviour:
    """How the executed action was produced. Learners check ``policy`` before using off-policy corrections."""
    policy: str                                 # e.g. "ornith-frozen", "ornith-lora@v3", "arrow@v12", "random"
    version: str = ""
    probs: List[float] = field(default_factory=list)       # probability of every candidate (scoring policies)
    generated: str = ""                         # raw completion (language-model policies)
    prompt_sha256: str = ""
    token_logprobs: List[float] = field(default_factory=list)   # log p of each generated token under the policy
    temperature: float = 1.0
    explore: str = ""                           # "" | "epsilon" | "experiment" | ...


@dataclass
class Feedback:
    """Anything learned about a step after it was taken (asynchronous / delayed / verified)."""
    kind: str                                   # "reward" | "verified" | "reading" | "note"
    value: float = 0.0
    text: str = ""
    verified: bool = False                      # issued by an independent verifier, not by the learner
    ts: float = 0.0
    source: str = ""


@dataclass
class Step:
    lifetime: str
    episode: str
    t: int                                      # decision index inside the episode
    objective: str                              # objective text, verbatim
    env: str                                    # environment id, e.g. "servicelab:w3"
    obs: str                                    # observation text the decision was made on (latest result)
    candidates: List[Candidate]
    action: int                                 # index into candidates of the executed action
    behaviour: Behaviour
    next_obs: str = ""
    status: str = ""                            # environment status of the executed action ("ok" | "failed")
    failure_class: str = ""
    reward: float = 0.0                         # immediate verified reward
    done: bool = False                          # episode ended after this step
    achieved: bool = False                      # objective verified achieved at this step
    source: str = "real"
    authorization: str = ""                     # the environment / authorization boundary the step ran under
    predictions: Dict[str, Any] = field(default_factory=dict)   # what the learner predicted before acting
    model: Dict[str, str] = field(default_factory=dict)         # backbone id+rev, learner checkpoint, code commit
    ts: float = field(default_factory=time.time)
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def executed(self) -> Candidate:
        return self.candidates[self.action]

    def __post_init__(self) -> None:
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}: {self.source!r}")
        if not 0 <= self.action < len(self.candidates):
            raise ValueError("action index outside the candidate set")

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Step":
        d = dict(d)
        d["candidates"] = [Candidate(**c) for c in d["candidates"]]
        d["behaviour"] = Behaviour(**d["behaviour"])
        return cls(**d)


class ExperienceStore:
    """Append-only SQLite store of steps and their later feedback (one file per lifetime or per experiment).

    Imagined steps are refused: model rollouts must not become factual experience."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS steps(id INTEGER PRIMARY KEY, lifetime TEXT, episode TEXT, t INTEGER, env TEXT,
        source TEXT, policy TEXT, reward REAL, done INTEGER, achieved INTEGER, ts REAL, body TEXT,
        UNIQUE(lifetime, episode, t));
    CREATE TABLE IF NOT EXISTS feedback(id INTEGER PRIMARY KEY, step_id INTEGER REFERENCES steps(id), kind TEXT,
        value REAL, verified INTEGER, ts REAL, body TEXT);
    CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
    CREATE INDEX IF NOT EXISTS steps_ep ON steps(lifetime, episode, t);
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    # ------------------------------------------------------------------ writing
    def append(self, step: Step) -> int:
        if step.source == "imagined":
            raise ValueError("imagined transitions are never stored as experience")
        with self._lock:
            cur = self.db.execute(
                "INSERT INTO steps(lifetime, episode, t, env, source, policy, reward, done, achieved, ts, body) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (step.lifetime, step.episode, step.t, step.env, step.source, step.behaviour.policy, step.reward,
                 int(step.done), int(step.achieved), step.ts, step.to_json()))
            self.db.commit()
            return int(cur.lastrowid)

    def add_feedback(self, step_id: int, fb: Feedback) -> None:
        with self._lock:
            self.db.execute("INSERT INTO feedback(step_id, kind, value, verified, ts, body) VALUES (?,?,?,?,?,?)",
                            (step_id, fb.kind, fb.value, int(fb.verified), fb.ts or time.time(),
                             json.dumps(asdict(fb), sort_keys=True)))
            self.db.commit()

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)", (key, json.dumps(value)))
            self.db.commit()

    # ------------------------------------------------------------------ reading
    def meta(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def steps(self, where: str = "", params: Sequence[Any] = ()) -> Iterator[Step]:
        q = "SELECT body FROM steps" + (f" WHERE {where}" if where else "") + " ORDER BY lifetime, episode, t"
        for (body,) in self.db.execute(q, tuple(params)):
            yield Step.from_dict(json.loads(body))

    def episodes(self, where: str = "", params: Sequence[Any] = ()) -> List[List[Step]]:
        out: Dict[tuple, List[Step]] = {}
        for s in self.steps(where, params):
            out.setdefault((s.lifetime, s.episode), []).append(s)
        return [sorted(v, key=lambda s: s.t) for v in out.values()]

    def feedback(self, step_id: int) -> List[Feedback]:
        rows = self.db.execute("SELECT body FROM feedback WHERE step_id=? ORDER BY ts", (step_id,)).fetchall()
        return [Feedback(**json.loads(b)) for (b,) in rows]

    def count(self) -> int:
        return int(self.db.execute("SELECT COUNT(*) FROM steps").fetchone()[0])

    def close(self) -> None:
        self.db.close()


def to_cam_live_record(step: Step, exp_id: Optional[str] = None):
    """Convert a step into CAM Live's ``ExperienceRecord`` (for CAM Live's analysis tools / shared replay)."""
    from cam_live.contracts import ActionSpec, CandidateEvaluation, Decision, ExperienceRecord

    def spec(c: Candidate, i: int) -> ActionSpec:
        return ActionSpec(action_id=f"{c.op}:{i}" if c.op else str(i), operation=c.op or "unknown",
                          target=str(c.args.get("component", "")), arguments=dict(c.args), provenance=c.provenance)

    specs = [spec(c, i) for i, c in enumerate(step.candidates)]
    dec = Decision(decision_id=f"{step.episode}:{step.t}", ts=step.ts, objective_id=step.episode,
                   chosen=specs[step.action], candidates=[CandidateEvaluation(action=s) for s in specs]
                   if _has_action_field() else [], probabilities=list(step.behaviour.probs),
                   chosen_index=step.action, exploration=step.behaviour.explore,
                   model_version=step.behaviour.version)
    return ExperienceRecord(exp_id=exp_id or f"{step.lifetime}:{step.episode}:{step.t}", objective_id=step.episode,
                            decision=dec, goal_text=step.objective, provenance="staging", seq=step.t)


def _has_action_field() -> bool:
    from dataclasses import fields
    from cam_live.contracts import CandidateEvaluation
    return any(f.name == "action" for f in fields(CandidateEvaluation))
