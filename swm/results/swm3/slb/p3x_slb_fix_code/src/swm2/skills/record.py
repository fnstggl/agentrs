"""The skill record (P2_skills_diagnosis §4.1) and its status state machine (§4.4).

A ``SkillRecord`` is one *version* of one skill. It is stored in the knowledge repository as
``Entry(kind="skill", payload=record.to_payload(), payload_type=PAYLOAD_TYPE)`` (see library.py), one entry per
version (``s-<name>-v<version>``), so an admitted version is never overwritten in place by an unverified one.

Status ladder (only ``SkillLibrary`` changes status, and only along ``TRANSITIONS``):

    candidate --S+L1--> admitted_L1 --L2 (>=2 other instances)--> admitted_L2 --L3 (k uses)--> trusted
        |                   |                                         |                          |
        +-------------------+------------- failure in use ------------+----------> suspect <------+
    any --(third repair, or superseded, or held forever)--> retired

Evidence is per version (a version bump resets it; SkillWeaver knowledge_base.py:205-207, MIT). The repairs counter
and retirement on the third failure follow hermit's agenda.md:45-50 (Apache-2.0). See NOTICE.
"""
from __future__ import annotations

import dataclasses
import hashlib
import time
from typing import Any

PAYLOAD_TYPE = "skills.record/1"

STATUSES = ("candidate", "admitted_L1", "admitted_L2", "trusted", "suspect", "retired")
ADMITTED = ("admitted_L1", "admitted_L2", "trusted")
LEVEL_RANK = {"candidate": 0, "admitted_L1": 1, "admitted_L2": 2, "trusted": 3}

TRANSITIONS: dict[str, frozenset[str]] = {
    "candidate": frozenset({"admitted_L1", "retired"}),
    "admitted_L1": frozenset({"admitted_L2", "suspect", "retired"}),
    "admitted_L2": frozenset({"trusted", "suspect", "retired"}),
    "trusted": frozenset({"suspect", "retired"}),
    # a suspect skill that passes its regression cases again returns to the level its evidence supports
    "suspect": frozenset({"admitted_L1", "admitted_L2", "trusted", "retired"}),
    "retired": frozenset(),
}

# knowledge-repository Entry.status for each skill status (the repo's vocabulary is fixed). Candidates and suspects
# are stored as "retired" so that the knowledge plugin's catalogue and pull tool never serve them to the executor
# (the repository serves hypothesis / confirmed / contradicted entries); the real status is the record's own
# ``status`` (payload) and ``Entry.meta["skill_status"]``. Only admitted versions are served (as "confirmed").
ENTRY_STATUS = {"candidate": "retired", "admitted_L1": "confirmed", "admitted_L2": "confirmed",
                "trusted": "confirmed", "suspect": "retired", "retired": "retired"}

ROUTES = ("skip", "advise", "execute")
L3_USES_FOR_TRUSTED = 3          # pre-registered k (diagnosis §4.4)
MAX_REPAIRS = 3                  # the third repair retires (hermit agenda.md:45-50)
L2_MIN_INSTANCES = 2


class StatusError(ValueError):
    pass


def check_transition(old: str, new: str) -> None:
    if old not in TRANSITIONS or new not in STATUSES:
        raise StatusError(f"unknown status {old!r} -> {new!r}")
    if new not in TRANSITIONS[old]:
        raise StatusError(f"illegal status transition {old} -> {new} (allowed: {sorted(TRANSITIONS[old])})")


def code_digest(code: str) -> str:
    return hashlib.sha256(code.strip().encode()).hexdigest()


@dataclasses.dataclass
class Effect:
    """One environment action the skill may take (static extraction, confirmed by the broker log)."""
    key: str                      # capability: "METHOD host/path-template" ({} = text inside one segment) or a tool name
    method: str = ""              # HTTP method, or "" for a plain tool
    url_template: str = ""
    catalogue_id: str = ""        # agent-visible endpoint id it grounds to ("" = not grounded)
    body_fields: list[str] = dataclasses.field(default_factory=list)   # top-level body keys known statically
    write: bool = False
    post_kind: str = ""           # for writes: "readback" (agent-visible read-back exists) | "request-equivalence"
    via: str = ""                 # "" = the skill's own call; else the component skill it comes from


@dataclasses.dataclass
class RegressionCase:
    """An instance the skill was (or must be) replayed on, with the reference it must reproduce."""
    case_id: str
    instance_ref: str             # environment instance (AB: dev task name) -- reset to a fresh copy for every run
    args: dict[str, Any]
    level: str = "L1"             # "L1" (source instance) | "L2" (another instance)
    source: str = ""              # where args/reference come from: "trace:<trace_id>#<steps>" | "proposer:<call id>"
    arg_provenance: dict[str, str] = dataclasses.field(default_factory=dict)   # param -> where the value was found
    expected_requests: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # normalised reference writes
    require_all: bool = True      # every reference write must be reproduced (unit), or only skill writes ⊆ reference
    expected_readbacks: list[str] = dataclasses.field(default_factory=list)  # probe ids that must hold
    env_fingerprint: str = ""     # digest of the agent-visible catalogue (+ pinned clock, if any) at recording time
    # SWM3 thick skills: the REPLAY reference of a read-only (gather) skill -- every successful read the agent made
    # on this real instance ({"op", "args", "sha": digest of the observation, "core": bool}; compile.expected_reads).
    # A case that carries it is judged by admission.replay_reads instead of by a reference write.
    expected_reads: list[dict[str, Any]] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class EvidenceItem:
    level: str                    # "S" | "L1" | "L2" | "L3" | "C" (SWM3: the contract rung)
    case: str                     # case id or "" (S)
    verdict: str                  # "pass" | "fail" | "inconclusive"
    reasons: list[str] = dataclasses.field(default_factory=list)
    run_id: str = ""
    ts: float = dataclasses.field(default_factory=time.time)
    detail: dict[str, Any] = dataclasses.field(default_factory=dict)   # agent-visible facts behind the verdict
    audit: dict[str, Any] = dataclasses.field(default_factory=dict)    # AUDIT CHANNEL ONLY (harness diff); never read
                                                                       # by any admission decision


@dataclasses.dataclass
class Provenance:
    """Who made this version. ``SkillLibrary`` rejects a record whose provenance does not verify."""
    learner_run: str = ""
    source_transitions: list[str] = dataclasses.field(default_factory=list)   # "trace:<id>#<step>"
    llm_call_ids: list[str] = dataclasses.field(default_factory=list)
    kind: str = ""                # "llm" (swm2 synthesis/repair call log) | "v1_artifact" (v1 learner output on disk)
                                  # | "derived" (deterministic transform of a verified parent)
                                  # | "compiled" (SWM3: template code of a declarative spec mined from captured
                                  #   traces; ``transform`` names the compiler, ``meta["compiled"]`` holds the spec)
    parent: str = ""              # record id of the parent version (derived / repaired)
    transform: str = ""           # e.g. "dictify_bodies", "anti_unify", "repair"
    artifact: str = ""            # v1_artifact: path of the v1 store file holding the code
    origin: str = ""              # "live" (the call went to a real swm.llm.LLMClient) | "fake" (a scripted stand-in:
                                  # mechanics only, never evidence) | "" (unknown: treated as not evidence)


@dataclasses.dataclass
class LiteralInfo:
    value: str
    cls: str                      # "observation" | "label" | "instruction" | "catalogue" | "agent-arg" | "syntax" | "unseen"
    where: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class SkillRecord:
    name: str
    version: int
    code: str
    doc: str = ""
    signature: dict[str, Any] = dataclasses.field(default_factory=dict)    # signature.Signature.to_dict()
    tool_schema: dict[str, Any] = dataclasses.field(default_factory=dict)  # JSON schema of the arguments
    effects: list[Effect] = dataclasses.field(default_factory=list)
    pre: list[str] = dataclasses.field(default_factory=list)                # require(...) messages / conditions
    post: list[str] = dataclasses.field(default_factory=list)               # check(...) messages / conditions
    post_kind: str = "none"       # "readback" | "request-equivalence" | "mixed" | "none" (read-only skill)
    uses: list[str] = dataclasses.field(default_factory=list)               # component skills (composition)
    unit_key: str = ""            # discovery key of the unit it was synthesised from
    regression_cases: list[RegressionCase] = dataclasses.field(default_factory=list)
    evidence: list[EvidenceItem] = dataclasses.field(default_factory=list)
    status: str = "candidate"
    status_before_suspect: str = ""
    route_default: str = "skip"
    repairs: int = 0
    uses_ok: int = 0              # L3 successes of this version
    uses_failed: int = 0
    provenance: Provenance = dataclasses.field(default_factory=Provenance)
    literals: list[LiteralInfo] = dataclasses.field(default_factory=list)
    gate: dict[str, Any] = dataclasses.field(default_factory=dict)          # last static-gate report
    holds: list[str] = dataclasses.field(default_factory=list)              # reasons the candidate may not advance
    created: float = dataclasses.field(default_factory=time.time)
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)
    # SWM3: the first-class contract (skill_contract.py: typed parameters, capabilities, pre / postconditions,
    # effects, invariants, failure modes, dependencies, interface hash, provenance, validation history), versioned
    # and serialised with the record; and the lifecycle events (lifecycle.py), appended by SkillLibrary only
    contract: dict[str, Any] = dataclasses.field(default_factory=dict)
    history: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    # -------------------------------------------------------------------------------------------- identity
    @property
    def record_id(self) -> str:
        return record_id(self.name, self.version)

    @property
    def digest(self) -> str:
        return code_digest(self.code)

    @property
    def contract_digest(self) -> str:
        """Digest of the contract's normative part ("" without a contract); see skill_contract.contract_digest."""
        if not self.contract:
            return ""
        from .skill_contract import contract_digest
        return contract_digest(self.contract)

    @property
    def full_digest(self) -> str:
        """Code + contract: what a listing pins and what the component digest covers (SWM3)."""
        if not self.contract:
            return self.digest
        return hashlib.sha256((self.digest + ":" + self.contract_digest).encode()).hexdigest()

    @property
    def admitted(self) -> bool:
        return self.status in ADMITTED

    @property
    def level(self) -> str:
        return self.status if self.status in LEVEL_RANK else self.status_before_suspect or self.status

    def writes(self) -> list[Effect]:
        return [e for e in self.effects if e.write]

    def evidence_at(self, level: str, verdict: str = "pass") -> list[EvidenceItem]:
        return [e for e in self.evidence if e.level == level and e.verdict == verdict]

    def l2_instances_passed(self) -> set[str]:
        by_id = {c.case_id: c for c in self.regression_cases}
        return {by_id[e.case].instance_ref for e in self.evidence_at("L2") if e.case in by_id}

    # -------------------------------------------------------------------------------------------- (de)serialise
    def to_payload(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_payload(cls, d: dict[str, Any]) -> "SkillRecord":
        d = dict(d)
        d["effects"] = [Effect(**x) for x in d.get("effects") or []]
        d["regression_cases"] = [RegressionCase(**x) for x in d.get("regression_cases") or []]
        d["evidence"] = [EvidenceItem(**x) for x in d.get("evidence") or []]
        d["provenance"] = Provenance(**(d.get("provenance") or {}))
        d["literals"] = [LiteralInfo(**x) for x in d.get("literals") or []]
        return cls(**d)

    def brief(self) -> str:
        """One catalogue line (knowledge-repo brief, <= 300 chars, one line)."""
        first = " ".join((self.doc or self.name).split())
        txt = f"skill {self.name}: {first}"
        return txt[:290].rstrip()

    def evidence_summary(self) -> str:
        """What the executor is told about this skill's evidence (never 'tested' without evidence)."""
        l1 = len(self.evidence_at("L1"))
        l2 = len(self.l2_instances_passed())
        parts = [f"status {self.status}"]
        if l1:
            parts.append(f"replayed on its source instance ({l1} case(s)) with request equivalence")
        if l2:
            parts.append(f"replayed on {l2} other instance(s)")
        if self.uses_ok:
            parts.append(f"{self.uses_ok} verified use(s)")
        kinds = {e.post_kind for e in self.writes()}
        if "request-equivalence" in kinds:
            parts.append("some effects cannot be read back (checked by request equivalence only)")
        elif "readback" in kinds:
            parts.append("effects verified by read-back")
        return "; ".join(parts)


def read_only(rec: "SkillRecord") -> bool:
    """SWM3 thick skills: a record that may make NO write -- declared a gather skill (``meta["read_only"]``), or one
    whose statically extracted effects hold no write. The broker of every run of such a record refuses writes."""
    return bool(rec.meta.get("read_only")) or (bool(rec.effects) and not rec.writes())


def record_id(name: str, version: int) -> str:
    return f"s-{name.replace('_', '-')}-v{int(version)}"


def route_for(rec: SkillRecord) -> str:
    """Default route from evidence alone (diagnosis §4.4); applicability (pre on observable state) refines
    'execute' to 'advise' at use time (routing.py)."""
    if rec.status in ("candidate", "suspect", "retired"):
        return "skip"
    if rec.status == "admitted_L1":
        return "advise"
    if rec.status == "admitted_L2":
        # write-only effects (request equivalence only) stay at advise until L3 use evidence exists
        if any(e.post_kind == "request-equivalence" for e in rec.writes()):
            return "advise"
        return "execute"
    if rec.status == "trusted":
        return "execute"
    return "skip"


__all__ = ["PAYLOAD_TYPE", "STATUSES", "ADMITTED", "TRANSITIONS", "ENTRY_STATUS", "ROUTES", "L3_USES_FOR_TRUSTED",
           "MAX_REPAIRS", "L2_MIN_INSTANCES", "StatusError", "check_transition", "code_digest", "Effect",
           "RegressionCase", "EvidenceItem", "Provenance", "LiteralInfo", "SkillRecord", "record_id", "route_for", "read_only"]
