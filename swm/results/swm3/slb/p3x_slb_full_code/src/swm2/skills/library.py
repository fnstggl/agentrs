"""The skill library: SkillRecords persisted in the swm2.knowledge repository, with the status state machine and the
provenance check that keeps hand-written skills out (ARCHITECTURE_V2 §6.9; diagnosis §4.1).

Storage: one knowledge ``Entry(kind="skill", payload=record.to_payload(), payload_type="skills.record/1")`` per skill
*version*, id ``s-<name>-v<version>``; every write is one git commit through ``repo.transaction`` (author
"learner"). The entry's ``status`` mirrors the skill status in the repository's vocabulary (admitted_* / trusted ->
confirmed; candidate, suspect and retired -> retired, so the knowledge plugin never serves a skill that is not
admitted; the real status is in the payload and ``meta.skill_status``); ``brief`` is the catalogue line the
runtime retrieves by; ``derived_from`` lists the source transitions; ``evidence_for`` / ``evidence_against`` hold
evidence ids. A superseded version is retired with ``superseded_by`` (nothing is deleted).

Provenance (``verify_provenance``) -- a record enters the library (``propose``) and is promoted (``set_status`` to an
admitted level) only if all of these hold:
* ``learner_run`` and ``source_transitions`` are non-empty;
* kind ``llm``: every ``llm_call_ids`` entry resolves in the LLM call log, with status ok and a skill-learning
  purpose, the call's ``learner_run`` equals the record's, its line is intact in the log's hash chain
  (``LLMCallLog.chain``), and the record's code is (after whitespace / AST normalisation) one of the programs in
  those outputs; AND the call is in the cost ledger of ``swm.llm.LLMClient`` (``LedgerIndex.match``: one row with
  its nonce, run id, purpose, token counts, prompt digest and top-level ``response_sha256`` equal to
  ``LLMClient.response_sha256`` of the logged text; no other logged call, of any status, claims that row) -- review
  fix 2 and review 2 fix 4. A record written before the hash chain started is "unverifiable": no credit.
  The only exception is mechanics mode (``allow_fake=True``, set by tests and fake-LLM runs): a call AND a record
  that both say ``origin: "fake"`` are accepted without a ledger row; such a skill never counts as learned
  (``component.evidence_report`` counts only ledger-verified "live" records);
* kind ``derived``: the parent record is in the library with verified provenance, the transform is a known
  deterministic one, and re-applying it to the parent's code reproduces this code exactly;
* kind ``v1_artifact`` (the LLM-written skills of the v1 pilot): UNVERIFIABLE in production (review 3, R10: the
  store and ledger paths are named by the record itself, so a forged store and ledger line passed). Only in
  mechanics mode (``allow_fake=True``) is it accepted, never as learned: the v1 store file holds a skill of this
  name with this exact code, and the v1 cost ledger holds that run's ``learn_skills`` call at the skill's creation
  second. The other kinds are verified only against the library's own call log and cost ledger (fixed at open).
A record with any other provenance -- in particular none -- is refused with ``ProvenanceError``.

Audit round 2 (SK-01): an admitted status is DERIVED at every read (``status_errors``), never trusted as stored. A
record counts as admitted only if (a) its lifecycle history is an intact hash chain from the proposal through every
rung, with legal transitions and reasons, ending in the stored status and naming the digest of the current contract;
(b) every passing evidence item resolves -- in every mode, ``allow_fake`` included -- to a line of the append-only
run log (``anchor.RunLog``: run id, backend, case id, broker-log digest) that verifies and whose digest matches;
(c) that line is a run of this record id and this code digest; (d) provenance verifies; (e) the record's integrity
anchor verifies (an HMAC over the stored payload under a key kept OUTSIDE the system root); (f) its contract is one
that a recorded contract-rung run passed. ``set_status`` applies the same derivation before it stores an admitted
level. A record that fails is not listed, not executed and never the base of a library write; ``heal`` puts back the
last state the library itself wrote, ``admission.migrate_unverified`` re-validates what has none (legacy records, a
library moved from another machine). The threat model is stated in anchor.py.

Admission is protocol-enforced as in hermit's capabilities.py (only admitted tools are discoverable; invoke re-checks
admission; Apache-2.0, see NOTICE): ``admitted()`` is the only list the runtime plugin reads.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from swm.llm import extract_json
from swm2.knowledge import Entry, Repository, Scope

from .llmlog import LedgerIndex, LLMCallLog
from . import anchor as _anchor
from . import lifecycle
from .record import (ADMITTED, ENTRY_STATUS, L2_MIN_INSTANCES, L3_USES_FOR_TRUSTED, LEVEL_RANK, PAYLOAD_TYPE,
                     EvidenceItem, SkillRecord, StatusError, check_transition, code_digest, record_id, route_for)

SKILL_PURPOSES = ("skill_synthesize", "skill_repair")
SERVE_FIELD, SERVE_ON, SERVE_OFF = "skills", "on", "off"   # Scope.where of every skill entry; see _entry


class ProvenanceError(ValueError):
    pass


def _norm_code(code: str) -> str:
    try:
        return ast.unparse(ast.parse(code.strip()))
    except SyntaxError:
        return code.strip()


def programs_in_output(text: str) -> list[str]:
    """Every program an LLM output proposes: ``code`` (or SkillWeaver's ``python_code``) strings anywhere in its
    JSON, and fenced python blocks. A program still has to appear verbatim (after normalisation) in the logged
    output to verify."""
    out: list[str] = []
    try:
        data = extract_json(text)
    except ValueError:
        data = None

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("code", "python_code") and isinstance(v, str):
                    out.append(v)
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(data)
    out += re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", flags=re.S)
    return out


# deterministic transforms a derived record may come from: name -> fn(parent_code) -> code
def _dictify(code: str) -> str:
    from .dialect import dictify_bodies
    return dictify_bodies(code)[0]


TRANSFORMS: dict[str, Callable[[str], str]] = {"dictify_bodies": _dictify}


class SkillLibrary:
    def __init__(self, repo: Repository, call_log: LLMCallLog | None = None, *, author: str = "learner",
                 v1_ledger: str | Path | None = None, ledger: str | Path | LedgerIndex | None = None,
                 allow_fake: bool = False, anchor_key: str | Path | bytes | None = None,
                 run_log: str | Path | None = None):
        # audit round 2 (SK-01): the integrity anchor (anchor.py). ``anchor_key``: the key bytes, or the path of the
        # key file (default: SWM_SKILLS_ANCHOR_KEY, else the user's state directory -- never inside the system
        # root); ``run_log``: the append-only log of validation runs (default: next to the LLM call log, else next
        # to the repository)
        self._anchor_key_src = anchor_key
        self._key_bytes: bytes | None = anchor_key if isinstance(anchor_key, (bytes, bytearray)) else None
        self._run_log_path = Path(run_log) if run_log else None
        self._runs: _anchor.RunLog | None = None
        self.repo = repo
        self.call_log = call_log
        self.author = author
        self.v1_ledger = Path(v1_ledger) if v1_ledger else None
        self.ledger = ledger if isinstance(ledger, LedgerIndex) else LedgerIndex(ledger)
        self.allow_fake = bool(allow_fake)
        self._claims_key: tuple | None = None
        self._claims: dict[int, str] = {}
        self._status_cache: dict[str, list[str]] = {}

    @classmethod
    def open(cls, root: str | Path, call_log: str | Path | LLMCallLog | None = None, **kw: Any) -> "SkillLibrary":
        root = Path(root)
        repo = Repository.open(root) if (root / "repo.json").exists() else Repository.init(root)
        log = call_log if isinstance(call_log, LLMCallLog) or call_log is None else LLMCallLog(call_log)
        return cls(repo, log, **kw)

    # -------------------------------------------------------------------------------------------- integrity anchor
    def _data_dir(self) -> Path:
        if self.call_log is not None and getattr(self.call_log, "path", None) is not None:
            return Path(self.call_log.path).parent
        return Path(self.repo.root).parent

    @property
    def _key(self) -> bytes:
        if self._key_bytes is None:
            roots = [Path(self.repo.root)]
            if self.call_log is not None and getattr(self.call_log, "path", None) is not None:
                roots.append(Path(self.call_log.path).parent)      # the data directory of the system root
            self._key_bytes = bytes(_anchor.load_key(self._anchor_key_src, forbid_under=roots))
        return self._key_bytes

    @property
    def runs(self) -> "_anchor.RunLog":
        """The append-only run log (anchor.RunLog): validation runs and settled uses, each line MACed."""
        if self._runs is None:
            self._runs = _anchor.RunLog(self._run_log_path or (self._data_dir() / _anchor.RUN_LOG_NAME), self._key)
        return self._runs

    def record_run(self, rec: SkillRecord, *, level: str, case: str = "", verdict: str, backend: str = "",
                   run_id: str = "", log: Any = None, log_digest: str = "",
                   detail: dict[str, Any] | None = None) -> dict[str, Any]:
        """Append one run of ``rec`` to the run log. Called by the code that RAN it (admission.Validator cases, the
        static gate, the contract rung, maintain.record_use) -- never with a verdict taken from stored data."""
        return self.runs.append(record_id=rec.record_id, code_digest=rec.digest, level=level, case=case,
                                verdict=verdict, backend=backend, run_id=run_id, log=log, log_digest=log_digest,
                                detail=detail)

    def attest(self, rec: SkillRecord, item: EvidenceItem, *, log: Any = None, log_digest: str = "",
               backend: str = "", detail: dict[str, Any] | None = None) -> EvidenceItem:
        """Record the run behind an evidence item and tie the item to it (``detail["run"] = {id, log_digest}``)."""
        row = self.record_run(rec, level=item.level, case=item.case, verdict=item.verdict, backend=backend,
                              run_id=item.run_id, log=log, log_digest=log_digest, detail=detail)
        item.detail = {**(item.detail or {}), "run": {"id": row["id"], "log_digest": row["log_digest"]}}
        return item

    def resolve_evidence(self, rec: SkillRecord, item: EvidenceItem) -> tuple[dict[str, Any] | None, str]:
        """(the verified run-log row behind ``item``, "") or (None, why the item does not count): the row must
        exist, verify under the anchor key, be a run of THIS record and THIS code, of the item's level, case and
        verdict, and carry the broker-log digest the item states."""
        ref = (item.detail or {}).get("run") if isinstance(item.detail, dict) else None
        if not isinstance(ref, dict) or not ref.get("id"):
            return None, "it names no recorded run"
        row, why = self.runs.get(str(ref["id"]))
        if row is None:
            return None, why
        if row["record_id"] != rec.record_id:
            return None, f"run {row['id']} is a run of {row['record_id']}, not of this record"
        if row["code_digest"] != rec.digest:
            return None, f"run {row['id']} validated other code (digest {row['code_digest'][:12]})"
        if (row["level"], row["case"], row["verdict"]) != (item.level, item.case, item.verdict):
            return None, f"run {row['id']} is {row['level']} {row['case']!r} {row['verdict']}, not what the item says"
        if row["log_digest"] != ref.get("log_digest"):
            return None, f"run {row['id']}: the broker-log digest does not match the recorded run"
        return row, ""

    def anchor_errors(self, rec: SkillRecord) -> list[str]:
        """Why the stored record is not the one this library last wrote ([] = it is): the HMAC over its payload."""
        a = rec.meta.get("anchor") if isinstance(rec.meta, dict) else None
        if not isinstance(a, dict) or not a.get("mac"):
            return ["integrity anchor: the record carries no anchor (written outside the library API, or before "
                    "anchoring: it must be re-validated -- admission.migrate_unverified)"]
        if a.get("key_id") != _anchor.key_id(self._key):
            return ["integrity anchor: the record was anchored under another key (a library moved from another "
                    "machine or account: it must be re-validated here -- admission.migrate_unverified)"]
        import hmac as _hmac
        if not _hmac.compare_digest(str(a.get("mac")), _anchor.payload_mac(self._key, rec.to_payload())):
            return ["integrity anchor: the stored record differs from what the library wrote (edited outside the "
                    "library API)"]
        return []

    def last_anchored(self, rid: str, *, limit: int = 200) -> SkillRecord | None:
        """The NEWEST state of record ``rid`` in the repository's history whose integrity anchor verifies: the last
        state this library itself wrote (None: none within ``limit`` snapshots). Never an older state than the
        newest anchored one -- a record the library quarantined is not "restored" to an earlier admitted state."""
        from swm2.knowledge.repository import parse_files
        git = self.repo.git
        try:
            snaps = self.repo.history(limit)
        except Exception:  # noqa: BLE001
            return None
        seen: set[str] = set()
        for snap in snaps:
            try:
                files = [(p, b) for p, b in git.ls_tree(snap.snapshot_id, "entries/skill")
                         if p.rsplit("/", 1)[-1] in (f"{rid}.md", f"{rid}.payload.json")]
                key = "|".join(sorted(b for _, b in files))
                if not files or key in seen:
                    continue
                seen.add(key)
                blobs = git.cat_blobs(sorted({b for _, b in files}))
                ents, _ = parse_files({p: blobs[b].decode("utf-8") for p, b in files})
            except Exception:  # noqa: BLE001 -- an unreadable snapshot is skipped
                continue
            e = ents.get(rid)
            if e is None or e.payload_type != PAYLOAD_TYPE:
                continue
            try:
                r = SkillRecord.from_payload(e.payload)
            except Exception:  # noqa: BLE001
                continue
            if r.record_id == rid and not self.anchor_errors(r):
                return r
        return None

    def heal(self, rid: str, *, t: int | None = None) -> SkillRecord | None:
        """When the stored record ``rid`` was changed outside the library API (its anchor does not verify), write
        back the last state the library itself wrote (``last_anchored``) -- the hand edit is reverted, in either
        direction -- and return it. None: the stored record verifies (nothing to do), or no anchored state exists
        (a legacy or foreign record: ``admission.migrate_unverified``)."""
        stored = self._by_id(rid)
        if stored is None or not self.anchor_errors(stored):
            return None
        good = self.last_anchored(rid)
        if good is None:
            return None
        with self.repo.transaction(f"skill {rid}: restored the last state written by the library (an edit made "
                                   "outside the library API was reverted)", t=t, author=self.author) as tx:
            tx.put(self._entry(good))
        self._status_cache.clear()
        return good

    def _trusted(self, rid: str) -> SkillRecord | None:
        """The stored record for a library WRITE: one whose anchor verifies. A record edited outside the API is
        never the base of a write (its edits would be re-anchored): it is healed first, else the write is
        refused."""
        stored = self._by_id(rid)
        if stored is None:
            return None
        errs = self.anchor_errors(stored)
        if errs:
            healed = self.heal(rid)
            if healed is None:
                raise StatusError(f"{rid}: the stored record does not verify ({errs[0]}); nothing is written on "
                                  "top of it")
            return healed
        return stored

    def _stamp(self, rec: SkillRecord) -> None:
        rec.meta = {k: v for k, v in (rec.meta or {}).items() if k != "anchor"}
        rec.meta["anchor"] = {"alg": _anchor.ALG, "key_id": _anchor.key_id(self._key),
                              "mac": _anchor.payload_mac(self._key, rec.to_payload())}

    # -------------------------------------------------------------------------------------------- reading
    def _view(self):
        self.repo.refresh()
        return self.repo.view

    def records(self, statuses: Iterable[str] | None = None) -> list[SkillRecord]:
        st = set(statuses) if statuses is not None else None
        out = []
        for e in self._view().entries(kinds=["skill"], statuses=None):
            if e.payload_type != PAYLOAD_TYPE:
                continue
            r = SkillRecord.from_payload(e.payload)
            if e.id != r.record_id:
                continue                # a copy made outside the library (e.g. an L3 knowledge merge): not a version
            if st is None or r.status in st:
                out.append(r)
        return sorted(out, key=lambda r: (r.name, r.version))

    def get(self, name: str, version: int | None = None) -> SkillRecord | None:
        if version is None:
            return self.current(name)
        e = self._view().peek(record_id(name, version))
        return SkillRecord.from_payload(e.payload) if e is not None else None

    def versions(self, name: str) -> list[SkillRecord]:
        return [r for r in self.records() if r.name == name]

    def current(self, name: str) -> SkillRecord | None:
        """The version the runtime should use: the highest-level admitted version (newest on ties); else the
        newest non-retired version."""
        vs = [r for r in self.versions(name) if r.status != "retired"]
        adm = [r for r in vs if r.status in ADMITTED]
        if adm:
            return max(adm, key=lambda r: (LEVEL_RANK[r.status], r.version))
        return max(vs, key=lambda r: r.version) if vs else None

    def admitted(self) -> list[SkillRecord]:
        """The admitted current versions -- the only list the runtime reads. SWM3: a record whose stored status is
        not supported by its provenance, its evidence and its lifecycle history (``status_errors``: e.g. the status
        field was edited outside this API) is NOT returned."""
        names = sorted({r.name for r in self.records(ADMITTED)})
        return [r for r in (self.current(n) for n in names)
                if r is not None and r.status in ADMITTED and not self.status_errors(r)]

    # -------------------------------------------------------------------------------------------- status integrity
    def status_errors(self, rec: SkillRecord) -> list[str]:
        """Why the record's stored status may not be believed ([] = it may). Checked for admitted levels:

        * the lifecycle history (lifecycle.verify_history): an intact hash chain of legal, consecutive transitions
          made through this API that ends in the stored status. A record without any history predates SWM3 and is
          judged on the two checks below alone;
        * provenance verifies (as at ``propose`` / ``set_status``);
        * the evidence supports the level: a passing static gate, a passing L1 case that is one of the record's
          L1 regression cases; for admitted_L2 / trusted, passing L2 cases on at least ``L2_MIN_INSTANCES`` distinct
          instances other than the L1 source; for trusted, ``L3_USES_FOR_TRUSTED`` passing L3 uses.
        """
        if rec.status not in ADMITTED:
            return []
        try:
            size = self.call_log.path.stat().st_size if self.call_log is not None else 0
        except OSError:
            size = -1
        try:
            rsize = self.runs.path.stat().st_size
        except OSError:
            rsize = -1
        key = json.dumps([rec.to_payload(), self.allow_fake, size, rsize], sort_keys=True, default=str)
        key = code_digest(key)
        if key not in self._status_cache:
            if len(self._status_cache) > 512:
                self._status_cache.clear()
            self._status_cache[key] = self._status_errors(rec)
        return list(self._status_cache[key])

    def _status_errors(self, rec: SkillRecord, *, anchored: bool = True) -> list[str]:
        """The derivation of an admitted status (audit round 2, SK-01). ``anchored=False``: for a record that is
        about to be written by this API (its anchor is computed at the write)."""
        errs = lifecycle.verify_history(rec)
        if anchored:
            errs += self.anchor_errors(rec)
        errs += [f"provenance: {e}" for e in self.verify_provenance(rec)]
        by_id = {c.case_id: c for c in rec.regression_cases}
        ok: list[EvidenceItem] = []                     # the passing items that resolve to a recorded run
        for i, e in enumerate(rec.evidence):
            if e.verdict != "pass" or e.level not in ("S", "L1", "L2", "L3", "C"):
                continue
            row, why = self.resolve_evidence(rec, e)
            if row is None:
                errs.append(f"evidence item {i} ({e.level} {e.case!r} pass) does not resolve to a recorded "
                            f"validation run: {why}")
            else:
                ok.append(e)

        def at(level: str) -> list[EvidenceItem]:
            return [e for e in ok if e.level == level]
        if not at("S"):
            errs.append("no passing static-gate evidence")
        l1 = [e for e in at("L1") if e.case in by_id and by_id[e.case].level == "L1"]
        if not l1:
            errs.append("no passing L1 case among the record's regression cases")
        level = rec.status
        if level in ("admitted_L2", "trusted"):
            source = {c.instance_ref for c in rec.regression_cases if c.level == "L1"}
            inst = {by_id[e.case].instance_ref for e in at("L2")
                    if e.case in by_id and by_id[e.case].level == "L2"} - source
            if len(inst) < L2_MIN_INSTANCES:
                errs.append(f"L2 evidence on {len(inst)} other instance(s); {L2_MIN_INSTANCES} are required")
        if level == "trusted" and (rec.uses_ok < L3_USES_FOR_TRUSTED or len(at("L3")) < L3_USES_FOR_TRUSTED):
            errs.append(f"fewer than {L3_USES_FOR_TRUSTED} recorded successful uses")
        # the contract in force is one that passed the contract rung (a recorded run names its digest)
        if rec.contract and not any((self.resolve_evidence(rec, e)[0] or {}).get("detail", {}).get("contract_digest")
                                    == rec.contract_digest for e in at("C")):
            errs.append("the contract is not one that passed the contract rung (no recorded rung names its digest)")
        return errs

    def lifecycle(self, rec: SkillRecord) -> str:
        """The SWM3 lifecycle name of a record (lifecycle.view_state)."""
        return lifecycle.view_state(rec)

    def _event(self, rec: SkillRecord, history: list[dict[str, Any]], *, kind: str, frm: str | None, to: str,
               code: str, reason: str, view_from: str, detail: dict[str, Any] | None = None) -> None:
        """Append one lifecycle event to ``history`` and make it the record's history."""
        rec.history = list(history)
        ev = lifecycle.make_event(rec, rec.history, kind=kind, frm=frm, to=to, code=code, reason=reason,
                                  view_from=view_from, view_to=lifecycle.view_state(rec), detail=detail)
        rec.history.append(ev)

    def candidates(self) -> list[SkillRecord]:
        return self.records(["candidate"])

    def sources_for(self, rec: SkillRecord, *, admitted_only: bool = True) -> dict[str, str]:
        """The record's code plus the code of every skill it composes (transitively; current versions)."""
        out = {rec.name: rec.code}
        todo = list(rec.uses)
        while todo:
            n = todo.pop()
            if n in out:
                continue
            c = self.current(n)
            if c is None or (admitted_only and c.status not in ADMITTED):
                raise ProvenanceError(f"{rec.name} composes {n!r}, which is not an admitted skill")
            if admitted_only:
                # audit round 2 (SK-06): a component runs inside its composite, so it must itself be runnable --
                # not queued for revalidation, and its stored status supported (status_errors)
                pend = c.meta.get("revalidate") or lifecycle.pending_revalidation(c)
                if pend:
                    raise ProvenanceError(f"{rec.name} composes {n!r}, which is queued for revalidation "
                                          f"({pend.get('code')}): it is not executed until its cases pass again")
                errs = self.status_errors(c)
                if errs:
                    raise ProvenanceError(f"{rec.name} composes {n!r}, whose stored status is not verified "
                                          f"({errs[0][:160]})")
            out[n] = c.code
            todo.extend(c.uses)
        return out

    def search(self, query: str, k: int = 5, *, scope: str | None = None) -> list[SkillRecord]:
        """Admitted skills ranked by the knowledge repository's retrieval over their catalogue lines."""
        hits = self._view().search(query, scope=scope, kinds=["skill"], k=max(k * 4, 10),
                                   statuses=("confirmed",), scope_mode="boost")
        out, seen = [], set()
        for h in hits:
            e = self._view().peek(h.id)
            if e is None or e.payload_type != PAYLOAD_TYPE:
                continue
            r = SkillRecord.from_payload(e.payload)
            cur = self.current(r.name)
            if cur is None or cur.status not in ADMITTED or cur.name in seen or self.status_errors(cur):
                continue
            seen.add(cur.name)
            out.append(cur)
            if len(out) >= k:
                break
        return out

    # -------------------------------------------------------------------------------------------- provenance
    def verify_provenance(self, rec: SkillRecord, _depth: int = 0) -> list[str]:
        p = rec.provenance
        errs: list[str] = []
        if not p.learner_run:
            errs.append("no learner_run")
        if not p.source_transitions:
            errs.append("no source_transitions")
        if p.kind == "llm":
            errs += self._verify_llm(rec)
        elif p.kind == "derived":
            errs += self._verify_derived(rec, _depth)
        elif p.kind == "v1_artifact":
            errs += self._verify_v1(rec)
        elif p.kind == "compiled":               # SWM3 thick skills (compile.py)
            errs += self._verify_compiled(rec)
        else:
            errs.append(f"unknown provenance kind {p.kind!r} (a skill must come from a learner LLM call)")
        return errs

    def _ledger_claims(self) -> dict[int, str]:
        """ledger row -> the FIRST logged skill-learning call it matches (a row backs one call only)."""
        try:
            key = (self.call_log.path.stat().st_size, self.ledger.path.stat().st_mtime, self.ledger.path.stat().st_size)
        except OSError:
            key = None
        if key is not None and key == self._claims_key:
            return self._claims
        claims: dict[int, str] = {}
        self.call_log.refresh()
        for c in self.call_log.all():
            # review 2, fix 4 (N7b): calls of EVERY status and purpose claim their row -- a forged "ok" line must not
            # take over the ledger row of a failed or truncated call that nothing else claimed
            row, _ = self.ledger.match(c)
            if row is not None:
                claims.setdefault(row["_line"], c["call_id"])
        self._claims_key, self._claims = key, claims
        return claims

    def call_verdict(self, cid: str) -> tuple[str, str]:
        """("live", "") for a ledger-verified call; ("fake", why) for a fake-origin call; ("unverifiable", why) for a
        record written before the hash chain (no integrity: no provenance credit, review 2 fix 4); ("", why)
        otherwise."""
        c = self.call_log.get(cid) if self.call_log is not None else None
        if c is None:
            return "", "not in the call log"
        st = self.call_log.chain().get(cid, "")
        if st == "legacy":
            return "unverifiable", ("the record was written before the call log's hash chain: it has no integrity, "
                                    "so it gets no provenance credit")
        if st.startswith("broken"):
            return "", f"the call log is not append-only intact ({st})"
        row, why = self.ledger.match(c)
        if row is not None:
            owner = self._ledger_claims().get(row["_line"])
            if owner not in (None, cid):
                return "", f"its ledger row already backs call {owner}"
            return "live", ""
        origin = c.get("origin") or (c.get("meta") or {}).get("origin") or ""
        return ("fake" if origin == "fake" else ""), f"no matching cost-ledger row ({why})"

    def _verify_llm(self, rec: SkillRecord) -> list[str]:
        p = rec.provenance
        if not p.llm_call_ids:
            return ["no llm_call_ids"]
        if self.call_log is None:
            return ["no LLM call log to verify llm_call_ids against"]
        target = _norm_code(rec.code)
        found = False
        errs = []
        self.call_log.refresh()                 # another LLMCallLog object may have appended to the same file
        chain = self.call_log.chain()
        for cid in p.llm_call_ids:
            c = self.call_log.get(cid)
            if c is None:
                errs.append(f"llm call {cid} not in the call log")
                continue
            if chain.get(cid, "").startswith("broken"):
                errs.append(f"llm call {cid}: the call log is not append-only intact ({chain[cid]})")
                continue
            if c.get("status") != "ok" or c.get("purpose") not in SKILL_PURPOSES:
                errs.append(f"llm call {cid} is not a successful skill-learning call")
                continue
            if c.get("learner_run", "") != p.learner_run:
                errs.append(f"llm call {cid} belongs to learner run {c.get('learner_run')!r}, not {p.learner_run!r}")
                continue
            if not any(_norm_code(code) == target for code in programs_in_output(c.get("text", ""))):
                continue
            kind, why = self.call_verdict(cid)
            if kind == "live":
                if p.origin == "fake":
                    errs.append(f"record says origin 'fake' but call {cid} is a ledger-verified live call")
                    continue
                found = True
            elif kind == "fake" and self.allow_fake and p.origin == "fake":
                found = True                    # mechanics mode: never learned evidence
            elif kind == "fake":
                errs.append(f"llm call {cid} is a fake-model call: accepted only in mechanics mode "
                            f"(allow_fake) with a record marked origin 'fake'")
            elif kind == "unverifiable":
                errs.append(f"llm call {cid} is unverifiable: {why}")
            else:
                errs.append(f"llm call {cid} is not verified by the cost ledger: {why}")
        if not found and not errs:
            errs.append("the code is not the output of any of its llm calls")
        elif not found:
            errs.append("the code is not the output of any verified llm call")
        return errs

    def _verify_compiled(self, rec: SkillRecord) -> list[str]:
        """SWM3 thick skills: a record compiled without an LLM. Its code must BE what the registered compiler renders
        from the spec it carries (so nothing but that template can be in it), the spec must validate, a gather spec
        may name read operations only, the record names the trace steps it was mined from, and -- as for a
        fake-model call -- a record mined from a mechanics run (origin "fake") is accepted only with allow_fake."""
        from . import compile as C
        p = rec.provenance
        comp = rec.meta.get("compiled") if isinstance(rec.meta.get("compiled"), dict) else None
        if comp is None or comp.get("compiler") != p.transform or p.transform not in C.COMPILERS:
            return [f"compiled record without a known compiler ({p.transform!r}) and spec"]
        spec = comp.get("spec")
        errs = [f"spec: {e}" for e in C.check_spec(spec)]
        if errs:
            return errs
        try:
            code = C.render(p.transform, spec)
        except Exception as e:  # noqa: BLE001
            return [f"the spec does not compile: {e}"[:200]]
        if _norm_code(code) != _norm_code(rec.code):
            errs.append(f"code is not {p.transform}(spec)")
        if not all(str(s).startswith("trace:") for s in p.source_transitions):
            errs.append("a compiled record names the captured trace steps it was mined from")
        if p.llm_call_ids:
            errs.append("a compiled record has no llm call")
        if p.origin not in ("live", "fake"):
            errs.append(f"unknown origin {p.origin!r} of the traces it was mined from")
        elif p.origin == "fake" and not self.allow_fake:
            errs.append("compiled from the traces of a fake-model run: accepted only in mechanics mode (allow_fake)")
        return errs

    def _verify_derived(self, rec: SkillRecord, depth: int) -> list[str]:
        p = rec.provenance
        if depth > 8:
            return ["derivation chain too deep"]
        if p.transform not in TRANSFORMS:
            return [f"unknown transform {p.transform!r}"]
        parent = self._by_id(p.parent)
        if parent is None:
            return [f"parent {p.parent!r} not in the library"]
        errs = [f"parent: {e}" for e in self.verify_provenance(parent, depth + 1)]
        if _norm_code(TRANSFORMS[p.transform](parent.code)) != _norm_code(rec.code):
            errs.append(f"code is not {p.transform}(parent code)")
        return errs

    def _verify_v1(self, rec: SkillRecord) -> list[str]:
        p = rec.provenance
        if not self.allow_fake:
            # review 3 (R10): the store file and the ledger lines this check reads are paths the RECORD names; a
            # forged store and ledger line passed it. Only the library's own call log and cost ledger are trusted,
            # so v1 records are unverifiable in production (mechanics mode only, never counted as learned).
            return ["v1 artefact provenance is unverifiable: its store and ledger paths are chosen by the record, not "
                    "fixed by the library (review 3, R10); accepted only in mechanics mode (allow_fake)"]
        errs = []
        try:
            store = json.loads(Path(p.artifact).read_text())
            sk = store["skills"][rec.name]
        except (OSError, ValueError, KeyError):
            return [f"v1 artefact {p.artifact!r} has no skill {rec.name!r}"]
        if code_digest(sk.get("code", "")) != rec.digest:
            errs.append("code differs from the v1 artefact")
        ledger_ok = False
        for cid in p.llm_call_ids:
            m = re.fullmatch(r"ledger:(.+)#(.+)@(.+)", cid)
            if not m:
                continue
            path, run, ts = m.groups()
            if ts != sk.get("created"):
                continue
            try:
                for line in Path(path).read_text().splitlines():
                    if f'"{ts}"' in line and f'"{run}"' in line:
                        r = json.loads(line)
                        if r.get("run_id") == run and r.get("ts") == ts and r.get("purpose") == "learn_skills":
                            ledger_ok = True
                            break
            except OSError:
                pass
        if not ledger_ok:
            errs.append("no matching learn_skills call in the v1 cost ledger at the skill's creation time")
        return errs

    def _by_id(self, rid: str) -> SkillRecord | None:
        e = self._view().peek(rid)
        return SkillRecord.from_payload(e.payload) if e is not None and e.payload_type == PAYLOAD_TYPE else None

    # -------------------------------------------------------------------------------------------- writing
    def _entry(self, rec: SkillRecord) -> Entry:
        from .signature import Signature
        sig = Signature.from_dict(rec.signature).render() if rec.signature else rec.name
        body = (f"{rec.doc}\n\nSignature: {sig}\nEvidence: {rec.evidence_summary()}\n"
                f"Effects: {', '.join(e.catalogue_id or e.key for e in rec.effects) or 'none'}")
        ev_for = [f"ev:{rec.record_id}:{i}" for i, e in enumerate(rec.evidence) if e.verdict == "pass"]
        ev_against = [f"ev:{rec.record_id}:{i}" for i, e in enumerate(rec.evidence) if e.verdict == "fail"]
        derived = list(dict.fromkeys(s.replace("\n", " ")[:200] for s in rec.provenance.source_transitions if s))
        scope = rec.meta.get("scope") or []
        tags = list(dict.fromkeys(["skill", rec.status] + ([rec.unit_key.split("|")[0]] if rec.unit_key else [])))
        # SWM3 (clean no-skills control): where={"skills": ["on"]} -- a system that runs with the skills component
        # off retrieves with the situation {"skills": "off"} (core.system), so no admitted-skill text is served there
        return Entry(id=rec.record_id, kind="skill", brief=rec.brief(), body=body,
                     scope=Scope(paths=list(scope), where={SERVE_FIELD: [SERVE_ON]}),
                     status=ENTRY_STATUS[rec.status], derived_from=derived, evidence_for=ev_for,
                     evidence_against=ev_against, tags=tags, payload=json.loads(json.dumps(rec.to_payload())),
                     payload_type=PAYLOAD_TYPE,
                     meta={"name": rec.name, "version": rec.version, "skill_status": rec.status,
                           "signature": sig, "repairs": rec.repairs, "uses_ok": rec.uses_ok,
                           "uses_failed": rec.uses_failed, "route_default": rec.route_default,
                           "lifecycle": lifecycle.view_state(rec),
                           "contract_version": int((rec.contract or {}).get("version") or 0)})

    def _write(self, rec: SkillRecord, message: str, *, t: int | None = None, supersede: str | None = None) -> None:
        old = self._trusted(supersede) if supersede else None
        with self.repo.transaction(message, t=t, author=self.author) as tx:
            if old is None:
                self._stamp(rec)
                e = self._entry(rec)
            if old is not None:
                check_transition(old.status, "retired")
                was, view = old.status, lifecycle.view_state(old)
                old.status = "retired"
                old.route_default = "skip"
                old.meta = {**old.meta, "status_reason": f"superseded by {rec.record_id}",
                            "superseded": {"by": rec.record_id, "was": was}}
                self._event(old, old.history, kind="transition", frm=was, to="retired", code="SUPERSEDED",
                            reason=f"superseded by {rec.record_id}", view_from=view)
                self._stamp(old)
                tx.put(self._entry(old))
                self._stamp(rec)
                e = self._entry(rec)
                tx.supersede(old.record_id, e, note=message)
            else:
                tx.put(e)

    def propose(self, rec: SkillRecord, *, t: int | None = None) -> SkillRecord:
        """Store a new candidate version. Refuses a record without verified learner provenance, a duplicate
        version, or a status other than candidate."""
        if rec.status != "candidate":
            raise StatusError("a new record enters the library as a candidate")
        errs = self.verify_provenance(rec)
        if errs:
            raise ProvenanceError(f"{rec.record_id}: refused, provenance does not verify: {'; '.join(errs)}")
        if self._view().peek(rec.record_id) is not None:
            raise StatusError(f"{rec.record_id} already exists (a new version needs a new number)")
        rec.route_default = "skip"
        unit = str(rec.meta.get("mined_pattern") or rec.meta.get("unit") or rec.unit_key or "")
        self._event(rec, [], kind="transition", frm=None, to="candidate", code="PROPOSED",
                    reason=f"proposed from {unit or 'a learner call'} ({rec.provenance.kind})",
                    view_from="DISCOVERED")
        self._write(rec, f"skill candidate {rec.record_id}", t=t)
        return rec

    def next_version(self, name: str) -> int:
        vs = [r.version for r in self.versions(name)]
        return (max(vs) + 1) if vs else 1

    def save(self, rec: SkillRecord, message: str, *, t: int | None = None) -> SkillRecord:
        """Persist evidence / counters / holds of an existing version (status unchanged)."""
        old = self._trusted(rec.record_id)
        if old is None:
            raise StatusError(f"{rec.record_id} is not in the library (propose it first)")
        if old.status != rec.status:
            raise StatusError("use set_status to change the status")
        if old.code != rec.code or old.version != rec.version:
            raise StatusError("code and version of a stored record never change (make a new version)")
        if rec.history[:len(old.history)] != old.history:
            # ``save`` never rewrites or drops a lifecycle event: a stale or edited copy keeps the stored history
            rec.history = list(old.history)
        if old.contract and not rec.contract:
            # audit round 2 (SK-04): a contract is never dropped. A copy without it (a stale object, a payload that
            # lost the field) is refused; nothing is stored
            raise StatusError(f"{rec.record_id}: refusing to store the record without its contract (the stored "
                              "version carries one; a contract changes only through the contract rung)")
        if rec.contract_digest != old.contract_digest:
            self._event(rec, rec.history, kind="contract", frm=rec.status, to=rec.status, code="CONTRACT_UPDATED",
                        reason=f"contract v{rec.contract.get('version')} recorded ({message[:120]})",
                        view_from=lifecycle.view_state(old))
        self._write(rec, message, t=t)
        return rec

    def set_status(self, rec: SkillRecord, new: str, reason: str, *, evidence: Iterable[EvidenceItem] = (),
                   t: int | None = None, code: str = "") -> SkillRecord:
        """Move along the state machine. Promotion to an admitted level re-verifies provenance and requires the
        record to carry no hold. SWM3: every transition needs a reason and appends a lifecycle event (``code``: its
        machine-readable reason code; inferred from the transition when the caller gives only text)."""
        stored = self._trusted(rec.record_id)
        if stored is None:
            raise StatusError(f"{rec.record_id} is not in the library")
        if not isinstance(reason, str) or not reason.strip():
            raise StatusError(f"{rec.record_id}: a status transition needs a reason")
        check_transition(stored.status, new)
        view_from = lifecycle.view_state(stored)
        rec.evidence = list(rec.evidence) + [e for e in evidence if e not in rec.evidence]
        if new in ADMITTED:
            errs = self.verify_provenance(rec)
            if errs:
                raise ProvenanceError(f"{rec.record_id}: admission refused, provenance does not verify: "
                                      f"{'; '.join(errs)}")
            if rec.holds:
                raise StatusError(f"{rec.record_id}: admission refused, holds: {rec.holds}")
            if rec.code != stored.code:
                raise StatusError("code changed after proposal")
        if new == "suspect":
            rec.status_before_suspect = stored.status
        from .record import route_for
        rec.status = new
        rec.route_default = route_for(rec)
        rec.meta = {**rec.meta, "status_reason": reason[:300]}
        if new in ADMITTED and stored.status == "suspect":
            rec.meta.pop("quarantine", None)
        prev_state = (rec.history, stored.status)
        self._event(rec, stored.history, kind="transition", frm=stored.status, to=new,
                    code=code or lifecycle.infer_code(stored.status, new, reason), reason=reason,
                    view_from=view_from)
        if new in ADMITTED:
            # audit round 2 (SK-01): the status is DERIVED. The record about to be stored must itself support the
            # level: history, provenance, and evidence that resolves to recorded validation runs of this code
            errs = self._status_errors(rec, anchored=False)
            if errs:
                rec.history = rec.history[:-1]
                rec.status = prev_state[1]
                rec.route_default = route_for(rec)
                raise StatusError(f"{rec.record_id}: admission to {new} refused, the record does not support it: "
                                  + "; ".join(errs[:4]))
        supersede = None
        if new in ADMITTED:
            # the new version replaces an older version once it is admitted at least as high (never before)
            # SWM3 decision 4 (thick skills): a COMPILED version of the same unit, re-compiled from more experience,
            # supersedes its predecessor once it has passed the whole ladder (admitted_L2) -- also a predecessor
            # that use evidence had made trusted, which could otherwise never be replaced (the new version gets no
            # use while the old one is current). A quarantine of the new version rolls the old one back in.
            ladder = new in ("admitted_L2", "trusted") and rec.provenance.kind == "compiled" and \
                bool(rec.meta.get("supersedes_on_ladder"))
            for old in self.versions(rec.name):
                if old.version < rec.version and old.status != "retired" and \
                        (LEVEL_RANK.get(old.level, 0) <= LEVEL_RANK[new] or
                         (ladder and old.provenance.kind == "compiled" and old.status in ADMITTED)):
                    supersede = old.record_id
                    break
        self._write(rec, f"skill {rec.record_id}: {stored.status} -> {new} ({reason[:120]})", t=t,
                    supersede=supersede)
        return rec

    # -------------------------------------------------------------------------------------------- SWM3 lifecycle
    def quarantine(self, rec: SkillRecord, code: str, reason: str, *, evidence: Iterable[EvidenceItem] = (),
                   detail: dict[str, Any] | None = None, rollback: bool = True,
                   t: int | None = None, adapter: Any = None, smap: Any = None) -> SkillRecord:
        """Take an admitted version out of service with a machine-readable reason (stored status ``suspect``,
        ``meta["quarantine"] = {code, reason, ...}``; lifecycle view QUARANTINED), then -- ``rollback`` -- put the
        version it had superseded back in service (``rollback``)."""
        rec.meta = {**rec.meta, "quarantine": {"code": code, "reason": reason[:300], "detail": detail or {}}}
        rec = self.set_status(rec, "suspect", reason, evidence=evidence, t=t, code=code)
        if rollback:
            self.rollback(rec.name, f"{rec.record_id} quarantined ({code})", t=t, adapter=adapter, smap=smap)
        return rec

    def rollback(self, name: str, reason: str, *, t: int | None = None, adapter: Any = None,
                 smap: Any = None) -> SkillRecord | None:
        """When the newest version of ``name`` is out of service (suspect / retired), return to the previous
        admitted version it superseded. Only a version that was retired BY SUPERSESSION is restored, to the level it
        had, and only if its provenance and evidence still support that level; nothing is restored while any
        version of the name is admitted. -> the restored record, or None.

        Audit round 2 (SK-15): the restored version was validated in the past. It goes back IN SERVICE only when
        ``adapter`` is given and its interface and dependencies are unchanged (skill_contract.staleness); when they
        changed, or when there is no adapter to check against, it is restored QUEUED FOR REVALIDATION (lifecycle
        view VALIDATING: not listed, not executed until admission.revalidate has re-run its cases)."""
        vs = self.versions(name)
        if not vs or any(r.status in ADMITTED for r in vs):
            return None
        for old in sorted(vs, key=lambda r: -r.version):
            sup = old.meta.get("superseded") or {}
            if old.status != "retired" or not lifecycle.is_superseded(old) or sup.get("was") not in ADMITTED:
                continue
            if self.anchor_errors(old):
                continue                       # edited outside the API: never the source of a restored version
            by = self._by_id(str(sup.get("by") or ""))
            if by is None or by.status in ADMITTED or by.status == "candidate":
                continue
            new = SkillRecord.from_payload(json.loads(json.dumps(old.to_payload())))
            new.status = sup["was"]
            from .record import route_for
            new.route_default = route_for(new)
            new.meta = {**{k: v for k, v in new.meta.items() if k != "superseded"},
                        "status_reason": f"rollback: {reason}"[:300],
                        "rolled_back_from": by.record_id}
            queue = dict(new.meta.get("revalidate") or {})
            if not queue:
                if adapter is None:
                    queue = {"code": "ROLLBACK_UNCHECKED",
                             "reason": "rolled back without an environment to check its interface against"}
                else:
                    from .skill_contract import staleness
                    try:
                        scode, why = staleness(new, self, adapter, smap)
                    except Exception as e:  # noqa: BLE001 -- cannot be checked: not put back in service
                        scode, why = "ROLLBACK_UNCHECKED", f"staleness could not be checked: {e}"[:300]
                    if scode:
                        queue = {"code": scode, "reason": why[:300]}
            if queue:
                new.meta["revalidate"] = queue
            self._event(new, old.history, kind="rollback", frm="retired", to=new.status, code="ROLLBACK",
                        reason=f"rollback: {reason}", view_from="SUPERSEDED")
            if queue and not (old.meta.get("revalidate") or {}):
                self._event(new, new.history, kind="revalidation_queued", frm=new.status, to=new.status,
                            code=queue["code"], reason=queue["reason"], view_from=lifecycle.view_state(new))
            errs = self._status_errors(new, anchored=False)
            if errs:
                continue                       # its evidence no longer supports the level: stays retired
            self._write(new, f"skill {new.record_id}: rollback to {new.status} ({reason[:120]})", t=t)
            return new
        return None

    def queue_revalidation(self, rec: SkillRecord, code: str, reason: str, *, t: int | None = None) -> SkillRecord:
        """Mark an admitted record as needing its regression cases re-run (interface / dependency / backend changed).
        It keeps its status but is not auto-executed while ``meta["revalidate"]`` is set (view VALIDATING)."""
        stored = self._trusted(rec.record_id)
        if stored is None:
            raise StatusError(f"{rec.record_id} is not in the library")
        if (stored.meta.get("revalidate") or {}).get("code") == code:
            return stored
        view = lifecycle.view_state(stored)
        stored.meta = {**stored.meta, "revalidate": {"code": code, "reason": reason[:300]}}
        self._event(stored, stored.history, kind="revalidation_queued", frm=stored.status, to=stored.status,
                    code=code, reason=reason, view_from=view)
        self._write(stored, f"skill {stored.record_id}: revalidation queued ({code})", t=t)
        return stored

    def reset_to_candidate(self, rec: SkillRecord, reason: str, *, t: int | None = None) -> SkillRecord:
        """MIGRATION ONLY (admission.migrate_unverified): a stored record whose admitted status does not verify (a
        legacy record without lifecycle history, a library moved from another machine, a hand-edited entry) is
        written back as a CANDIDATE with a fresh history; its old status, evidence and history are kept under
        ``meta["migrated"]`` for inspection and count for nothing. It must then pass the whole ladder again.
        Provenance is required exactly as at ``propose``."""
        stored = self._by_id(rec.record_id)
        if stored is None:
            raise StatusError(f"{rec.record_id} is not in the library")
        if stored.status in ADMITTED and not self.status_errors(stored):
            raise StatusError(f"{rec.record_id} verifies: there is nothing to migrate")
        errs = self.verify_provenance(stored)
        if errs:
            raise ProvenanceError(f"{rec.record_id}: not migrated, provenance does not verify: {'; '.join(errs)}")
        was = {"status": stored.status, "n_evidence": len(stored.evidence), "n_history": len(stored.history),
               "contract_digest": stored.contract_digest, "reason": reason[:300]}
        new = SkillRecord.from_payload(json.loads(json.dumps(stored.to_payload())))
        new.status, new.route_default, new.status_before_suspect = "candidate", "skip", ""
        new.evidence, new.history, new.contract, new.holds = [], [], {}, []
        new.uses_ok = new.uses_failed = 0
        new.meta = {**{k: v for k, v in new.meta.items()
                       if k not in ("anchor", "revalidate", "quarantine", "superseded", "contract_gates")},
                    "migrated": was, "status_reason": f"migrated: {reason}"[:300]}
        self._event(new, [], kind="transition", frm=None, to="candidate", code="MIGRATED",
                    reason=f"re-validation required: {reason}", view_from="DISCOVERED")
        self._write(new, f"skill {new.record_id}: reset to candidate for re-validation ({reason[:100]})", t=t)
        return new

    def pending_revalidation(self) -> list[SkillRecord]:
        return [r for r in self.records(ADMITTED) if r.meta.get("revalidate")]

    def clear_revalidation(self, rec: SkillRecord, reason: str, *, t: int | None = None) -> SkillRecord:
        """The record's cases passed again (admission.revalidate): back in service, with the event recorded."""
        stored = self._trusted(rec.record_id)
        if stored is None or stored.status != rec.status:
            raise StatusError(f"{rec.record_id}: not in the library with status {rec.status}")
        view = lifecycle.view_state(rec)
        rec.meta = {k: v for k, v in rec.meta.items() if k != "revalidate"}
        if rec.history[:len(stored.history)] != stored.history:
            rec.history = list(stored.history)
        self._event(rec, rec.history, kind="revalidated", frm=rec.status, to=rec.status, code="REVALIDATED",
                    reason=reason, view_from=view)
        self._write(rec, f"skill {rec.record_id}: revalidated ({reason[:120]})", t=t)
        return rec


__all__ = ["SkillLibrary", "ProvenanceError", "programs_in_output", "TRANSFORMS", "SKILL_PURPOSES"]
