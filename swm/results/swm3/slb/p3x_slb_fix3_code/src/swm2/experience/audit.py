"""Audit of the experience store: ``audit(system_root)`` / ``python -m swm2.experience.audit <system_root>``.

Everything is recomputed from the files; no stored status is trusted. Exit status 1 on any violation.

Episodes are the union of: traces under ``<root>/episodes``, raw records under ``<root>/experience/raw`` (readable
or not), the episodes named by job files, the ``episode`` entries of the knowledge repository and the episode ids
of ``ckpt/state.json``. (Parked records of killed tasks are not episodes; they are counted.) The score of an
episode is the raw record's, else the trace's, else the episode entry's.

Violations (``problem``):
* queue and records -- ``raw_unreadable`` (a file under raw/ is not a record); ``raw_differs_from_trace`` (score -- except a
  frozen record whose score was withheld, audit-3 F7 --,
  number of transitions, instruction, or a trace marked ``learn: false`` whose record is not);
  ``job_missing`` / ``job_not_done`` (a full-score or unknown-score episode without a well-formed ``done`` extract
  job: failed, pending, malformed or absent); ``outcome_score_stale``.
* accounting -- every full-score episode is accounted for in exactly one way: **own** (origin of exactly one
  positive experience), **association** (supporting source of a *served* positive experience -- status hypothesis
  or confirmed -- with an association record), or **skip** (``unaccounted``, ``accounted_more_than_once``,
  ``association_record_missing``, ``association_without_entry``, ``association_to_unserved_experience``).
* skips, recomputed from the raw record -- ``skip_reason_invalid``: ``frozen`` only for a ``learn=False`` record,
  ``no_successful_actions`` only when no transition succeeded, ``failed_no_errors`` only for a lower score without
  an errored transition, ``failed_errors_without_fix_or_terminal_action`` only for a lower score with one;
  ``frozen_episode_stored`` (an experience lists an episode whose record or trace is marked ``learn: false``).
* polarity -- ``failed_episode_stored_as_positive``, ``full_score_episode_stored_as_negative``,
  ``source_score_mismatch``, ``contrast_not_full_score``, ``contrast_without_error`` (a contrast episode whose
  trace has no failed call of the pitfall's operation followed by the fix), ``duplicate_signature`` (two served
  experiences of one signature).
* content -- ``hollow_experience`` (no pattern, goal, signature or origin; an undefined slot);
  ``evidence_unresolved`` / ``evidence_count_mismatch`` / ``evidence_key_mismatch`` /
  ``evidence_outcome_mismatch`` / ``evidence_out_of_order``: the origin's cited transitions must be the pattern's
  steps, in order, with matching action keys (``{id}`` = one route segment) and outcomes (ok for a positive
  pattern and ``works``, failed for ``fails``).
* reproduction (every experience that is not retired, whatever version its payload claims) -- the raw records are
  extracted again by this version, with the structural constants that re-extraction of the records itself attests
  (no outcome file is read for it), and EVERYTHING that can be served is compared:
  ``extraction_version_not_current`` (a payload of another extraction version: nothing re-extracted it; only a
  tombstone may keep an old version); ``payload_not_reproducible`` (``fields``: any field of the payload that
  differs from the re-extracted candidate, a field the extractor does not produce, pitfalls that are not the
  origin's plus those of the supporting episodes); ``support_not_reproducible`` (``support`` is not the number of
  source episodes, or a supporting episode's own extraction does not yield this signature);
  ``brief_not_reproducible`` / ``body_not_reproducible`` (not ``brief_of`` / ``body_of`` of the payload);
  ``decision_not_reproducible`` (version-3 decision fields: the cases are re-extracted from the raw records,
  grouped as the pipeline's decision pass does (``decision.groups_of``), induced and applied again; the stored
  fields must equal the result, or its values-free check-first form when the hygiene gate refuses the values);
  ``enrichment_unverified`` (an enrichment without a done enrich job of a source episode for this experience, of
  another enrichment version, or one that ``enrich.validate`` does not accept against that episode's record).
* held negatives -- ``held_unmatched`` (a file under held/ that no outcome of its episode lists, or whose episode
  has no raw record), ``held_not_reproducible`` (the candidate is not what extraction of the record yields),
  ``held_leak`` (a leak finding or an identifier in the candidate).
* leaks -- ``leak``: a finding of the independent re-scan (``leaks.scan``) of goal, brief, body, rendering and
  payload against the source records, with the evidence for structural constants recomputed from the raw records
  by ``leaks.Evidence`` (not the extractor's attestation logic); ``identifier_in_served_text``.

Also reported (not violations by themselves): malformed job files still in the queue, quarantined files, held
negatives, jobs by state, tombstones, extraction versions.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from swm2.knowledge import Repository
from swm2.knowledge.hygiene import identifier_tokens, policy_of

from . import decision as _decision
from . import enrich as _enrich
from . import leaks
from .extract import (SKIP_FAILED_NO_CAUSE, SKIP_FAILED_NO_ERRORS, SKIP_FROZEN, SKIP_NO_ACTIONS, VERSION, Attest,
                      extract, key_matches, slots_in)
from .serving import SERVED_STATUSES, all_experiences, body_of, brief_of, render
from .store import RAW_FORMAT, ExperienceFiles, read_json, record_id_of, safe_name

# fields of a positive payload that the decision pass sets (compared separately, ``decision_not_reproducible``)
DECISION_FIELDS = ("decision", "decision_state", "applies_when", "not_when", "decision_ambiguous",
                   "conditional_unknown", "alternatives", "decision_evidence")
# fields that are not a function of the origin record alone
_MERGED = ("sources", "support", "pitfalls", "contrast", "enrichment") + DECISION_FIELDS
_SLOT_NUM = re.compile(r"<([a-z]+)_\d+>")


def _score(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _check_content(e: Any, raws: dict[str, dict[str, Any]], full: float) -> list[dict[str, Any]]:
    """Hollow experiences and evidence resolution (pattern steps = the origin's cited transitions, in order)."""
    p = e.payload
    out: list[dict[str, Any]] = []
    pat = p.get("pattern") or []
    srcs = p.get("sources") or []
    origins = [s for s in srcs if s.get("role", "origin") == "origin"]
    defined = set(p.get("slots") or {})
    used = {n for s in pat for n in slots_in(s.get("args"))}
    why = []
    if not pat or not all(isinstance(s, dict) and s.get("key") for s in pat):
        why.append("no_pattern")
    if not str(p.get("goal") or "").strip():
        why.append("no_goal")
    if not p.get("signature") or p.get("polarity") not in ("positive", "negative"):
        why.append("no_signature_or_polarity")
    if len(origins) != 1:
        why.append("no_single_origin")
    if used - defined:
        why.append("undefined_slots")
    if not str(e.brief or "").strip() or not str(e.body or "").strip():
        why.append("no_brief_or_body")
    if why:
        out.append({"problem": "hollow_experience", "experience": e.id, "why": why})
    for s in srcs:
        raw = raws.get(s.get("episode"))
        if raw is None:
            out.append({"problem": "evidence_unresolved", "experience": e.id, "evidence": s.get("episode")})
            continue
        by_id = {t.get("id"): (i, t) for i, t in enumerate(raw.get("transitions") or [])}
        if s.get("feedback") != (raw.get("feedback") or {}).get("id"):
            out.append({"problem": "evidence_unresolved", "experience": e.id, "evidence": s.get("feedback")})
        missing = [t for t in s.get("transitions") or [] if t not in by_id]
        if missing:
            out.append({"problem": "evidence_unresolved", "experience": e.id, "evidence": missing[:3]})
            continue
        if s.get("role", "origin") != "origin" or not pat:
            continue
        tids = list(s.get("transitions") or [])
        want = [st for st in pat for _ in range(int(st.get("repeat") or 1))]
        if len(tids) != min(len(want), 60):
            out.append({"problem": "evidence_count_mismatch", "experience": e.id, "steps": len(want),
                        "transitions": len(tids)})
            continue
        last = -1
        for st, tid in zip(want, tids):
            i, tr = by_id[tid]
            if not key_matches(str(st.get("key")), str(tr.get("key") or tr.get("action") or "")):
                out.append({"problem": "evidence_key_mismatch", "experience": e.id, "evidence": tid})
                break
            ok = bool(tr.get("ok"))
            if (st.get("role") == "fails") == ok:
                out.append({"problem": "evidence_outcome_mismatch", "experience": e.id, "evidence": tid})
                break
            if i <= last:
                out.append({"problem": "evidence_out_of_order", "experience": e.id, "evidence": tid})
                break
            last = i
    return out


def _shows_error(raw: dict[str, Any], pf: dict[str, Any]) -> bool:
    """Does the episode's own trace show a failed call of the pitfall's operation (followed by its fix)?"""
    trs = raw.get("transitions") or []
    fix = pf.get("fix")
    for i, t in enumerate(trs):
        if t.get("ok") or not key_matches(str(pf.get("key")), str(t.get("key") or t.get("action") or "")):
            continue
        if not fix or any(u.get("ok") and key_matches(str(fix.get("key")), str(u.get("key") or u.get("action") or ""))
                          for u in trs[i + 1:]):
            return True
    return False


def _anon(x: Any) -> Any:
    if isinstance(x, dict):
        return {_anon(k): _anon(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_anon(v) for v in x]
    return _SLOT_NUM.sub(r"<\1>", x) if isinstance(x, str) else x


class _Reextraction:
    """Extraction of the store's raw records, done again here: first without any cross-episode evidence (what each
    record attests by itself), then with the evidence all of them attest together."""

    def __init__(self, raws: dict[str, dict[str, Any]], extracted: set[str], full: float) -> None:
        self.raws, self.full = raws, full
        self.attest = Attest()
        for ev, raw in raws.items():
            if ev in extracted:  # the records the pipeline has extracted so far are the ones it can rely on
                self.attest.add(str(raw.get("ref") or ev), extract(raw, full_score=full)["attest"])
        self._res: dict[str, dict[str, Any]] = {}

    def of(self, ev: str) -> dict[str, Any]:
        if ev not in self._res:
            self._res[ev] = extract(self.raws[ev], full_score=self.full, attest=self.attest)
        return self._res[ev]

    def candidate(self, ev: str, signature: Any) -> dict[str, Any] | None:
        if ev not in self.raws:
            return None
        return next((c for c in self.of(ev)["experiences"] if c.get("signature") == signature), None)

    def groups(self, extracted: set[str]) -> dict[str, dict[str, Any]]:
        cases = []
        for ev in sorted(extracted & set(self.raws)):
            raw = self.raws[ev]
            c = _decision.case_row(self.of(ev).get("decision"), ev, raw.get("ref"), raw.get("t"),
                                   (raw.get("feedback") or {}).get("id"))
            if c is not None:
                cases.append(c)
        return _decision.groups_of(cases)


def _check_reproduction(e: Any, rx: _Reextraction, groups: dict[str, dict[str, Any]],
                        jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Everything served of one experience against what the raw records yield now (module docstring)."""
    p = e.payload
    out: list[dict[str, Any]] = []
    if p.get("extraction_version") != VERSION:
        out.append({"problem": "extraction_version_not_current", "experience": e.id,
                    "version": str(p.get("extraction_version"))})
    srcs = [s for s in p.get("sources") or [] if s.get("role") != "contrast"]
    origin = next((s for s in srcs if s.get("role", "origin") == "origin"), None)
    c = rx.candidate(origin.get("episode"), p.get("signature")) if origin is not None else None
    if c is None:
        if origin is not None and origin.get("episode") in rx.raws:
            out.append({"problem": "payload_not_reproducible", "experience": e.id, "fields": ["signature"]})
        return out
    diff = sorted(k for k in set(c) | set(p) if k not in _MERGED and c.get(k) != p.get(k))
    # ---- sources and support
    episodes = [s.get("episode") for s in p.get("sources") or []]
    if p.get("support") != len(set(episodes)) or len(episodes) != len(set(episodes)):
        out.append({"problem": "support_not_reproducible", "experience": e.id, "support": p.get("support"),
                    "sources": len(set(episodes))})
    want_src = {k: v for k, v in c["sources"][0].items()}
    if {k: origin.get(k) for k in want_src} != want_src:
        diff.append("sources")
    pitfalls = list(c.get("pitfalls") or [])
    for s in srcs:
        if s is origin:
            continue
        sc = rx.candidate(s.get("episode"), p.get("signature"))
        if sc is None:
            if s.get("episode") in rx.raws:
                out.append({"problem": "support_not_reproducible", "experience": e.id, "episode": s.get("episode")})
            continue
        if p.get("polarity") == "positive":
            have = {pf.get("signature") for pf in pitfalls}  # as the pipeline adds them: at most 8, in source order
            pitfalls += [_anon(pf) for pf in sc.get("pitfalls") or []
                         if pf.get("signature") not in have][:max(0, 8 - len(pitfalls))]
    if (p.get("pitfalls") or []) != pitfalls:
        diff.append("pitfalls")
    if diff:
        out.append({"problem": "payload_not_reproducible", "experience": e.id, "fields": sorted(set(diff))})
    # ---- decision fields (version 3): what the decision pass gives a SERVED positive experience
    if p.get("polarity") == "positive" and e.status in SERVED_STATUSES:
        fresh = c.get("decision") or {}
        base = {**p, "decision": fresh}
        want = _decision.apply(base, groups.get(str(p.get("signature"))))
        # the form the pipeline stores when the hygiene gate refuses the induced values: check-first, no values
        bare = _decision.apply({**base, "decision": {**fresh, "reads": [{**r, "observed": {}}
                                                                        for r in fresh.get("reads") or []]}}, None)
        bare.update(decision_state="ambiguous", decision_ambiguous=True, conditional_unknown=False)
        bad = [k for k in DECISION_FIELDS if p.get(k) != want.get(k)]
        if bad and any(p.get(k) != bare.get(k) for k in DECISION_FIELDS):
            out.append({"problem": "decision_not_reproducible", "experience": e.id, "fields": bad})
    elif p.get("polarity") != "positive" and any(k in p for k in DECISION_FIELDS):
        out.append({"problem": "decision_not_reproducible", "experience": e.id,
                    "fields": [k for k in DECISION_FIELDS if k in p]})
    # ---- brief and body are functions of the payload
    if e.brief != brief_of(p):
        out.append({"problem": "brief_not_reproducible", "experience": e.id})
    # the slot table is rendered in dictionary order: extraction order when the entry was written, key order once
    # the repository has been reloaded -- the body may be either rendering of the same payload
    as_written = {**p, "slots": {n: (p.get("slots") or {})[n] for n in c.get("slots") or {} if n in (p.get("slots") or {})}}
    if e.body not in (body_of(p), body_of(as_written)):
        out.append({"problem": "body_not_reproducible", "experience": e.id})
    # ---- enrichment: a done enrich job of a source episode, and a claim set the validator accepts again
    if "enrichment" in p:
        enr = p.get("enrichment")
        why = ""
        src_ev = enr.get("source") if isinstance(enr, dict) else None
        if not isinstance(enr, dict) or not src_ev:
            why = "no_source_episode"
        elif src_ev not in episodes or src_ev not in rx.raws:
            why = "source_is_not_a_source_episode"
        elif str(enr.get("version")) != _enrich.ENRICH_VERSION:
            why = "enrichment_version"
        elif not any(j.get("kind") == "enrich" and j.get("episode_id") == src_ev and j.get("state") == "done"
                     and (j.get("result") or {}).get("outcome") == "enriched"
                     and (j.get("result") or {}).get("experience_id") == e.id for j in jobs):
            why = "no_done_enrich_job"
        else:
            claims = {k: v for k, v in enr.items() if k not in ("source", "version")}
            try:
                ok = _enrich.validate(claims, rx.raws[src_ev], {k: v for k, v in p.items() if k != "enrichment"})
                why = "" if ok == claims else "not_what_validation_accepts"
            except _enrich.EnrichmentRejected as ex:
                why = f"rejected: {ex.kind}"
        if why:
            out.append({"problem": "enrichment_unverified", "experience": e.id, "why": why})
    return out


def _check_held(files: ExperienceFiles, rx: _Reextraction, evidence: Any) -> list[dict[str, Any]]:
    """Held negative candidates: each one is listed by its episode's outcome, is what extraction of the record
    yields, and holds no identifier of its episode."""
    out: list[dict[str, Any]] = []
    for path, h in files.held():
        name = f"held/{path.name}"
        ev, xid, cand = h.get("episode_id"), h.get("experience_id"), h.get("candidate")
        raw = rx.raws.get(ev) if isinstance(ev, str) else None
        oc = files.outcome(ev) if isinstance(ev, str) else None
        if raw is None or not isinstance(cand, dict) or not any(
                r.get("experience_id") == xid and r.get("outcome") == "held" for r in (oc or {}).get("results", [])):
            out.append({"problem": "held_unmatched", "file": name})
        elif rx.candidate(ev, cand.get("signature")) != cand:
            out.append({"problem": "held_not_reproducible", "file": name})
        if not isinstance(cand, dict):
            continue
        try:
            brief, body, text = brief_of(cand), body_of(cand), render(cand, 100000)
        except Exception:  # noqa: BLE001 -- a malformed candidate cannot be rendered: scan its strings as they are
            brief, body, text = "", "", json.dumps(cand, default=str, ensure_ascii=False)
        found = leaks.scan(cand, brief, body, [raw] if raw is not None else [], evidence, text)
        strings = " ".join(str(x) for _, x in leaks._strings(leaks.reusable_part(cand)))  # noqa: SLF001
        if leaks._MAIL.search(strings) and not any(f["class"] == "email" for f in found):  # noqa: SLF001
            found.append({"class": "email", "where": "candidate"})
        for f in found:
            out.append({"problem": "held_leak", "file": name, **f})
        if identifier_tokens(" ".join([brief, str(cand.get("goal") or "")])):
            out.append({"problem": "held_leak", "file": name, "class": "identifier", "where": "goal"})
    return out


def audit(system_root: str | Path, repo: Any = None) -> dict[str, Any]:
    root = Path(system_root)
    files = ExperienceFiles(root)
    repo = repo if repo is not None else Repository.open(root / "knowledge")
    full = policy_of(repo).full_score
    violations: list[dict[str, Any]] = []
    # ------------------------------------------------------------ the episodes, from every place that names one
    episodes: dict[str, dict[str, Any]] = {}

    def ep(ev: str) -> dict[str, Any]:
        return episodes.setdefault(str(ev), {"raw": None, "trace": None, "scores": {}, "steps": 0})
    for p in sorted((root / "episodes").glob("*.json")):
        tr = read_json(p)
        if isinstance(tr, dict) and tr.get("evidence_id"):
            d = ep(tr["evidence_id"])
            d["trace"] = tr
            d["scores"]["trace"] = _score((tr.get("feedback") or {}).get("score"))
            d["steps"] = len(tr.get("transitions") or [])
    raws: dict[str, dict[str, Any]] = {}
    unreadable = []
    for p in sorted((files.dir / "raw").glob("*.json")):
        raw = read_json(p)
        if not (isinstance(raw, dict) and raw.get("format") == RAW_FORMAT and isinstance(raw.get("episode_id"), str)
                and isinstance(raw.get("transitions"), list)):
            unreadable.append(p.stem)
            violations.append({"problem": "raw_unreadable", "file": f"raw/{p.name}"})
            continue
        raws[raw["episode_id"]] = raw
        d = ep(raw["episode_id"])
        d["raw"] = raw
        d["scores"]["raw"] = _score((raw.get("feedback") or {}).get("score"))
        d["steps"] = len(raw["transitions"])
    jobs, bad_jobs = files.scan_jobs()
    for j in jobs:
        ep(j["episode_id"])
    view = repo.view
    for i in view.ids(kinds=("episode",), statuses=None):
        e = view.peek(i)
        ev = (e.payload or {}).get("evidence_id") if isinstance(e.payload, dict) else None
        if ev:
            ep(ev)["scores"]["entry"] = _score((e.meta or {}).get("score"))
    st = read_json(root / "ckpt" / "state.json")
    for ev in (st.get("episode_ids") or []) if isinstance(st, dict) else []:
        ep(ev)
    for ev, d in episodes.items():
        sc = d["scores"]
        d["score"] = next((sc[k] for k in ("raw", "trace", "entry") if sc.get(k) is not None), None)
        if d["raw"] is None and safe_name(record_id_of(ev)) in unreadable:
            d["unreadable"] = True
        tr, raw = d["trace"], d["raw"]
        # A frozen run (learn=False) withholds the score from every record the system reads (audit-3 F7); only the
        # trace file keeps it. A frozen raw record WITHOUT a score next to a frozen trace is therefore consistent.
        d["withheld"] = bool(tr is not None and raw is not None and tr.get("learn") is False
                             and raw.get("learn") is False and sc.get("raw") is None)
        if tr is not None and raw is not None and (
                (sc.get("raw") != sc.get("trace") and not d["withheld"]) or len(raw["transitions"]) != len(tr.get("transitions") or [])
                or str(raw.get("instruction") or "")[:3000] != str(tr.get("instruction") or "")[:3000]
                or (tr.get("learn") is False and raw.get("learn") is not False)):  # the frozen marker was dropped
            violations.append({"problem": "raw_differs_from_trace", "episode": ev})
    # ------------------------------------------------------------ experiences
    exps = all_experiences(repo, statuses=None)
    by_id = {e.id: e for e in exps}
    own: dict[str, list[str]] = {}
    support: dict[str, list[str]] = {}
    listed: dict[str, list[str]] = {}
    evidence = leaks.Evidence(raws.values())  # this module's own reading of the raw records
    extracted = {str(oc["episode_id"]) for oc in files.outcomes() if oc.get("episode_id")}
    rx = _Reextraction(raws, extracted, full)
    groups = rx.groups(extracted)
    served_sigs: dict[str, list[str]] = {}
    for e in exps:
        p = e.payload
        pos = p.get("polarity") == "positive"
        if e.status in SERVED_STATUSES:
            served_sigs.setdefault(str(p.get("signature")), []).append(e.id)
        violations += _check_content(e, raws, full)
        for s in list(p.get("sources", [])) + [{**c, "role": "contrast"} for c in p.get("contrast") or []]:
            ev, role = s.get("episode"), s.get("role", "origin")
            actual = (episodes.get(ev) or {}).get("score")
            if ev not in episodes:
                violations.append({"problem": "evidence_unresolved", "experience": e.id, "evidence": ev})
                continue
            if actual is not None and _score(s.get("score")) != actual:
                violations.append({"problem": "source_score_mismatch", "experience": e.id, "episode": ev})
            is_full = actual is not None and actual >= full - 1e-9
            if role == "contrast":
                if not is_full:
                    violations.append({"problem": "contrast_not_full_score", "experience": e.id, "episode": ev})
                elif ev in raws and not any(_shows_error(raws[ev], pf) for pf in p.get("pitfalls") or []):
                    violations.append({"problem": "contrast_without_error", "experience": e.id, "episode": ev})
                continue
            listed.setdefault(ev, []).append(e.id)
            if (raws.get(ev) or {}).get("learn") is False or ((episodes[ev].get("trace") or {}).get("learn") is False):
                violations.append({"problem": "frozen_episode_stored", "experience": e.id, "episode": ev})
            if pos:
                if not is_full:
                    violations.append({"problem": "failed_episode_stored_as_positive", "experience": e.id,
                                       "episode": ev, "score": actual})
                (own if role == "origin" else support).setdefault(ev, []).append(e.id)
            elif is_full and role == "origin":
                violations.append({"problem": "full_score_episode_stored_as_negative", "experience": e.id,
                                   "episode": ev})
        for x in e.evidence_for + e.derived_from:
            parts = x.split(":")
            evx = ":".join(parts[:2])
            ok = evx in episodes and (len(parts) == 2 or parts[2] == "feedback"
                                      or (parts[2].isdigit() and int(parts[2]) < episodes[evx]["steps"])
                                      or any(t.get("id") == x for t in (raws.get(evx) or {}).get("transitions", [])))
            if not ok:
                violations.append({"problem": "evidence_unresolved", "experience": e.id, "evidence": x})
        if e.status == "retired":
            continue
        # ---- leaks: independent re-scan against the source records
        srcs = sorted((s for s in p.get("sources", []) if s.get("role") != "contrast"),
                      key=lambda s: s.get("role") != "origin")
        src_raws = [raws[s["episode"]] for s in srcs if s.get("episode") in raws]
        text = render(p, 100000)
        have = {r["episode_id"] for r in src_raws}
        ev_raws = [raws[x["episode"]] for x in p.get("decision_evidence") or []
                   if x.get("episode") in raws and x["episode"] not in have]
        for f in leaks.scan(p, e.brief, e.body, src_raws, evidence, text, evidence_raws=ev_raws):
            violations.append({"problem": "leak", "experience": e.id, **f})
        if identifier_tokens(e.brief) or identifier_tokens(str(p.get("goal") or "")):
            violations.append({"problem": "identifier_in_served_text", "experience": e.id})
        violations += _check_reproduction(e, rx, groups, jobs)
    violations += _check_held(files, rx, evidence)
    for sig, ids in served_sigs.items():
        if len(ids) > 1:
            violations.append({"problem": "duplicate_signature", "experiences": sorted(ids)})
    # ------------------------------------------------------------ accounting and skips, per episode
    assoc = {(a.get("episode_id"), a.get("experience_id")) for a in files.associations()}
    counts, skips = {"own": 0, "association": 0, "skip": 0}, {}
    n_full = 0
    for ev, info in sorted(episodes.items()):
        raw, score = info["raw"], info["score"]
        is_full = score is not None and score >= full - 1e-9
        ev_jobs = [j for j in jobs if j["episode_id"] == ev and j["kind"] == "extract"]
        oc = files.outcome(ev)
        skip = (oc or {}).get("skip_reason")
        if is_full or score is None:
            if not ev_jobs and (is_full or info.get("unreadable")):
                violations.append({"episode": ev, "problem": "job_missing"})
            for j in ev_jobs:
                if j.get("state") != "done":
                    violations.append({"episode": ev, "problem": "job_not_done", "state": j.get("state"),
                                       "reason": str(j.get("reason") or "")[:200]})
        if raw is not None:
            trs = raw["transitions"]
            frozen = raw.get("learn") is False
            has_ok = any(t.get("ok") for t in trs)
            has_err = any(not t.get("ok") for t in trs)
            valid = {SKIP_FROZEN: frozen, SKIP_NO_ACTIONS: is_full and not has_ok and not frozen,
                     SKIP_FAILED_NO_ERRORS: not is_full and not has_err and not frozen,
                     SKIP_FAILED_NO_CAUSE: not is_full and has_err and not frozen}
            if skip and not valid.get(skip, False):
                violations.append({"episode": ev, "problem": "skip_reason_invalid", "skip_reason": skip,
                                   "score": score})
            # frozen + withheld: the outcome must hold NO score (the trace's score never reached the pipeline)
            if oc is not None and _score(oc.get("score")) != (None if info.get("withheld") else score):
                violations.append({"episode": ev, "problem": "outcome_score_stale"})
        if not is_full:
            continue
        n_full += 1
        o, s = own.get(ev, []), support.get(ev, [])
        kinds = [k for k, v in (("own", o), ("association", s), ("skip", skip)) if v]
        if len(kinds) != 1 or len(o) > 1 or len(s) > 1:
            violations.append({"episode": ev, "problem": "unaccounted" if not kinds else "accounted_more_than_once",
                               "own": o, "association": s, "skip_reason": skip})
            continue
        if s and (ev, s[0]) not in assoc:
            violations.append({"episode": ev, "problem": "association_record_missing", "association": s})
            continue
        if s and by_id[s[0]].status not in SERVED_STATUSES:
            violations.append({"episode": ev, "problem": "association_to_unserved_experience", "association": s,
                               "status": by_id[s[0]].status})
            continue
        counts[kinds[0]] += 1
        if skip:
            skips[skip] = skips.get(skip, 0) + 1
    for ev, xid in sorted(assoc, key=str):
        e = by_id.get(xid)
        if e is None or ev not in [s["episode"] for s in e.payload.get("sources", [])]:
            violations.append({"episode": ev, "problem": "association_without_entry", "experience": xid})
        elif e.status not in SERVED_STATUSES and not any(v.get("problem") == "association_to_unserved_experience"
                                                         and v.get("episode") == ev for v in violations):
            violations.append({"episode": ev, "problem": "association_to_unserved_experience", "association": [xid],
                               "status": e.status})
    by_state: dict[str, int] = {}
    for j in jobs:
        k = f"{j.get('kind')}:{j.get('state')}"
        by_state[k] = by_state.get(k, 0) + 1
    tomb = sum(1 for i in view.ids(kinds=("example",), statuses=None)
               if str(view.peek(i).payload_type or "").startswith("swm3.experience_tombstone"))
    versions: dict[str, int] = {}
    for e in exps:
        v = str(e.payload.get("extraction_version"))
        versions[v] = versions.get(v, 0) + 1
    slots = [d for e in exps if e.status != "retired" for d in (e.payload.get("slots") or {}).values()]
    by_src: dict[str, int] = {}
    for d in slots:
        k = "step" if isinstance(d.get("from"), dict) else str(d.get("from"))
        by_src[k] = by_src.get(k, 0) + 1
    return {"ok": not violations, "system_root": str(root), "episodes": len(episodes), "full_score_episodes": n_full,
            "accounted": counts, "skips_by_reason": skips, "violations": violations,
            "experiences": {"positive": sum(e.payload.get("polarity") == "positive" for e in exps),
                            "negative": sum(e.payload.get("polarity") == "negative" for e in exps)},
            "served": sum(e.status in SERVED_STATUSES for e in exps),
            "jobs": by_state, "held": len(files.held()),
            "malformed_jobs": [{"file": p.name, "problem": why} for p, why in bad_jobs],
            "quarantined": files.quarantined(), "tombstones": tomb, "extraction_versions": versions,
            "slot_sources": dict(sorted(by_src.items())),
            "parked_orphans": len(list((files.dir / "orphans").glob("*.json"))) if (files.dir / "orphans").exists() else 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("system_root")
    a = ap.parse_args(argv)
    rep = audit(a.system_root)
    print(json.dumps(rep, indent=1, sort_keys=True))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
