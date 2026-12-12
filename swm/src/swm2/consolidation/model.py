"""Claims, their evaluation against E, the conflict decision procedure, confidence, and the layer operations.

Layers
------
* **E** evidence: ``evidence.EvidenceStore`` (append-only; never written here).
* **H** candidate abstractions: entries with status ``hypothesis`` (or ``contradicted``: contested, still H).
* **A** active knowledge: entries with status ``confirmed``.
* **Q** quarantine: status ``retired`` *with* ``meta.swm3.quarantine`` set and no ``superseded_by``. Retired entries
  are never served (search / recall / the push package only return hypothesis, confirmed, contradicted), they stay on
  disk, and ``restore`` brings them back as a hypothesis.
* history: status ``retired`` with ``superseded_by`` (a closed version, a merged duplicate, a subsumed member).

Machine-checkable claim
-----------------------
A ``Claim`` reads an entry as "action ``key`` ends with outcome class ``outcome``" inside the entry's scope
(paths, excludes, ``where`` / ``where_not``) and validity window. It is *explicit* when the writer gave it
(``meta.claim = {"key", "outcome"}``, or ``meta.swm3.claim`` written by this package) and *derived* when it is read
off the entry's cited evidence (every cited observation of one action key had the same outcome). A derived claim is
a coarse reading of free text. It stands for the entry only as far as the TEXT states the same outcome
(``text_check``, rules in ``textclaim``): ``verified`` (the text states it; an explicit claim the text does not
contradict), ``unverified-text`` (the text states no outcome, or the entry has no claim at all: consolidation can
never promote it) or ``text_claim_mismatch`` (the text states the opposite of what its own evidence shows: not
supported, demoted, a correction candidate).

Support (S2): an episode supports an entry only if a claim of the entry HOLDS in that episode's recorded
transitions. Citing an episode is not support; a cited id that E cannot load counts as zero.

Episode reading (existential): within an applicable episode a claim *holds* if at least one observation of the key
shows the outcome, and is *violated* if the key was observed and never showed it.
"""
from __future__ import annotations

import dataclasses
import os
from typing import Any, Iterable, Mapping, Sequence

from swm2.knowledge.schema import Entry, Scope, is_within

from .evidence import FAMILY_PREFIX, EpisodeRecord, EvidenceStore, family_of

NS = "swm3"
XP_PAYLOAD = "swm3.experience/1"
ABS_PAYLOAD = "swm3.abstraction/1"
CLAIM_KINDS = ("fact", "rule", "mechanism", "procedure", "example")
LEVELS = ("operation", "parameterized_procedure", "workflow", "principle")
MECHANISMS = ("dedup", "behaviour_veto", "experience_parent", "generalize", "condition_feature", "condition_scope",
              "drift", "outlier", "promotion_guard", "quarantine", "restore", "retention_gate", "rollback",
              "provenance", "briefing_layers", "pair_conflicts",
              # audit round 2
              "merge_agreement", "text_check", "verified_support", "learn_flag", "pin", "fail_closed_gate",
              "run_retention", "text_opposition", "rare_recurrence", "conditional_guard", "quarantine_gate")


def env_disabled() -> frozenset[str]:
    """Mechanisms switched off through ``SWM3_CONSOLIDATION_DISABLE`` (comma separated): the mutation pass of the
    test-suite uses it to show that each test fails without its mechanism. Never set in normal use."""
    return frozenset(x.strip() for x in os.environ.get("SWM3_CONSOLIDATION_DISABLE", "").split(",") if x.strip())


@dataclasses.dataclass
class ConsolidationConfig:
    dedup_threshold: float = 0.75  # signature Jaccard, equal values (as L3)
    merge_threshold: float = 0.6  # lexical similarity for clustering free-text members of one generalization
    promote_min_episodes: int = 2  # distinct supporting episodes needed for A (never below the repository policy)
    promote_confidence: float = 0.7
    demote_confidence: float = 0.55  # an A entry below this goes back to H
    quarantine_confidence: float = 0.4  # an entry with a contradiction and confidence below this is quarantined
    restore_margin: float = 0.1  # ... and returns only at quarantine_confidence + restore_margin (hysteresis band)
    rare_min_support: int = 4  # a latent mode seen in this many distinct episodes is a real mode, however rare
    min_retention: float = 0.95  # a run whose retention of probed items is below this aborts (nothing committed)
    retention_retries: int = 2  # ... after this many more conservative attempts (entries behind lost probes held)
    text_identity: float = 1.0  # normalised-sequence ratio two wordings need to count as the same statement
    opposition_overlap: float = 0.5  # shared content words (of the shorter wording) for a text contradiction
    unverified_discount: float = 0.75  # confidence factor of an entry consolidation cannot verify
    max_passes: int = 8  # a run repeats its pass until nothing changes (fixed point) or aborts as unstable
    single_episode_discount: float = 0.75  # confidence factor when support comes from <= 1 episode
    purity: float = 0.9  # share of episodes that must agree for a change point / a condition
    drift_min_run: int = 3  # latest consecutive episodes that must show the new outcome
    condition_min_episodes: int = 2  # violating episodes that must share the condition
    min_validation_episodes: int = 2
    validation_hold: float = 0.9
    val_every: int = 3  # every val_every-th relevant episode (by time) is held out
    conflict_margin: float = 0.15  # confidence gap that lets the stronger side of an undecided pair stay
    retention_k: int = 10
    max_probes: int = 400
    min_common_steps: int = 2
    briefing_settled: int = 8
    briefing_provisional: int = 4
    promote_kinds: tuple[str, ...] = ("fact", "rule", "mechanism", "example")
    max_evidence_ids: int = 16
    disable: frozenset[str] = dataclasses.field(default_factory=frozenset)

    def off(self, mechanism: str) -> bool:
        return mechanism in self.disable or mechanism in env_disabled()

    def as_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["disable"] = sorted(set(self.disable) | env_disabled())
        d["promote_kinds"] = list(self.promote_kinds)
        return d


# ================================================================================================ meta helpers
def sw(e: Entry) -> dict[str, Any]:
    m = e.meta.get(NS)
    if not isinstance(m, dict):
        m = {}
        e.meta[NS] = m
    return m


def sw_peek(e: Entry) -> dict[str, Any]:
    m = (e.meta or {}).get(NS)
    return m if isinstance(m, dict) else {}


def log_op(e: Entry, run: str, op: str, reason: str, **info: Any) -> None:
    m = sw(e)
    m["log"] = (list(m.get("log") or []) + [{"run": run, "op": op, "reason": reason, **info}])[-12:]


def is_experience(e: Entry) -> bool:
    return e.kind == "example" and e.payload_type == XP_PAYLOAD and isinstance(e.payload, dict)


def is_abstraction(e: Entry) -> bool:
    return bool(sw_peek(e).get("abstraction"))


def pin_of(e: Entry) -> dict[str, Any] | None:
    """The manual-restore pin (``meta.swm3.pin``: who / when / why, and the contradicting episodes known then)."""
    p = sw_peek(e).get("pin")
    return p if isinstance(p, dict) else None


def layer_of(e: Entry) -> str:
    if e.status == "retired":
        if e.superseded_by or sw_peek(e).get("history"):
            return "history"
        return "Q" if sw_peek(e).get("quarantine") else "retired"
    return "A" if e.status == "confirmed" else "H"


# ================================================================================================ claims
@dataclasses.dataclass(frozen=True)
class Claim:
    key: str  # exact action key, "fam:<family>", or a template with {x} segments
    outcome: str
    explicit: bool = False
    alts: tuple[str, ...] = ()  # further outcomes the claim allows ("varies by episode" entries)

    def allows(self, outcome: str) -> bool:
        return outcome == self.outcome or outcome in self.alts

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"key": self.key, "outcome": self.outcome}
        if self.alts:
            d["alts"] = list(self.alts)
        return d


def _claim_from(d: Any) -> Claim | None:
    if isinstance(d, dict) and d.get("key") and d.get("outcome") is not None:
        return Claim(str(d["key"]), str(d["outcome"]).lower(), True, tuple(str(x).lower() for x in d.get("alts") or ()))
    return None


def explicit_claims(e: Entry) -> list[Claim]:
    out = []
    for src in ((e.meta or {}).get("claim"), sw_peek(e).get("claim")):
        for d in (src if isinstance(src, list) else [src]):
            c = _claim_from(d)
            if c is not None and c not in out:
                out.append(c)
    return out


def claims_of(e: Entry, E: EvidenceStore) -> list[Claim]:
    """Explicit claims, else the claims derived from the cited evidence (see the module docstring)."""
    ex = explicit_claims(e)
    if ex or is_experience(e) or e.payload_type == ABS_PAYLOAD:
        return ex
    cited = [o for o in (E.observation(x) for x in e.evidence_for) if o is not None]
    by_key: dict[str, set[str]] = {}
    fam_wide: dict[str, bool] = {}
    for o in cited:
        by_key.setdefault(o.key, set()).add(o.outcome)
        ep = E.episode(o.episode)
        st = (ep.features.get(f"state:{family_of(o.key)}".lower()) or ["ok"]) if ep else ["ok"]
        fam_wide[o.key] = fam_wide.get(o.key, True) and o.outcome.startswith("err") and st == [o.outcome]
    out: list[Claim] = []
    for key in sorted(by_key):
        if len(by_key[key]) != 1:
            continue  # the entry cites both outcomes of this action: a conditional statement, not a univalent claim
        outcome = next(iter(by_key[key]))
        c = Claim(FAMILY_PREFIX + family_of(key) if fam_wide[key] else key, outcome, False)
        if c not in out:
            out.append(c)
    return out


VERIFIED, UNVERIFIED, MISMATCH, STRUCTURAL = "verified", "unverified-text", "text_claim_mismatch", "structural"


def text_check(e: Entry, claims: Sequence[Claim]) -> dict[str, Any]:
    """Is the entry's text consistent with its machine-checkable claims? (``textclaim.agreement`` per claim, on
    the brief; the body is read only to turn an ``undetermined`` into an ``agree``.)

    status: ``structural``            written by this package from a claim (its text is generated from the claim),
                                      or a structured experience / pattern -- nothing to compare;
            ``unverified-text``       no claim, or only derived claims the text says nothing about;
            ``text_claim_mismatch``   no claim agrees and at least one is contradicted by the text;
            ``verified``              some claim is stated by the text (derived) / not contradicted by it (explicit).
    ``usable``: the claims that may stand for the entry (none on a mismatch; the mismatching ones dropped)."""
    from . import textclaim  # noqa: PLC0415
    if is_abstraction(e) or is_experience(e) or e.payload_type == ABS_PAYLOAD:
        return {"status": STRUCTURAL, "by_claim": {}, "usable": list(claims)}
    if not claims:
        return {"status": UNVERIFIED, "by_claim": {}, "usable": [], "why": "no machine-checkable claim"}
    brief = " ".join(x for x in (e.brief, e.scope.when) if x)
    by: dict[str, str] = {}
    usable: list[Claim] = []
    for c in claims:
        got = [textclaim.agreement(brief, o) for o in (c.outcome, *c.alts)]
        st = "agree" if "agree" in got else "undetermined" if "undetermined" in got else "mismatch"
        if st == "undetermined" and e.body:
            if any(textclaim.agreement(brief + " " + e.body, o) == "agree" for o in (c.outcome, *c.alts)):
                st = "agree"
        if st == "undetermined" and c.explicit:
            st = "stated"  # the writer gave the claim machine-readably and the text does not contradict it
        by[f"{c.key}={c.outcome}"] = st
        if st != "mismatch":
            usable.append(c)
    vals = set(by.values())
    if vals & {"agree", "stated"}:
        return {"status": VERIFIED, "by_claim": by, "usable": usable}
    if "mismatch" in vals:
        return {"status": MISMATCH, "by_claim": by, "usable": [],
                "why": "the text states another outcome than its cited evidence shows"}
    return {"status": UNVERIFIED, "by_claim": by, "usable": usable,
            "why": "the text states no outcome its derived claim could be checked against"}


def own_feature(claim: Claim) -> str:
    """The derived feature that restates the claim itself (a probe of the action)."""
    if claim.key.startswith(FAMILY_PREFIX):
        return f"state:{claim.key[len(FAMILY_PREFIX):]}".lower()
    return f"outcome:{claim.key}".lower()


@dataclasses.dataclass
class ClaimEval:
    claim: Claim
    hold: list[str]  # episode ids, time order
    violate: list[str]
    alt: dict[str, str]  # violating episode -> the outcome seen instead
    obs: dict[str, str]  # episode -> one observation id that shows the hold / the violation

    @property
    def n(self) -> int:
        return len(self.hold) + len(self.violate)


def in_window(e: Entry, t: int) -> bool:
    lo = e.valid_from_t
    return (lo is None or t >= lo) and (e.valid_to_t is None or t < e.valid_to_t)


def evaluate(E: EvidenceStore, claim: Claim, scope: Scope, *, entry: Entry | None = None,
             ignore_where: Iterable[str] = ()) -> ClaimEval:
    per: dict[str, list[Any]] = {}
    for o in E.matching(claim.key):
        ep = E.episode(o.episode)
        if ep is None or (entry is not None and not in_window(entry, ep.t)):
            continue
        if not E.applies(scope, ep, o, ignore=ignore_where):
            continue
        per.setdefault(o.episode, []).append(o)
    hold, violate, alt, obs = [], [], {}, {}
    for ep in E.episodes():
        os_ = per.get(ep.id)
        if not os_:
            continue
        good = [o for o in os_ if claim.allows(o.outcome)]
        if good:
            hold.append(ep.id)
            obs[ep.id] = good[0].id
        else:
            violate.append(ep.id)
            outs: dict[str, int] = {}
            for o in os_:
                outs[o.outcome] = outs.get(o.outcome, 0) + 1
            alt[ep.id] = sorted(outs, key=lambda x: (-outs[x], x))[0]
            obs[ep.id] = next(o.id for o in os_ if o.outcome == alt[ep.id])
    return ClaimEval(claim, hold, violate, alt, obs)


# ================================================================================================ decision procedure
@dataclasses.dataclass
class Decision:
    kind: str  # consistent | environment_changed | valid_since | possible_change | episode_specific | overgeneralized | missing_condition | latent_condition |
    #            unreliable_observation | refuted | single_conflict
    reason: str
    t_change: int | None = None
    alt: str = ""
    feature: str = ""
    values: list[str] = dataclasses.field(default_factory=list)  # violating values of the feature
    hold_values: list[str] = dataclasses.field(default_factory=list)
    alt_by_value: dict[str, str] = dataclasses.field(default_factory=dict)
    evidence: list[str] = dataclasses.field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in dataclasses.asdict(self).items() if v not in (None, "", [], {})}


def _sub_scope(ep_scope: str, base_paths: Sequence[str]) -> str | None:
    """First-level sub-scope of the entry's scope that the episode lies in (None: at the entry's own level)."""
    for b in (list(base_paths) or [""]):
        if is_within(ep_scope, b) and ep_scope != b:
            rest = ep_scope[len(b):].strip("/")
            return (b + "/" if b else "") + rest.split("/")[0]
    return None


def candidate_features(E: EvidenceStore, claim: Claim, eps: Sequence[EpisodeRecord], ev: ClaimEval,
                       cfg: ConsolidationConfig) -> dict[str, dict[str, set[str]]]:
    """feature -> episode id -> values, restricted to the observable conditions a rule may be conditioned on:
    explicit trace features, ``arg.*`` of the claim's own observations, and the ``state:<family>`` of the claim's
    own family for a claim about a successful outcome. ``outcome:*`` probes and other families' states are not
    candidates (one feature per action key would explain anything by chance)."""
    out: dict[str, dict[str, set[str]]] = {}
    fam = family_of(claim.key) if not claim.key.startswith(FAMILY_PREFIX) else claim.key[len(FAMILY_PREFIX):]
    own_state = f"state:{fam}".lower()
    for ep in eps:
        feats: dict[str, set[str]] = {}
        for k, vals in ep.features.items():
            if k.startswith("outcome:"):
                continue
            if k.startswith("state:"):
                if k != own_state or claim.outcome != "ok" or claim.key.startswith(FAMILY_PREFIX):
                    continue
            feats.setdefault(k, set()).update(vals)
        o = E.observation(ev.obs.get(ep.id, ""))
        if o is not None:
            for k, v in o.features:
                if not k.startswith(("outcome:", "state:")):
                    feats.setdefault(k, set()).add(v)
        for k, vals in feats.items():
            out.setdefault(k, {})[ep.id] = vals
    return out


def find_condition(E: EvidenceStore, claim: Claim, scope: Scope, ev: ClaimEval, hold: Sequence[str],
                   violate: Sequence[str], cfg: ConsolidationConfig) -> Decision | None:
    """An observable condition that separates the violating episodes from the holding ones.

    A value v of feature f is a *violating value* when >= ``condition_min_episodes`` violating episodes have it and
    at most (1 - purity) of the episodes having it hold. The condition is accepted when the violating episodes its
    violating values do not cover are at most an outlier's share (<= max(1, 10% of the relevant episodes), and fewer
    than the covered ones) and >= ``condition_min_episodes`` holding episodes lie outside them.
    Sub-scopes are tried first (``overgeneralized``), then the other features by name (``missing_condition``)."""
    eps = {e: E.episode(e) for e in list(hold) + list(violate)}
    feats: dict[str, dict[str, set[str]]] = {}
    if not cfg.off("condition_scope"):
        sub = {e: _sub_scope(r.scope, scope.paths) for e, r in eps.items() if r is not None}
        feats["scope"] = {e: {v} for e, v in sub.items() if v}
    if not cfg.off("condition_feature"):
        feats.update(candidate_features(E, claim, [r for r in eps.values() if r is not None], ev, cfg))
    best: tuple[tuple, Decision] | None = None
    for f in sorted(feats, key=lambda x: (x != "scope", x)):
        by_v: dict[str, tuple[set[str], set[str]]] = {}
        for e, vals in feats[f].items():
            for v in vals:
                h, x = by_v.setdefault(v, (set(), set()))
                (x if e in violate else h).add(e)
        bad = sorted(v for v, (h, x) in by_v.items()
                     if len(x) >= cfg.condition_min_episodes and len(h) <= (1 - cfg.purity) * (len(h) + len(x)))
        if not bad:
            continue
        covered = set().union(*[by_v[v][1] for v in bad])
        hold_out = [e for e in hold if not (feats[f].get(e, set()) & set(bad))]
        stray = len(violate) - len(covered)  # violations the condition does not cover: at most an outlier's share
        if stray > max(1, int((1 - cfg.purity) * (len(hold) + len(violate)))) or stray >= len(covered) \
                or len(hold_out) < cfg.condition_min_episodes:
            continue
        alt_by = {}
        for v in bad:
            outs: dict[str, int] = {}
            for e in by_v[v][1]:
                outs[ev.alt[e]] = outs.get(ev.alt[e], 0) + 1
            alt_by[v] = sorted(outs, key=lambda o: (-outs[o], o))[0]
        hold_vals = sorted({v for e in hold_out for v in feats[f].get(e, set())})
        all_hold_have = all(feats[f].get(e) for e in hold_out)
        d = Decision("overgeneralized" if f == "scope" else "missing_condition",
                     reason=(f"violations confined to {f} in {bad}: {len(covered)}/{len(violate)} violating episodes, "
                             f"{len(hold_out)} holding episodes outside"),
                     feature=f, values=bad, hold_values=hold_vals if all_hold_have else [], alt_by_value=alt_by,
                     evidence=[ev.obs[e] for e in sorted(covered)][:8])
        rank = (-len(covered), f != "scope", f)
        if best is None or rank < best[0]:
            best = (rank, d)
    return best[1] if best else None


def find_change_point(E: EvidenceStore, ev: ClaimEval, cfg: ConsolidationConfig, flip: bool = False) -> Decision | None:
    """Environment change: a tick t* such that >= purity of the relevant episodes before it hold, >= purity of
    those from it on are violated, >= ``drift_min_run`` of them (and >= 2/3) with one and the same new outcome, and
    the latest ``drift_min_run`` relevant episodes are all violated. ``flip``: the mirror image (violated before t*,
    holding from t* on) -- the entry states the *new* version and is valid since t* (``valid_since``)."""
    seq = sorted([(E.episode(e).t, e, not flip) for e in ev.hold] + [(E.episode(e).t, e, flip) for e in ev.violate])
    n = len(seq)  # third field: "is on the BEFORE side of the change"
    n_after = sum(not b for _, _, b in seq)
    if n_after < cfg.drift_min_run or n_after == n or any(b for _, _, b in seq[-cfg.drift_min_run:]):
        return None
    best = None
    for i in range(1, n - cfg.drift_min_run + 1):
        if seq[i][0] == seq[i - 1][0] or seq[i][2]:
            continue  # the change point is a tick boundary at an episode of the new regime
        before, after = seq[:i], seq[i:]
        pb = sum(b for _, _, b in before) / len(before)
        pa = sum(not b for _, _, b in after) / len(after)
        if pb >= cfg.purity and pa >= cfg.purity:
            score = pb + pa
            if best is None or score > best[0]:
                best = (score, i)
    if best is None:
        return None
    t_change = seq[best[1]][0]
    after = [e for _, e, b in seq[best[1]:] if not b]
    n_before_ok = sum(b for _, _, b in seq[:best[1]])
    if flip:
        return Decision("valid_since", reason=(f"violated in {n_before_ok} of {best[1]} relevant episodes before "
                                               f"t={t_change}, holds in {len(after)} of {n - best[1]} from then on"),
                        t_change=t_change, evidence=[ev.obs[e] for e in after][:8])
    outs: dict[str, int] = {}
    for e in after:
        outs[ev.alt[e]] = outs.get(ev.alt[e], 0) + 1
    alt = sorted(outs, key=lambda o: (-outs[o], o))[0]
    if outs[alt] < cfg.drift_min_run or outs[alt] * 3 < len(after) * 2:
        return None  # the new regime must show one outcome: >= drift_min_run episodes and >= 2/3 of them
    return Decision("environment_changed", reason=(f"from t={t_change} on, {len(after)} of {n - best[1]} relevant "
                                                    f"episodes show {alt!r} instead; {n_before_ok} of {best[1]} "
                                                    "before held"),
                    t_change=t_change, alt=alt, evidence=[ev.obs[e] for e in after][:8])


def diagnose(E: EvidenceStore, claim: Claim, scope: Scope, ev: ClaimEval, cfg: ConsolidationConfig) -> Decision:
    """Decide what a conflict between an entry's claim and E means. Criteria, in order:

    1. no violated episode                                         -> ``consistent``
    2. a condition separates violations from holds (``find_condition``) *and* some episode outside the condition
       still holds at or after the first violation                 -> ``overgeneralized`` / ``missing_condition``
    3. a change point (``find_change_point``)                      -> ``environment_changed`` (the entry is the old
                                                                      version) or ``valid_since`` (it is the new one)
    4. a condition separates them (no concurrent hold needed)      -> ``overgeneralized`` / ``missing_condition``
    5. violations <= max(1, 10% of the relevant episodes) and >= 2 episodes hold
                                                                   -> ``unreliable_observation`` (confidence only)
    5b. >= 2 hold, >= 2 violated, and they do not overlap in time -> ``possible_change`` (confidence only, until 3)
    6. >= 2 episodes hold and >= 2 are violated, interleaved       -> ``latent_condition`` (an unobserved per-episode
                                                                      condition; the entry is conditioned on the
                                                                      probe outcome)
    7. <= 1 episode holds and >= 2 are violated                    -> ``refuted`` (the engine softens this for a
                                                                      *derived* claim that holds in more than an
                                                                      outlier's share -- > 10% -- of the relevant
                                                                      episodes: ``episode_specific``, marked
                                                                      conditional like 6)
    8. otherwise (one against one)                                 -> ``single_conflict`` (unresolved)
    """
    if not ev.violate:
        return Decision("consistent", "no violated episode")
    cond = find_condition(E, claim, scope, ev, ev.hold, ev.violate, cfg) \
        if len(ev.violate) >= cfg.condition_min_episodes else None
    t_first = min(E.episode(e).t for e in ev.violate)
    if cond is not None:
        bad = set(cond.values)

        def outside(e: str) -> bool:
            r = E.episode(e)
            if cond.feature == "scope":
                return _sub_scope(r.scope, scope.paths) not in bad
            o = E.observation(ev.obs.get(e, ""))
            vals = set(r.features.get(cond.feature, [])) | ({o.feature(cond.feature)} if o else set())
            return not (vals & bad)
        if any(E.episode(e).t >= t_first and outside(e) for e in ev.hold):
            return cond
    if not cfg.off("drift"):
        ch = find_change_point(E, ev, cfg) or find_change_point(E, ev, cfg, flip=True)
        if ch is not None:
            return ch
    if cond is not None:
        return cond
    n = ev.n
    ids = [ev.obs[e] for e in ev.violate][:8]
    if len(ev.violate) <= max(1, int(0.1 * n)) and len(ev.hold) >= 2:
        if cfg.off("outlier"):
            return Decision("refuted", "outlier rule disabled", evidence=ids)
        return Decision("unreliable_observation", f"{len(ev.violate)} violated episode(s) against {len(ev.hold)} "
                        "holding, no shared condition, no change point", evidence=ids)
    ts_h = [E.episode(e).t for e in ev.hold]
    ts_v = [E.episode(e).t for e in ev.violate]
    if len(ev.hold) >= 2 and len(ev.violate) >= 2 and (max(ts_h) < min(ts_v) or max(ts_v) < min(ts_h)):
        return Decision("possible_change", f"{len(ev.hold)} holding and {len(ev.violate)} violated episodes do not "
                        "overlap in time, but the change-point criteria are not met yet", evidence=ids)
    if len(ev.hold) >= 2 and len(ev.violate) >= 2:
        outs = sorted(set(ev.alt.values()))
        return Decision("latent_condition", f"holds in {len(ev.hold)} episodes, violated in {len(ev.violate)}, "
                        "interleaved in time; no observable condition separates them", alt=outs[0], values=outs,
                        evidence=ids)
    if len(ev.violate) >= 2:
        return Decision("refuted", f"violated in {len(ev.violate)} distinct episodes, holds in {len(ev.hold)}",
                        evidence=ids)
    return Decision("single_conflict", f"{len(ev.hold)} episode for, {len(ev.violate)} against", evidence=ids)


# ================================================================================================ confidence
def confidence(n_support: int, n_contra: int, cfg: ConsolidationConfig) -> float:
    """Posterior mean of Beta(1 + support, 1 + contradiction) over *distinct episodes* (Laplace's rule), times
    ``single_episode_discount`` when at most one episode supports the entry."""
    p = (n_support + 1.0) / (n_support + n_contra + 2.0)
    if n_support <= 1:
        p *= cfg.single_episode_discount
    return round(p, 4)


# ================================================================================================ layer operations
def promote(e: Entry, run: str, reason: str) -> None:
    e.status = "confirmed"
    sw(e)["layer"] = "A"
    log_op(e, run, "promote", reason)


def demote(e: Entry, run: str, reason: str, status: str = "hypothesis") -> None:
    e.status = status
    sw(e)["layer"] = "H"
    log_op(e, run, "demote", reason)


def quarantine(e: Entry, run: str, reason: str, t: int | None, **info: Any) -> None:
    m = sw(e)
    m["quarantine"] = {"reason": reason, "prior_status": e.status, "t": t, "run": run, **info}
    m["layer"] = "Q"
    e.status = "retired"
    log_op(e, run, "quarantine", reason)


def restore(e: Entry, run: str, reason: str, pin: Mapping[str, Any] | None = None) -> None:
    """Out of quarantine, back to H (an entry re-earns A through the ordinary promotion check). ``pin``: a manual
    restore records who / when / why; consolidation leaves a pinned entry out of quarantine until contradicting
    evidence arrives that was not known when it was pinned."""
    m = sw(e)
    q = m.pop("quarantine", None) or {}
    m["layer"] = "H"
    m["restored"] = {"from": q, "run": run, "reason": reason}
    if pin is not None:
        m["pin"] = dict(pin)
    e.status = "hypothesis"
    log_op(e, run, "restore", reason)


def scopes_overlap(a: Entry, b: Entry) -> bool:
    """Could both entries apply in one situation at one time? Paths (with excludes), ``where`` / ``where_not``
    constraints and validity windows are all checked."""
    sa, sb = a.scope, b.scope
    pa, pb = sa.paths or [""], sb.paths or [""]
    hit = False
    for x in pa:
        for y in pb:
            if is_within(x, y) or is_within(y, x):
                deep = x if is_within(x, y) else y
                if not any(is_within(deep, z) for z in sa.excludes + sb.excludes):
                    hit = True
    if not hit:
        return False
    for k in set(sa.where) & set(sb.where):
        if not set(sa.where[k]) & set(sb.where[k]):
            return False
    for p, q in ((sa, sb), (sb, sa)):
        for k, vals in p.where.items():
            if k in q.where_not and set(vals) <= set(q.where_not[k]):
                return False
    lo_a, hi_a = a.valid_from_t, a.valid_to_t
    lo_b, hi_b = b.valid_from_t, b.valid_to_t
    if hi_a is not None and lo_b is not None and hi_a <= lo_b:
        return False
    if hi_b is not None and lo_a is not None and hi_b <= lo_a:
        return False
    return True
