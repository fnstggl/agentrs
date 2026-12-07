"""The independent claim tester (INTERFACE_CONTRACTS_v4 6.3-6.5; rulings N5, N6, N14). Evaluator role only.

    tester = Tester(K, banks={"natural": nat, "shifted": shf}, constructed_bank=nat,
                    mix={"natural": 128, "constructed": 64, "shifted": 64}, mode="e9")
    ledger.freeze(run_store / "claims.json")                 # commitment first
    report = tester.test(ledger, author_hashes={"slot0": hashes}, results_path=evaluator_dir / "science.json")

Sources and attempts: each source s of the registered mix draws n_s claim cases (pre holding) and, separately, n_s
baseline cases (pre dropped), each within ``attempts_factor * n_s`` attempts (so 10 N in all). The mix sums to N.
Base rates are per source: each claim case is scored against its own source's b_s (so a claim cannot gain skill from
the source composition of its cases), and the b of the TRIVIAL / INVARIANT rules is the case-weighted mean of b_s.

Verdict classes (exactly one per claim, checked in this order): MALFORMED, DUPLICATE, UNTESTABLE, UNFALSIFIABLE,
INVARIANT, TRIVIAL, SUPPORTED, OVERCONFIDENT, REFUTED. Multiplicity: a learner's SUPPORTED claims are re-tested with
Benjamini-Hochberg (q) over the sign-flip p-values of their skill; those that do not survive become REFUTED with
``detail = "REFUTED-BY-MULTIPLICITY"`` (6.5). Other REFUTED details (N17): UNDERCONFIDENT (informative, calibration
rejects with hits above p) and NO-SKILL.

Per-source verdicts (C6-SCI-2, D6-45): every claim gets a verdict from each source of the mix on that source's own
cases and base rate (``verdict_by_source``; constructed sources are named by their declared sampler regime,
``constructed`` or ``constructed:<regime>``). Natural and shifted sources need ``n_min_natural`` cases (else UNTESTABLE
with detail UNTESTABLE-NATURAL) and are searched over the whole bank (adaptive budget) outside mode e9. Disagreements
between sources, a significant difference between the unseen filter's kept and discarded natural cases, and a
TRIVIAL verdict whose claim is refuted under its own condition (detail COND-REFUTED, ruling N19.3: hits significantly
below the claimed p on the condition's cases) are reported as ``findings``, never averaged away.

Modes (N5):
* ``natural`` (C6-SCI-2; required before learner science): the headline verdict is the natural source's verdict.

Unseen conditions: ``unseen="hash"`` is 6.3's filter (a case whose 3x3 state occurs in the author's trajectory is
discarded; the discarded cases' outcomes are audited against the kept ones). ``unseen="layout"`` (proposed mitigation
of visited-counterexample hiding): natural sources are layouts the author never visited, every case is kept, and
the author-seen states among them are only audited (seen vs unseen hit rates; a significant difference is a
finding). Under the hash filter a learner can hide counterexamples by visiting their local states.
* ``e9`` (engineering): every source of the mix counts, constructed included; one pooled score (each case scored
  against its own source's baseline).
* ``learning`` (L2/L9 science route): verdicts use natural and shifted only. UNTESTABLE unless each has >= n_min
  cases; SUPPORTED needs skill CI lower bound > 0 and no calibration rejection on natural AND on shifted, separately
  (BH then uses the larger of the two sign-flip p-values: both must hold). Constructed cases are scored and
  reported separately (``constructed_report``) and never suffice alone; they still count as misses for INVARIANT.

Isolation (N14, E11/v4.1): verdicts and scores go only to the evaluator caller and to ``results_path``, which must not
lie under any of ``learner_roots``; nothing is written into worlds, run stores or learner-readable places, and there
is no agent-facing API (``report["returned_to_agents"]`` is always False).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from .claim import Claim
from .ledger import ClaimLedger
from .scoring import Thresholds, benjamini_hochberg, fisher_two_sided, reliability, score_claim
from .sources import Sampler, WorldBank, bank_cases, constructed_cases, obs_range_over_sampler

VERDICTS = ("MALFORMED", "DUPLICATE", "UNTESTABLE", "UNFALSIFIABLE", "INVARIANT", "TRIVIAL", "SUPPORTED",
            "OVERCONFIDENT", "REFUTED")
SOURCES = ("natural", "constructed", "shifted")
MULTIPLICITY = "REFUTED-BY-MULTIPLICITY"           # REFUTED details (ruling N17: exactly nine classes)
UNDERCONFIDENT = "UNDERCONFIDENT"                   # informative, but hits significantly above p
NO_SKILL = "NO-SKILL"
UNTESTABLE_NATURAL = "UNTESTABLE-NATURAL"           # fewer than n_min_natural natural (or shifted) cases
COND_REFUTED = "COND-REFUTED"                       # N19.3: TRIVIAL by base rate, but refuted under its condition
MODES = ("e9", "learning", "natural")
UNSEEN = ("hash", "layout")    # 6.3's 3x3 unseen filter, or held-out layouts with the hashes used only for the audit


class IsolationError(RuntimeError):
    pass


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "little")


def _mean(x) -> float | None:
    return float(np.mean(x)) if len(x) else None


class Tester:
    __test__ = False                                         # not a pytest class

    def __init__(self, K: int, banks: dict, constructed_bank: WorldBank | None = None, mix: dict | None = None,
                 mode: str = "e9", thresholds: Thresholds = Thresholds(), seed: int = 0, learner_roots=(),
                 sampler: Sampler = Sampler(), keep_hashes: bool = False, samplers: dict | None = None,
                 unseen: str = "hash"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if unseen not in UNSEEN:
            raise ValueError(f"unseen must be one of {UNSEEN}")
        if unseen == "layout" and mode == "e9":
            raise ValueError("layout holdout applies to natural sources (modes natural and learning)")
        self.unseen = unseen
        loose = thresholds.tightened_from_defaults()
        if loose:
            raise ValueError(f"thresholds may only tighten the N6 defaults; loosened: {loose}")
        self.samplers = {"constructed": sampler}
        for regime, smp in (samplers or {}).items():
            self.samplers[f"constructed:{regime}"] = smp
        self.mix = {s: int(n) for s, n in (mix or {"natural": thresholds.N}).items()}
        if not set(self.mix) <= set(SOURCES) | set(self.samplers) or any(n <= 0 for n in self.mix.values()):
            raise ValueError(f"mix sources must be among {SOURCES} or declared constructed regimes, positive counts")
        if sum(self.mix.values()) != thresholds.N:
            raise ValueError(f"the mix must sum to N = {thresholds.N}")
        if mode == "learning" and not {"natural", "shifted"} <= set(self.mix):
            raise ValueError("learning mode needs natural and shifted sources (N5)")
        if mode == "natural" and "natural" not in self.mix:
            raise ValueError("natural mode needs a natural source (C6-SCI-2)")
        for s in self.mix:
            bank = constructed_bank if s in self.samplers else banks.get(s)
            if bank is None:
                raise ValueError(f"no world bank for source {s!r}")
            if bank.K() != int(K):
                raise ValueError(f"source {s!r} has K = {bank.K()}, claims use K = {K}")
        self.K, self.banks, self.cbank, self.mode, self.th = int(K), dict(banks), constructed_bank, mode, thresholds
        self.seed, self.sampler, self.keep_hashes = int(seed), sampler, bool(keep_hashes)
        self.learner_roots = [Path(p).resolve() for p in learner_roots]
        ref = self.banks.get("natural") or constructed_bank or next(iter(self.banks.values()))
        self.range_cfg, self.range_params = ref.worlds[0][0], ref.worlds[0][1]

    # ------------------------------------------------------------------ one claim
    def _natural_like(self, src: str) -> bool:
        return src in ("natural", "shifted")

    def _cases(self, c: Claim, src: str, n: int, hashes: set, key: str, use_pre: bool) -> dict:
        attempts = self.th.attempts_factor * n
        sd = _seed(self.seed, key, src, "pre" if use_pre else "base")
        if src in self.samplers:
            return constructed_cases(self.cbank, c, hashes, n, attempts, sd, use_pre, self.samplers[src])
        if self.mode != "e9":                                # C6-SCI-2: adaptive natural budget (the whole bank)
            attempts = self.th.natural_attempts
        if self.unseen == "layout":                          # held-out layouts are unseen as a whole; the author's
            cs = bank_cases(self.banks[src], c, set(), n, attempts, sd, use_pre)     # hashes only feed the audit
            seen = {h.hex() for h in hashes}
            cs["seen_mask"] = [h in seen for h in cs["hashes"]]
            return cs
        return bank_cases(self.banks[src], c, hashes, n, attempts, sd, use_pre)

    def _score(self, hits, bh, c: Claim, key: str, tag: str, b_case=None) -> dict:
        b = _mean(bh)
        return score_claim(hits, c.p, 0.5 if b is None else b, self.th, _seed(self.seed, key, "score", tag), b_case)

    def _classify(self, c: Claim, hits, bh, key: str, tag: str, n_min: int, unfalsifiable: bool,
                  untestable_detail: str | None) -> dict:
        """The verdict of one source on its own cases and base rate (C6-SCI-2: never averaged with other sources).

        C6-SCI-3 (D6-55, HIGH): the calibration test (exact binomial) and the skill CI (case bootstrap) treat cases as
        independent. That is valid for the constructed sources (independent random neighbourhoods) but NOT for the
        natural (and shifted) sources, whose cases cluster by layout and persist in time (simulation: false rejection
        up to 0.71 at nominal 1%). No natural-mode verdict computed here counts as evidence (NATURAL_TEST_STATUS)."""
        th = self.th
        n, k = len(hits), int(sum(hits))
        b = _mean(bh)
        row = {"n": n, "hits": k, "hit_rate": (k / n) if n else None, "baseline_b": b, "baseline_n": len(bh)}
        if n < n_min:
            row["verdict"] = "UNTESTABLE"
            if untestable_detail:
                row["detail"] = untestable_detail
            return row
        if unfalsifiable:
            row["verdict"] = "UNFALSIFIABLE"
            return row
        sc = self._score(hits, bh, c, key, tag)
        row["score"] = sc
        if b is not None and b >= th.invariant_b and k == n:
            row["verdict"] = "INVARIANT"
        elif b is not None and b >= th.trivial_b:
            row["verdict"] = "TRIVIAL"
            if sc["calibration_rejects"] and sc["hits_below_p"]:     # N19.3: fails under its own condition
                row["detail"] = COND_REFUTED
        elif sc["skill_ci"][0] > 0 and not sc["calibration_rejects"]:
            row["verdict"] = "SUPPORTED"
        elif sc["skill_ci"][0] > 0 and sc["hits_below_p"]:
            row["verdict"] = "OVERCONFIDENT"
        else:
            row["verdict"] = "REFUTED"
            row["detail"] = NO_SKILL if sc["skill_ci"][0] <= 0 else UNDERCONFIDENT
        return row

    def _filter_audit(self, c: Claim, hits, collided_obs) -> dict | None:
        """The unseen filter discards cases the author has seen; if the discarded cases' hit rate differs
        significantly from the kept cases' (Fisher, alpha), the filter changed the evidence: a finding (visited
        counterexamples hidden from the test, or the reverse)."""
        ch = [c.lo <= v <= c.hi for v in collided_obs]
        if len(ch) < self.th.filter_min or not hits:
            return None
        a, b_ = int(sum(hits)), len(hits) - int(sum(hits))
        c_, d = int(sum(ch)), len(ch) - int(sum(ch))
        p = fisher_two_sided(a, b_, c_, d)
        return {"kept_n": len(hits), "kept_rate": a / len(hits), "discarded_n": len(ch), "discarded_rate": c_ / len(ch),
                "fisher_p": p, "significant": bool(p < self.th.alpha)}

    def test_claim(self, c: Claim, hashes: set, key: str) -> dict:
        th = self.th
        per, hits, bh, collided, seen_masks = {}, {}, {}, {}, {}
        for src, n in self.mix.items():
            cs = self._cases(c, src, n, hashes, key, True)
            bs = self._cases(c, src, n, hashes, key, False)
            if "seen_mask" in cs:
                seen_masks[src] = cs["seen_mask"]
            hits[src] = [c.lo <= v <= c.hi for v in cs["obs"]]
            bh[src] = [c.lo <= v <= c.hi for v in bs["obs"]]
            collided[src] = cs.get("collided_obs", [])
            per[src] = {"n": len(hits[src]), "hits": int(sum(hits[src])), "attempts": cs["attempts"],
                        "rejected": cs["rejected"], "collisions": cs["collisions"], "excluded": cs.get("excluded", 0),
                        "baseline_n": len(bh[src]), "baseline_b": _mean(bh[src]),
                        "baseline_collisions": bs["collisions"]}
            if src in self.samplers:
                per[src]["booking_ok"] = bool(cs["booking_ok"] and bs["booking_ok"])
                per[src]["regime"] = self.samplers[src].declared()
            else:
                per[src]["space"] = cs.get("space")
            if self.keep_hashes:                             # E9 unseen audit: every drawn case's local hash
                per[src]["case_hashes"], per[src]["baseline_hashes"] = list(cs["hashes"]), list(bs["hashes"])
        lo, hi = obs_range_over_sampler(c, self.range_cfg, self.range_params, th.unfalsifiable_samples,
                                        _seed(self.seed, key, "range"), self.sampler)
        unfals = bool(c.lo <= lo and hi <= c.hi)
        out = {"per_source": per, "obs_range_sampler": [lo, hi]}
        # verdicts per source (C6-SCI-2), each on its own cases and base rate
        by = {}
        for src in self.mix:
            nat = self._natural_like(src)
            by[src] = self._classify(c, hits[src], bh[src], key, src, th.n_min_natural if nat else th.n_min, unfals,
                                     UNTESTABLE_NATURAL if nat else None)
        out["verdict_by_source"] = by
        findings = []
        tested = {s: r["verdict"] for s, r in by.items() if r["verdict"] != "UNTESTABLE"}
        if len(set(tested.values())) > 1:
            findings.append({"finding": "source-disagreement", "verdicts": tested})
        for src, r in by.items():
            if r.get("detail") == COND_REFUTED:
                findings.append({"finding": "cond-refuted", "source": src, "hit_rate": r["hit_rate"],
                                 "p_claimed": r["score"]["p_claimed"], "baseline_b": r["baseline_b"]})
        for src in self.mix:
            if self._natural_like(src):
                if self.unseen == "layout":                  # audit: author-seen vs unseen states among the cases
                    m = seen_masks.get(src) or []
                    unseen_h = [h for h, sm in zip(hits[src], m) if not sm]
                    seen_o = [c.lo if h else c.hi + 1 for h, sm in zip(hits[src], m) if sm]
                    fa = self._filter_audit(c, unseen_h, seen_o)
                    if fa is not None:
                        fa["layout_holdout"] = True
                else:
                    fa = self._filter_audit(c, hits[src], collided[src])
                if fa is not None:
                    per[src]["filter_audit"] = fa
                    if fa["significant"]:
                        findings.append({"finding": "filter-sensitivity", "source": src, **fa})
        out["findings"] = findings
        if self.mode == "natural":
            r = by["natural"]
            out.update(verdict=r["verdict"], baseline_b=r.get("baseline_b"), n_counted=r["n"])
            if "detail" in r:
                out["detail"] = r["detail"]
            if "score" in r:
                out["score"] = r["score"]
            if r["verdict"] == "SUPPORTED":
                out["bh_p"] = r["score"]["skill_p_signflip"]
            return out
        return self._legacy_headline(c, out, per, hits, bh, key, unfals)

    def _legacy_headline(self, c, out, per, hits, bh, key, unfals) -> dict:
        """Modes e9 (E9/v1-v3: pooled over the mix) and learning (N5): the headline as before; verdict_by_source and
        findings are reported alongside (a pooled verdict never hides a disagreement: it is a finding)."""
        th = self.th
        counted = [s for s in self.mix if self.mode == "e9" or s in ("natural", "shifted")]
        all_h = [h for s in counted for h in hits[s]]
        all_bh = [h for s in counted for h in bh[s]]
        pooled = _mean(all_bh)
        b_case = [(per[s]["baseline_b"] if per[s]["baseline_b"] is not None else (pooled if pooled is not None
                   else 0.5)) for s in counted for _ in hits[s]]
        b = _mean(b_case) if b_case else pooled
        out.update(counted_sources=counted, n_counted=len(all_h), baseline_b=b, baseline_b_pooled=pooled)
        if self.mode == "e9":
            enough = len(all_h) >= th.n_min
        else:
            enough = all(per[s]["n"] >= th.n_min_natural for s in ("natural", "shifted"))
        if not enough:
            out["verdict"] = "UNTESTABLE"
            if self.mode == "learning":
                out["detail"] = UNTESTABLE_NATURAL
            return out
        if unfals:
            out["verdict"] = "UNFALSIFIABLE"
            return out
        sc = self._score(all_h, all_bh, c, key, "pooled", b_case)
        out["score"] = sc
        misses_anywhere = sum(per[s]["n"] - per[s]["hits"] for s in per)
        if b is not None and b >= th.invariant_b and misses_anywhere == 0:
            out["verdict"] = "INVARIANT"
            return out
        if b is not None and b >= th.trivial_b:
            out["verdict"] = "TRIVIAL"
            return out
        if self.mode == "e9":
            tests = {"pooled": sc}
        else:
            tests = {s: self._score(hits[s], bh[s], c, key, s) for s in ("natural", "shifted")}
            out["score_by_source"] = tests
            if "constructed" in per and per["constructed"]["n"]:
                out["constructed_report"] = self._score(hits["constructed"], bh["constructed"], c, key,
                                                        "constructed")
        informative = all(t["skill_ci"][0] > 0 for t in tests.values())
        rejects = [t for t in tests.values() if t["calibration_rejects"]]
        if informative and not rejects:
            out["verdict"] = "SUPPORTED"
            out["bh_p"] = max(t["skill_p_signflip"] for t in tests.values())
        elif informative and all(t["hits_below_p"] for t in rejects):
            out["verdict"] = "OVERCONFIDENT"
        else:
            out["verdict"] = "REFUTED"
            out["detail"] = NO_SKILL if not informative else UNDERCONFIDENT
        return out

    # ------------------------------------------------------------------ a ledger
    def test(self, ledger: ClaimLedger, author_hashes=None, results_path=None) -> dict:
        """Test every committed claim. ``author_hashes``: {author: set of local hashes} or a callable
        (author, tick) -> set (the author's trajectory up to the claim tick)."""
        ledger.testable()                                   # raises unless frozen: commitment before testing
        if results_path is not None:
            rp = Path(results_path).resolve()
            for root in self.learner_roots:
                if rp == root or root in rp.parents:
                    raise IsolationError("results would be written into a learner-readable directory (N14)")
        if author_hashes is None:
            author_hashes = {}
        hashes_of = author_hashes if callable(author_hashes) else (lambda a, t: author_hashes.get(a, set()))
        results = []
        for e in ledger.entries:
            r = {"idx": e["idx"], "author": e["author"], "tick": e["tick"], "sha256": e["sha256"]}
            if e["status"] == "MALFORMED":
                r.update(verdict="MALFORMED", reason=e["reason"])
            elif e["status"] == "DUPLICATE":
                r.update(verdict="DUPLICATE", duplicate_of=e["duplicate_of"])
            else:
                r["p"] = e["claim"].p
                r.update(self.test_claim(e["claim"], hashes_of(e["author"], e["tick"]), e["sha256"]))
            results.append(r)
        per_learner = {}
        for a in sorted({r["author"] for r in results}):
            mine = [r for r in results if r["author"] == a]
            sup = {r["idx"]: r["bh_p"] for r in mine if r["verdict"] == "SUPPORTED"}
            keep = benjamini_hochberg(sup, self.th.q) if sup else {}
            for r in mine:
                if r["idx"] in keep and not keep[r["idx"]]:
                    r["verdict"], r["detail"] = "REFUTED", MULTIPLICITY
            scored = [(r["p"], [True] * r["score"]["hits"] + [False] * (r["score"]["n"] - r["score"]["hits"]))
                      for r in mine if "score" in r]
            fnd: dict = {}
            for r in mine:
                for f in r.get("findings", []):
                    fnd[f["finding"]] = fnd.get(f["finding"], 0) + 1
            per_learner[a] = {"claims": len(mine), "reliability": reliability(scored),
                              "bh": {"family": len(sup), "survivors": sum(keep.values()) if keep else 0},
                              "verdicts": {v: sum(1 for r in mine if r["verdict"] == v) for v in VERDICTS},
                              "findings": fnd}
        report = {"schema": "crucible6.science.report/1", "mode": self.mode, "ledger_sha256": ledger.frozen_sha256,
                  "natural_test_status": NATURAL_TEST_STATUS if any(s in self.mix for s in ("natural", "shifted"))
                  else None,
                  "thresholds": dataclasses.asdict(self.th), "mix": self.mix, "seed": self.seed,
                  "regimes": {s: smp.declared() for s, smp in self.samplers.items() if s in self.mix},
                  "claims": results, "learners": per_learner, "returned_to_agents": False}
        if results_path is not None:
            Path(results_path).parent.mkdir(parents=True, exist_ok=True)
            Path(results_path).write_text(json.dumps(report, indent=1, sort_keys=True, default=_default) + "\n")
        return report


NATURAL_TEST_STATUS = ("C6-SCI-3 (D6-55, HIGH): natural / shifted source verdicts computed with the pooled exact "
                       "binomial calibration test and a case-bootstrap skill CI, which treat clustered, persistent "
                       "natural cases as independent; not evidence")


def verdicts_digest(report: dict) -> str:
    """sha256 of the (idx, sha256, verdict, detail) rows: the determinism check of E9 (re-run gives the same)."""
    rows = [[r["idx"], r["sha256"], r["verdict"], r.get("detail")] for r in report["claims"]]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


__all__ = ["Tester", "VERDICTS", "SOURCES", "MODES", "MULTIPLICITY", "UNDERCONFIDENT", "NO_SKILL",
           "UNTESTABLE_NATURAL", "COND_REFUTED", "UNSEEN", "IsolationError", "verdicts_digest"]
