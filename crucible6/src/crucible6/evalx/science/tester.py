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

Modes (N5):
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
from .scoring import Thresholds, benjamini_hochberg, reliability, score_claim
from .sources import Sampler, WorldBank, bank_cases, constructed_cases, obs_range_over_sampler

VERDICTS = ("MALFORMED", "DUPLICATE", "UNTESTABLE", "UNFALSIFIABLE", "INVARIANT", "TRIVIAL", "SUPPORTED",
            "OVERCONFIDENT", "REFUTED")
SOURCES = ("natural", "constructed", "shifted")
MULTIPLICITY = "REFUTED-BY-MULTIPLICITY"           # REFUTED details (ruling N17: exactly nine classes)
UNDERCONFIDENT = "UNDERCONFIDENT"                   # informative, but hits significantly above p
NO_SKILL = "NO-SKILL"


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
                 sampler: Sampler = Sampler(), keep_hashes: bool = False):
        if mode not in ("e9", "learning"):
            raise ValueError("mode must be 'e9' or 'learning'")
        loose = thresholds.tightened_from_defaults()
        if loose:
            raise ValueError(f"thresholds may only tighten the N6 defaults; loosened: {loose}")
        self.mix = {s: int(n) for s, n in (mix or {"natural": thresholds.N}).items()}
        if not set(self.mix) <= set(SOURCES) or any(n <= 0 for n in self.mix.values()):
            raise ValueError(f"mix sources must be among {SOURCES} with positive counts")
        if sum(self.mix.values()) != thresholds.N:
            raise ValueError(f"the mix must sum to N = {thresholds.N}")
        if mode == "learning" and not {"natural", "shifted"} <= set(self.mix):
            raise ValueError("learning mode needs natural and shifted sources (N5)")
        for s in self.mix:
            bank = constructed_bank if s == "constructed" else banks.get(s)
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
    def _cases(self, c: Claim, src: str, n: int, hashes: set, key: str, use_pre: bool) -> dict:
        attempts = self.th.attempts_factor * n
        sd = _seed(self.seed, key, src, "pre" if use_pre else "base")
        if src == "constructed":
            return constructed_cases(self.cbank, c, hashes, n, attempts, sd, use_pre, self.sampler)
        return bank_cases(self.banks[src], c, hashes, n, attempts, sd, use_pre)

    def _score(self, hits, bh, c: Claim, key: str, tag: str, b_case=None) -> dict:
        b = _mean(bh)
        return score_claim(hits, c.p, 0.5 if b is None else b, self.th, _seed(self.seed, key, "score", tag), b_case)

    def test_claim(self, c: Claim, hashes: set, key: str) -> dict:
        th = self.th
        per, hits, bh = {}, {}, {}
        for src, n in self.mix.items():
            cs = self._cases(c, src, n, hashes, key, True)
            bs = self._cases(c, src, n, hashes, key, False)
            hits[src] = [c.lo <= v <= c.hi for v in cs["obs"]]
            bh[src] = [c.lo <= v <= c.hi for v in bs["obs"]]
            per[src] = {"n": len(hits[src]), "hits": int(sum(hits[src])), "attempts": cs["attempts"],
                        "rejected": cs["rejected"], "collisions": cs["collisions"], "excluded": cs.get("excluded", 0),
                        "baseline_n": len(bh[src]), "baseline_b": _mean(bh[src]),
                        "baseline_collisions": bs["collisions"]}
            if src == "constructed":
                per[src]["booking_ok"] = bool(cs["booking_ok"] and bs["booking_ok"])
            if self.keep_hashes:                             # E9 unseen audit: every drawn case's local hash
                per[src]["case_hashes"], per[src]["baseline_hashes"] = list(cs["hashes"]), list(bs["hashes"])
        counted = [s for s in self.mix if self.mode == "e9" or s in ("natural", "shifted")]
        all_h = [h for s in counted for h in hits[s]]
        all_bh = [h for s in counted for h in bh[s]]
        pooled = _mean(all_bh)
        # each claim case is scored against its own source's base rate; b (TRIVIAL / INVARIANT) is their case-weighted
        # mean, so a source that gave no claim cases does not move b
        b_case = [(per[s]["baseline_b"] if per[s]["baseline_b"] is not None else (pooled if pooled is not None
                   else 0.5)) for s in counted for _ in hits[s]]
        b = _mean(b_case) if b_case else pooled
        out = {"per_source": per, "counted_sources": counted, "n_counted": len(all_h), "baseline_b": b,
               "baseline_b_pooled": pooled}
        lo, hi = obs_range_over_sampler(c, self.range_cfg, self.range_params, th.unfalsifiable_samples,
                                        _seed(self.seed, key, "range"), self.sampler)
        out["obs_range_sampler"] = [lo, hi]
        if self.mode == "e9":
            enough = len(all_h) >= th.n_min
        else:
            enough = all(per[s]["n"] >= th.n_min for s in ("natural", "shifted"))
        if not enough:
            out["verdict"] = "UNTESTABLE"
            return out
        if c.lo <= lo and hi <= c.hi:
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
            per_learner[a] = {"claims": len(mine), "reliability": reliability(scored),
                              "bh": {"family": len(sup), "survivors": sum(keep.values()) if keep else 0},
                              "verdicts": {v: sum(1 for r in mine if r["verdict"] == v) for v in VERDICTS}}
        report = {"schema": "crucible6.science.report/1", "mode": self.mode, "ledger_sha256": ledger.frozen_sha256,
                  "thresholds": dataclasses.asdict(self.th), "mix": self.mix, "seed": self.seed,
                  "claims": results, "learners": per_learner, "returned_to_agents": False}
        if results_path is not None:
            Path(results_path).parent.mkdir(parents=True, exist_ok=True)
            Path(results_path).write_text(json.dumps(report, indent=1, sort_keys=True, default=_default) + "\n")
        return report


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


__all__ = ["Tester", "VERDICTS", "SOURCES", "MULTIPLICITY", "UNDERCONFIDENT", "NO_SKILL", "IsolationError",
           "verdicts_digest"]
