"""cam_live.feedback.authority — when the learned value of consequences may influence policy updates (directive
sections 8, 11).

The learned value V (``feedback.value``) is a candidate replacement for the *provisional* goal value CAM already uses
for decisions whose verified outcome is still pending (``reward.inner`` goal term: the calibrated decision-time
prediction, else nothing). It gets weight only on prospective evidence that it predicts verified outcomes:

* **Prospective units.** A decision is noted once its consequences had ``note_after_s`` to be observed and before
  its verified progress is final: the learned value, the baseline (the provisional value in use today) and every
  never-trained control's value at that moment, with the value model's version. A decision whose verified progress
  was already final is not a unit. Notes are never re-scored by a later model.
* **The test** is RW's (``reward.validity.ProspectiveValidity``, reused unchanged): disjoint pairs in maturity order
  within an objective segment, scored by sign agreement with their later verified progress, anytime-valid betting
  e-processes, a fixed-sequence walk of the baseline weight over {1, .75, .5, .25, 0}, raised when the baseline is
  shown to agree better, lowered only when the learned value agrees better than the mixture in force *and* than every
  never-trained value network, the fixed "more of everything is better" proxy and each of their negations
  (intersection-union). Pairs are formed only within one model version.
* **Revocation** (directive 11: "reduce learned reward authority when it stops predicting"): a restartable betting
  e-process (``predict.lcl.RestartBetting``) on the learned value's *disagreement* with verified outcomes since its
  last promotion; when it rejects, authority returns to 0 and the promotion evidence starts afresh.
* **Tied baseline.** When the baseline gave every noted decision the same value (no provisional estimate exists, as
  in the debug stack), every mixture below 1 ranks pairs exactly like the learned value alone (RW D-RW2), so the
  evidence of the first step is all there is; a lowering then grants full weight and says so
  (``reason`` ``baseline_tied``).

``force`` fixes the authority without evidence: research arms only (the frozen / forced-learned controls).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..predict.lcl import RestartBetting
from ..reward.validity import ProspectiveValidity


@dataclass
class AuthorityConfig:
    enabled: bool = False
    step: float = 0.25
    alpha: float = 0.05
    revoke_alpha: float = 0.05
    note_after_s: float = 3600.0
    same_version: bool = True
    force: Optional[float] = None     # research arms only: fixed authority, no evidence


class ConsequenceAuthority:
    def __init__(self, n_controls: int, cfg: Optional[AuthorityConfig] = None):
        self.cfg = cfg or AuthorityConfig()
        self.n_controls = int(n_controls)
        self._new_evidence()
        self.mix = 1.0                          # weight of the baseline; authority = 1 - mix
        self.revoke = RestartBetting(self.cfg.revoke_alpha)
        self.history: List[Dict[str, Any]] = []
        self.baseline_values: set = set()
        self.n_revoked = 0
        self._seen_pairs = 0

    def _new_evidence(self) -> None:
        self.validity = ProspectiveValidity(step=self.cfg.step, alpha=self.cfg.alpha,
                                            same_version=self.cfg.same_version, n_placebo=self.n_controls)
        self._seen_pairs = 0

    @property
    def authority(self) -> float:
        if self.cfg.force is not None:
            return float(self.cfg.force)
        return round(1.0 - self.mix, 12)

    # ------------------------------------------------------------------------------------------- evidence
    def note(self, exp_id: str, *, segment: int, group: str, learned: float, baseline: float,
             controls: Sequence[float], version: str, ts: float = 0.0) -> None:
        self.baseline_values.add(round(float(baseline), 12))
        self.validity.note(exp_id, segment=segment, group=group, r_bootstrap=float(baseline), r_learned=float(learned),
                           ts=ts, version=version, r_placebo=list(controls))

    def pending(self) -> List[str]:
        return self.validity.pending()

    def resolve(self, exp_id: str, y: float, now: float = 0.0) -> Optional[Dict[str, Any]]:
        """A noted decision's verified progress became final. Returns the authority decision when a pair was
        scored (else None)."""
        if not self.validity.resolve(exp_id, y):
            return None
        return self._decide(now)

    def drop(self, exp_id: str, now: float = 0.0) -> Optional[Dict[str, Any]]:
        if not self.validity.drop(exp_id):
            return None
        return self._decide(now)

    def _decide(self, now: float) -> Dict[str, Any]:
        rec = list(self.validity.recent)
        new = rec[-(self.validity.n_pairs - self._seen_pairs):] if self.validity.n_pairs > self._seen_pairs else []
        self._seen_pairs = self.validity.n_pairs
        before = self.mix
        if self.mix < 1.0:
            for p in new:
                self.revoke.update(-float(p["scores"][-1]))       # the learned value disagreeing with verified
        if self.mix < 1.0 and self.revoke.log_w >= math.log(1.0 / self.cfg.revoke_alpha):
            self.mix = 1.0
            self.n_revoked += 1
            self._new_evidence()
            self.revoke = RestartBetting(self.cfg.revoke_alpha)
            out = {"action": "revoke", "reason": "learned_value_disagrees_with_verified_outcomes_since_promotion",
                   "mix_before": before, "mix_after": 1.0}
        else:
            d = self.validity.decide(self.mix)
            tied = len(self.baseline_values) <= 1
            after = d.mix_after
            reason = d.reason
            if d.action == "lower" and tied:
                after, reason = 0.0, "baseline_tied:" + d.reason
            if d.action in ("lower", "raise"):
                self.mix = after
                if d.action == "lower":
                    self.revoke = RestartBetting(self.cfg.revoke_alpha)
            out = {"action": d.action, "reason": reason, "mix_before": before, "mix_after": self.mix,
                   "pairs": d.n_pairs, "informative": d.n_informative, "mean": d.mean, "lower": d.lower,
                   "upper": d.upper, "e_up": d.wealth_up, "e_down": d.wealth_down}
        out.update(ts=now, authority=self.authority)
        if out["action"] != "hold" or not self.history or self.history[-1]["action"] != "hold":
            self.history.append(out)
        else:
            self.history[-1] = out
        if len(self.history) > 2048:
            del self.history[:len(self.history) - 2048]
        return out

    def summary(self) -> Dict[str, Any]:
        s = self.validity.summary()
        return {"authority": self.authority, "mix": self.mix, "revoked": self.n_revoked,
                "pairs": s.get("pairs"), "informative_pairs": s.get("informative_pairs"),
                "learned_agreement": s.get("concordance_learned"), "baseline_agreement": s.get("concordance_bootstrap"),
                "controls": s.get("placebo"), "controls_beaten": self.validity.placebos_beaten(),
                "e_learned_vs_mix": (s.get("by_mix", {}).get(f"{self.mix:g}") or {}).get("learned_minus_mix"),
                "forced": self.cfg.force}

    # ------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        return {"mix": self.mix, "validity": self.validity.state_dict(), "revoke": self.revoke.state_dict(),
                "history": self.history[-256:], "baseline_values": sorted(self.baseline_values)[:64],
                "revoked": self.n_revoked, "seen_pairs": self._seen_pairs}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.mix = float(d["mix"])
        self.validity.load_state_dict(d["validity"])
        self.revoke.load_state_dict(d["revoke"])
        self.history = list(d.get("history") or [])
        self.baseline_values = set(float(x) for x in d.get("baseline_values") or [])
        self.n_revoked = int(d.get("revoked", 0))
        self._seen_pairs = int(d.get("seen_pairs", 0))
