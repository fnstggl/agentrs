"""Priors of the revision engine: the cause prior, the description-length prior of each hypothesis component, and
their empirical-Bayes update across streams ("learning to diagnose").

Description lengths (nats; -log prior probability of the component within its cause; rough code lengths):
  * a time point (change onset, corruption onset) on the proposal grid ............ log(#grid points)
  * a context predicate ............................ log(#candidate predicates) - log P(support share | Beta)
  * a numeric threshold on a 5%-grid ................................................ log 20
  * a threshold shift d (share of the range) ............ log(mu) + d / mu - log 0.05 (exponential prior, mean mu)
  * a rule on another feature .......................... log(#features x 2 directions) + log 20
  * the scope of a reliability change ................................... log(1 + #sources)
  * reactivating an archived version ................................... log(#archived versions)
  * ``unknown`` .......................................................... ``unknown_dl``

``update_from(report)`` is an UNSUPERVISED empirical-Bayes step: it reads only what the engine concluded on a stream
(its cause posterior, the parameters of what it committed) -- never the generator's ground truth.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Any, Mapping

from .hypotheses import ALL_CAUSES

DEFAULT_CAUSE_PRIOR = {"H0": 0.30, "H1": 0.08, "H2": 0.10, "H3": 0.14, "H4": 0.12, "H5": 0.06, "H6": 0.12,
                       "unknown": 0.08}


@dataclasses.dataclass
class Priors:
    cause_alpha: dict[str, float] = dataclasses.field(
        default_factory=lambda: {c: 10.0 * p for c, p in DEFAULT_CAUSE_PRIOR.items()})
    hazard: tuple[float, float] = (1.0, 300.0)  # Gamma-like (changes, steps): change rate per step
    eta_base: tuple[float, float] = (1.0, 49.0)  # Beta prior of a source's baseline corruption rate
    eta_elevated: tuple[float, float] = (1.0, 3.0)  # Beta prior of eta after a reliability change
    exc_support: tuple[float, float] = (2.0, 18.0)  # Beta over the share of cases an exception covers
    shift_mu: float = 0.25  # mean |threshold shift| / feature range of a regime change
    unknown_dl: float = 8.0
    n_streams: int = 0
    # sufficient statistics of the empirical-Bayes updates
    stats: dict[str, Any] = dataclasses.field(default_factory=lambda: {
        "eta_base": [], "eta_elev": [], "support": [], "shift": [], "changes": 0.0, "steps": 0.0})

    def copy(self) -> "Priors":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------------------------ cause prior
    def cause_prior(self) -> dict[str, float]:
        s = sum(self.cause_alpha.values())
        return {c: self.cause_alpha.get(c, 0.0) / s for c in ALL_CAUSES}

    def log_cause(self, cause: str) -> float:
        cp = self.cause_prior()
        return sum(math.log(max(1e-9, cp[c])) for c in cause.split("+"))

    @property
    def change_rate(self) -> float:
        return self.hazard[0] / self.hazard[1]

    # ------------------------------------------------------------------------------------ description lengths
    @staticmethod
    def dl_grid(n: int) -> float:
        return math.log(max(1, n))

    def dl_predicate(self, n_candidates: int, support: float) -> float:
        a, b = self.exc_support
        s = min(0.975, max(0.025, support))
        logpdf = (a - 1) * math.log(s) + (b - 1) * math.log(1 - s) - _logbeta(a, b)
        return math.log(max(1, n_candidates)) - (logpdf + math.log(0.05))

    def dl_shift(self, d: float) -> float:
        mu = max(0.02, self.shift_mu)
        return math.log(mu) + abs(d) / mu - math.log(0.05)

    @staticmethod
    def dl_threshold() -> float:
        return math.log(20)

    @staticmethod
    def dl_new_rule(n_features: int) -> float:
        return math.log(max(1, 2 * n_features)) + math.log(20)

    # ------------------------------------------------------------------------------------ empirical Bayes
    def update_from(self, report: Mapping[str, Any]) -> None:
        """One stream's conclusions -> updated hyper-parameters (soft counts and moment matching)."""
        self.n_streams += 1
        for c, p in (report.get("cause_posterior") or {}).items():
            for part in c.split("+"):
                if part in self.cause_alpha:
                    self.cause_alpha[part] += float(p)
        st = self.stats
        st["changes"] += float(report.get("n_changes", 0))
        st["steps"] += float(report.get("n_steps", 0))
        self.hazard = (1.0 + st["changes"], 300.0 + st["steps"])
        st["eta_base"] += [float(v) for v in report.get("eta_base", [])]
        st["eta_elev"] += [float(v) for v in report.get("eta_elevated", [])]
        st["support"] += [float(v) for v in report.get("exception_support", [])]
        st["shift"] += [abs(float(v)) for v in report.get("shifts", [])]
        if len(st["eta_base"]) >= 3:
            self.eta_base = _beta_moments(st["eta_base"], prior=(1.0, 49.0), max_conc=200.0)
        if len(st["eta_elev"]) >= 2:
            self.eta_elevated = _beta_moments(st["eta_elev"], prior=(1.0, 3.0), max_conc=20.0)
        if len(st["support"]) >= 2:
            self.exc_support = _beta_moments(st["support"], prior=(2.0, 18.0), max_conc=60.0)
        if st["shift"]:
            n = len(st["shift"])
            self.shift_mu = (0.25 * 2 + sum(st["shift"])) / (2 + n)

    def to_state(self) -> dict[str, Any]:
        """Full serialisable state (``from_state`` restores it)."""
        d = dataclasses.asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()}

    @classmethod
    def from_state(cls, d: Mapping[str, Any]) -> "Priors":
        p = cls()
        for k, v in d.items():
            if k in ("hazard", "eta_base", "eta_elevated", "exc_support"):
                v = tuple(v)
            setattr(p, k, copy.deepcopy(v))
        return p

    def as_dict(self) -> dict[str, Any]:
        return {"cause_prior": {k: round(v, 4) for k, v in self.cause_prior().items()},
                "change_rate": round(self.change_rate, 5), "eta_base": [round(v, 3) for v in self.eta_base],
                "eta_elevated": [round(v, 3) for v in self.eta_elevated],
                "exc_support": [round(v, 3) for v in self.exc_support], "shift_mu": round(self.shift_mu, 4),
                "n_streams": self.n_streams}


def _logbeta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_moments(xs, prior: tuple[float, float], max_conc: float) -> tuple[float, float]:
    """Moment-matched Beta, shrunk towards ``prior`` (2 pseudo-observations of its mean) and with a capped
    concentration (a few streams must not make the prior dogmatic)."""
    n = len(xs)
    pm = prior[0] / sum(prior)
    m = (sum(xs) + 2 * pm) / (n + 2)
    m = min(0.95, max(0.003, m))
    v = sum((x - m) ** 2 for x in xs) / max(1, n - 1) if n > 1 else m * (1 - m) / 4
    v = max(v, 1e-5)
    conc = m * (1 - m) / v - 1
    conc = min(max_conc, max(2.0, conc))
    return (m * conc, (1 - m) * conc)
