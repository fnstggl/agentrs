"""cam_live.feedback.lcl_relevance — the learned objective relevance of verifiable intermediate outcomes, for LCL
(RF, live session's request 2026-12-03 (b); docs/RF.md section 6).

Why. LCL treats every independently verified positive intermediate outcome alike: the goal-free head
``lcl_verified`` is trained to predict *any* new verified positive (label 1), and the ordinary utility weights CAM's
repertoire of intermediate outcomes uniformly. A verified change that does not help the objective (a component the
feature does not need) - or that harms it (a decoy that breaks the acceptance check) - is reinforced exactly like one
that does. LCL cannot see harm at all: its objective reward is clipped at 0.

What. The consequence value of ``feedback.value`` (goal x metric-description network, ensemble, zero-initialised),
trained here from LCL's own trajectories as a return decomposition with explicit lags:

    y_t  ~  b(g) + sum_{k < H} sum_{m achieved at t - k}  w(g, m, lag k)        y = signed verified progress

every decision's verified objective progress (not clipped) explained by the verified positive intermediate outcomes of
the H decisions before it, each at its lag (the network's horizon input). Each progress is explained once, by what
preceded it, so an outcome is not credited with the base rate or with its neighbours' effects. A prerequisite earns
the progress its successors made possible, an irrelevant outcome nothing, a harmful one a negative value. Relevance:

    rho(g, m) = clamp(sum_{k < H} gamma^k w(g, m, k), 0, 1)       (units of objective progress)

Authority (unchanged machinery, ``feedback.authority``). Prospective units: a decision is noted once its verifiable
answers are in and before its return R_t is final, with the learned estimate V(g, events_t), the baseline LCL uses
today (the number of its verified positives: every positive worth 1) and the never-trained controls; resolved with R_t.
The weight LCL uses is ``w(g, m) = a rho(g, m) + (1 - a)`` (a = authority): without authority LCL is exactly as
before. ``fixed`` sets a (matched evaluations, like ``lcl.alpha_fixed``).

Where it enters LCL (``predict.lcl`` / ``lcl_agent``, switches ``lcl.relevance_*``): the soft label of
``lcl_verified`` (the largest weight among a decision's verified positives, instead of 1) and the repertoire weights
of the ordinary utility (proportional to w instead of uniform). LCL's goal-conditioned values Q(a | u) are unchanged:
how to achieve an outcome is learned whatever it is worth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from .authority import AuthorityConfig, ConsequenceAuthority
from .metrics import EVENT, PROV_VERIFIER, SCOPE_ARTIFACT, MetricDescriptor, MetricRegistry, split_metric
from .value import ConsequenceValue, Sample, ValueConfig

VERIFIABLE = "verifiable"


@dataclass
class RelevanceConfig:
    enabled: bool = False
    horizon: int = 6                  # decisions of verified objective progress credited to an outcome
    gamma: float = 0.9
    refit_every: int = 8
    min_samples: int = 16
    n_placebo: int = 8
    fixed: float = -1.0               # >= 0: fixed authority (matched evaluations); < 0: earned by evidence
    seed: int = 0

    @classmethod
    def from_lcl(cls, c: Any) -> "RelevanceConfig":
        return cls(enabled=bool(getattr(c, "relevance", False)), horizon=int(getattr(c, "relevance_horizon", 6)),
                   gamma=float(getattr(c, "gamma", 0.9)), fixed=float(getattr(c, "relevance_fixed", -1.0)),
                   seed=int(getattr(c, "relevance_seed", 0)))


def outcome_key(q: Any) -> str:
    """The metric of a verifiable question without its instance ids (``servicelab.healthy.cache``,
    ``discord.human_responses.*.*``)."""
    return split_metric(str(getattr(q, "metric", "") or ""))[0]


def verified_progress_of(rec: Any) -> Optional[float]:
    d = getattr(getattr(rec, "decision", None), "diagnostics", None)
    st = d.get("reward_signals") if isinstance(d, dict) else None
    if not isinstance(st, dict) or "verified_progress_delta" not in st:
        return None
    try:
        v = float(st["verified_progress_delta"])
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def positives(rec: Any) -> Tuple[List[Tuple[str, str]], bool]:
    """((metric key, description) of every verified positive verifiable answer of the decision, all answered?)."""
    res = getattr(rec, "result", None)
    qs = {q.query_id: q for q in list(getattr(rec, "pending_queries", []) or [])
          + list(getattr(res, "expected_outcomes", []) or []) if VERIFIABLE in (q.categories or [])}
    ans = {o.query_id: o for o in (getattr(rec, "outcomes", None) or []) if o.query_id in qs}
    out = []
    for qid, q in qs.items():
        o = ans.get(qid)
        if o is not None and o.verified and o.value is not None and float(o.value) > 0 and o.status == "observed":
            out.append((outcome_key(q), str(q.description or q.metric)))
    return out, all(qid in ans for qid in qs)


class LCLRelevance:
    def __init__(self, cfg: Optional[RelevanceConfig] = None, embed: Optional[Callable[[Sequence[str]], Any]] = None):
        self.cfg = cfg or RelevanceConfig(enabled=True)
        self.registry = MetricRegistry()
        self.value = ConsequenceValue(self.registry, ValueConfig(enabled=True, seed=self.cfg.seed,
                                                                 refit_every=self.cfg.refit_every,
                                                                 min_samples=self.cfg.min_samples,
                                                                 n_placebo=self.cfg.n_placebo), embed=embed)
        self.authority = ConsequenceAuthority(self.cfg.n_placebo + 1, AuthorityConfig(
            enabled=True, force=self.cfg.fixed if self.cfg.fixed >= 0 else None))
        self.text_key: Dict[str, str] = {}             # outcome description -> metric key
        self.noted: Dict[str, Dict[str, Any]] = {}
        self.trained: set = set()                      # decisions whose prospective note is resolved
        self.sampled: set = set()                      # decisions whose progress is a decomposition target
        self.counters: Dict[str, int] = {"notes": 0, "targets": 0, "refits": 0}
        self.journal_rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------------------------------- weights
    @property
    def a(self) -> float:
        return float(self.authority.authority)

    def rho(self, goal: str, key: str) -> float:
        if not key:
            return 0.0
        return max(0.0, min(1.0, self._sum_lags(goal, key, "provisional")))

    def _sum_lags(self, goal: str, key: str, field: str = "provisional") -> float:
        g = float(self.cfg.gamma)
        tot = 0.0
        for k in range(int(self.cfg.horizon)):
            v = self.value.value(goal, [_unit_event(key, k)])
            tot += g ** k * float(v[field])
        return tot

    def estimate(self, goal: str, keys: Sequence[str]) -> Dict[str, Any]:
        """The learned contribution of a decision's positives (sum of their relevances, unclamped) and every
        never-trained control's, for the prospective evidence."""
        g = float(self.cfg.gamma)
        learned, ctrl = 0.0, None
        for key in keys:
            for k in range(int(self.cfg.horizon)):
                v = self.value.value(goal, [_unit_event(key, k)])
                learned += g ** k * float(v["provisional"])
                pl = [g ** k * float(x) for x in v["placebo"]]
                ctrl = pl if ctrl is None else [a + b for a, b in zip(ctrl, pl)]
        if ctrl is None:
            ctrl = [0.0] * (len(self.value.placebos) + 1)
        return {"learned": learned, "controls": ctrl, "version": self.value.version}

    def weight(self, goal: str, key: str) -> float:
        """What a verified positive of ``key`` counts for in LCL's targets: 1 without authority (LCL as before)."""
        a = self.a
        if a <= 0 or not key:
            return 1.0
        return a * self.rho(goal, key) + (1.0 - a)

    def weight_text(self, goal: str, text: str) -> float:
        return self.weight(goal, self.text_key.get(text, ""))

    # ------------------------------------------------------------------------------------------- learning
    def _register(self, key: str, text: str) -> None:
        if key and self.registry.get(key) is None:
            self.registry.register(MetricDescriptor(key=key, meaning=text, unit="", kind="binary", semantics=EVENT,
                                                    scope=SCOPE_ARTIFACT, source="verifier", provenance=PROV_VERIFIER,
                                                    reliability=0.98, verified=True))
        if text:
            self.text_key.setdefault(text, key)

    def update(self, trajectories: Sequence[Tuple[str, Sequence[Any]]], now: float = 0.0) -> Dict[str, Any]:
        """Notes and targets from LCL's trajectories (objective id, its executed records in order; newest last).
        An objective other than the newest is finished: every return in it is final."""
        H, g = int(self.cfg.horizon), float(self.cfg.gamma)
        n_obj = len(trajectories)
        out = {"notes": 0, "targets": 0, "refits": 0, "decisions": []}
        for oi, (oid, recs) in enumerate(trajectories):
            recs = [r for r in recs if getattr(r, "result", None) is not None]
            finished = oi < n_obj - 1
            ys = [verified_progress_of(r) for r in recs]
            for t, rec in enumerate(recs):
                pos, answered = positives(rec)
                for key, text in pos:
                    self._register(key, text)
                goal = str(getattr(rec, "goal_text", "") or "")
                events = [_unit_tuple(k) for k, _ in pos]
                window = ys[t:t + H]
                final = all(y is not None for y in window) and (len(window) == H or finished)
                if rec.exp_id not in self.noted and answered and not final and rec.exp_id not in self.trained:
                    est = self.estimate(goal, [k for k, _ in pos]) if pos else {"learned": 0.0, "controls": [],
                                                                                 "version": self.value.version}
                    note = {"learned": float(est["learned"]), "baseline": float(len(pos)),
                            "controls": list(est["controls"]), "version": f"v{est['version']}", "n": len(pos)}
                    self.noted[rec.exp_id] = note
                    if pos and len(note["controls"]) == self.authority.n_controls:
                        self.authority.note(rec.exp_id, segment=oi, group=rec.exp_id, learned=note["learned"],
                                            baseline=note["baseline"], controls=note["controls"],
                                            version=note["version"], ts=now)
                    out["notes"] += 1
                    self.counters["notes"] += 1
                if final and rec.exp_id not in self.trained:
                    self.trained.add(rec.exp_id)
                    R = sum(g ** k * float(y) for k, y in enumerate(window))
                    if rec.exp_id in self.noted:
                        d = self.authority.resolve(rec.exp_id, R, now)
                        if d is not None:
                            out["decisions"].append(d)
                            if d["action"] != "hold":
                                self.journal_rows.append({"type": "lcl_relevance_authority", **d})
                # the decomposition target: this decision's progress explained by the outcomes before it, at their lags
                y_t = ys[t]
                if y_t is not None and rec.exp_id not in self.sampled:
                    prior = [positives(recs[t - k]) for k in range(min(H, t + 1))]
                    if all(ans for _, ans in prior):
                        self.sampled.add(rec.exp_id)
                        ev = [_unit_tuple(key, k) for k, (pp, _) in enumerate(prior) for key, _ in pp]
                        if self.value.add_sample(Sample(goal, ev, float(y_t), key=rec.exp_id)):
                            out["refits"] += 1
                            self.counters["refits"] += 1
                        out["targets"] += 1
                        self.counters["targets"] += 1
        if len(self.noted) > 20_000:
            for k in list(self.noted)[:len(self.noted) - 20_000]:
                self.noted.pop(k, None)
        out["authority"] = self.a
        return out

    def summary(self, goal: str = "") -> Dict[str, Any]:
        keys = sorted(k for k in self.registry.metrics)
        return {"authority": self.a, "counters": dict(self.counters), "value_version": self.value.version,
                "evidence": self.authority.summary(),
                "rho": {k: round(self.rho(goal, k), 4) for k in keys} if goal else {}}

    # ------------------------------------------------------------------------------------------- persistence
    def state_dict(self) -> Dict[str, Any]:
        return {"registry": self.registry.state_dict(), "value": self.value.state_dict(),
                "authority": self.authority.state_dict(), "text_key": dict(self.text_key),
                "noted": dict(list(self.noted.items())[-4096:]), "trained": sorted(self.trained)[-20_000:],
                "sampled": sorted(self.sampled)[-20_000:],
                "counters": dict(self.counters)}

    def load_state_dict(self, d: Mapping[str, Any], *, weights_only: bool = False) -> None:
        """``weights_only``: the learned network (and the metrics it knows) only - no evidence, notes or authority
        (a weights-only warm start: acquired knowledge, not acquired permission)."""
        self.registry.load_state_dict(d["registry"])
        self.text_key = dict(d.get("text_key") or {})
        self.value.load_state_dict(d["value"])
        if weights_only:
            return
        self.authority.load_state_dict(d["authority"])
        self.noted = dict(d.get("noted") or {})
        self.trained = set(d.get("trained") or [])
        self.sampled = set(d.get("sampled") or [])
        self.counters.update({k: int(v) for k, v in (d.get("counters") or {}).items()})


#: a lag of k decisions enters the value network's horizon input as k minutes (a decision-time scale; the network's
#: horizon features are smooth in log-time, so lags 0..H-1 are distinct inputs)
LAG_S = 60.0


def _unit_tuple(key: str, lag: int = 0) -> Tuple[str, float, Optional[float], float, str, str]:
    return (key, 1.0, float(lag) * LAG_S, 0.98, PROV_VERIFIER, EVENT)


class _Ev:
    """A minimal ConsequenceEvent stand-in for ``ConsequenceValue.value``."""

    def __init__(self, key: str, lag: int = 0):
        self.metric, self.delta, self.horizon_s, self.reliability = key, 1.0, float(lag) * LAG_S, 0.98
        self.provenance = PROV_VERIFIER


def _unit_event(key: str, lag: int = 0) -> Any:
    return _Ev(key, lag)
