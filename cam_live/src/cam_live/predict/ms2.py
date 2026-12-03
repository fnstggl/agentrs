"""cam_live.predict.ms2 — second-generation multiscale strategic and procedural intelligence: the mathematics
(operator directive 2026-12-03 "SECOND-GENERATION MULTISCALE CAUSAL, STRATEGIC AND PROCEDURAL INTELLIGENCE";
docs/MULTISCALE2.md). The agent's side is ``cam_live.ms2_agent``; everything here is a pure function or a small
state object, so each mechanism can be tested on deterministic cases and in the lightweight strategy lab
(``scripts/ms2_lab.py``) before it touches the real agent.

What changes against generation 1 (``predict.ms``) and why (MULTISCALE.md sections 6-9):

1. **Strategies are causal approaches, not tool families.** ``Strategy2`` = intended effect on the world, causal
   hypothesis (why it achieves the objective), expected intermediate outcomes (milestones), assumptions, the tools
   its author expects to use (any family; a soft prior, never a restriction) and a prior rating. Its learned
   representation is the shared network's encoding of that structured text (the same semantic goal encoder and
   decision latent as gen 1); tactical and operational values are conditioned on the *intended consequences*
   (``strategy_goal2``). Relevance of an action to a strategy is soft and bounded (``relevance_tilt``): listed
   tools are preferred by a bounded factor, every other authorised tool stays available.

2. **Three levels of evidence, kept apart.** *Procedural* progress (an action achieved the intermediate state change
   it attempted: verified intermediate outcomes) updates *execution competence* only. *Strategic* progress (verified
   objective progress, or an intermediate outcome whose predictive value for the objective has been *learned*,
   ``MilestoneModel``) updates the strategy's *effectiveness*. *Ultimate* achievement is the verified objective.
   An isolated intermediate success never establishes that a strategy works (gen 1: any verified positive made a
   strategy "working"); an execution failure never establishes that it does not.

3. **Delays are learned, censored and measured in productive steps.** ``DelayModel`` is a discrete-time hazard
   model of "productive steps until the first objective-level evidence, given the strategy is effective", learned
   across objectives as a mixture cure model (Farewell 1982; EM over censored pursuits whose effectiveness is
   unknown), starting from a heavy-tailed prior instead of uniform{1..8}. Missing outcomes are censored, not
   failures; the clock runs only on productive steps (an execution failure or an information action is not a test
   of effectiveness); a verified negative objective-level observation is a *confirmed* failure.

4. **Variable-duration (semi-Markov) values.** Decisions to success = a negative-binomial number of attempts
   (execution competence c) for each remaining productive step (the delay posterior), so a promising strategy with
   poor execution keeps its effectiveness and pays only in expected duration; the optimal-stopping value with the
   best alternative as fallback (gen 1's ``stopping_value``) is taken over that distribution.

5. **Decision kinds.** start / continue / adapt (execution failure, strategy still best: repair the tactic) /
   investigate (an alternative for its information value) / switch / terminate (confirmed failure) / suspend (its
   procedure is complete and its outcome is pending: it stays attributable while CAM does something else).

6. **Information is valued by its effect on decisions** (``InfoGate``). Information actions keep their full prior
   mass while decision-relevant uncertainty is open (strategy start, after an execution failure, or when the last
   information changed the next state-changing choice); consecutive information actions that did not change any
   decision lose value geometrically. Novel but decision-irrelevant observations therefore lose value; necessary
   ones keep it. Nothing forces outward actions: only information mass that measurably changed nothing is reduced.

7. **Authority from policy effectiveness** (``PolicyTest``): at the first ``k_rand`` points of an objective where the
   learned strategic policy and the unlearned bootstrap disagree, the choice is randomised with a bounded,
   recorded propensity; when the objective closes, the doubly robust estimate of (learned - bootstrap) eventual
   verified return of those points feeds an anytime-valid betting test. One-step forecast accuracy (gen 1's test)
   is still measured, but only as model calibration (``CalibrationLog``), never as authority.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .lcl import RestartBetting

INFO_PREFIXES = ("internal.",)
INFO_OPS = ("wait",)


# ================================================================================================ strategies
@dataclass
class Strategy2:
    """A strategy as a causal approach to the objective (directive 1)."""
    sid: str
    effect: str                                        # intended effect on the world
    hypothesis: str = ""                               # why / how it achieves the objective
    milestones: List[str] = field(default_factory=list)   # expected intermediate outcomes, in order
    assumptions: str = ""
    tools: List[str] = field(default_factory=list)     # tools its author expects to use (any family; soft prior)
    source: str = "generated"                          # generated | structural | simulated
    p0: Optional[float] = None                         # author's rating P(achieves the objective)

    @property
    def ops(self) -> List[str]:
        """The tools it lists (the interface generation-1 code reads: recovery, credit)."""
        return self.tools

    @property
    def text(self) -> str:
        """The structured text the shared network encodes (its learned representation's input)."""
        s = self.effect.strip()
        if self.hypothesis:
            s += f"; because {self.hypothesis.strip()}"
        if self.milestones:
            s += "; expected: " + ", then ".join(m.strip() for m in self.milestones if m.strip())
        if self.assumptions:
            s += f"; assumes {self.assumptions.strip()}"
        return s[:600]

    def to_dict(self) -> Dict[str, Any]:
        return {"sid": self.sid, "effect": self.effect, "hypothesis": self.hypothesis,
                "milestones": list(self.milestones), "assumptions": self.assumptions, "tools": list(self.tools),
                "source": self.source, "p0": self.p0}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Strategy2":
        return cls(str(d["sid"]), str(d.get("effect", d.get("text", ""))), str(d.get("hypothesis", "")),
                   list(d.get("milestones") or []), str(d.get("assumptions", "")), list(d.get("tools") or
                                                                                     d.get("ops") or []),
                   str(d.get("source", "generated")), d.get("p0"))


def strategy_goal2(objective: str, s: "Strategy2") -> str:
    """The goal the tactical / operational levels are evaluated for: the objective with the strategy's intended
    consequences (not its tool names)."""
    out = f"{str(objective).strip()}\nCAM's approach: {s.effect.strip()}"
    if s.hypothesis:
        out += f" (because {s.hypothesis.strip()})"
    if s.milestones:
        out += "\nexpected intermediate outcomes: " + "; ".join(m.strip() for m in s.milestones[:6])
    return out


def is_info(op: str) -> bool:
    return op in INFO_OPS or any(op.startswith(p) for p in INFO_PREFIXES)


def listed(op: str, tools: Sequence[str]) -> bool:
    """Is ``op`` one of the tools a strategy's author listed (exact names; entries ending in '.' are families)."""
    for t in tools or ():
        if t.endswith(".") or t.endswith("*"):
            if op.startswith(t.rstrip("*")):
                return True
        elif op == t:
            return True
    return False


def relevance_tilt(p: Sequence[float], rel: Sequence[float], kappa: float) -> List[float]:
    """Soft, bounded intra-option policy: p'(a) proportional to p(a) (1 + (kappa - 1) rel(a)), rel in [0, 1]. The
    likelihood ratio of any two actions changes by at most kappa, zero mass stays zero, every action with mass keeps
    it (no tool is excluded because it is outside the strategy's families)."""
    q = [float(x) * (1.0 + (float(kappa) - 1.0) * min(1.0, max(0.0, float(r)))) for x, r in zip(p, rel)]
    s = sum(q)
    return [x / s for x in q] if s > 0 else [float(x) for x in p]


def parse_generated2(text: str, tool_names: Sequence[str], k: int) -> List[Strategy2]:
    """Lines ``STRATEGY: <intended effect> | WHY: <causal hypothesis> | EXPECT: <m1>; <m2> | TOOLS: <names> |
    P: <0-1>`` of the backbone's answer. Unknown tools are dropped; a family name stands for its tools."""
    names = list(tool_names)
    fams = {n.split(".", 1)[0] for n in names if "." in n}
    out: List[Strategy2] = []
    for ln in str(text or "").splitlines():
        ln = ln.replace("**", "").replace("__", "").replace("`", "")
        ln = ln.strip().lstrip("-*#0123456789.) ").strip()
        if not ln.upper().startswith("STRATEGY"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        body = parts[0].split(":", 1)[-1].strip().strip("\"'")
        if len(body) < 8:
            continue
        s = Strategy2(sid="", effect=body[:300])
        for p in parts[1:]:
            key, _, val = p.partition(":")
            key = key.strip().upper()
            val = val.strip()
            if key.startswith("WHY") or key.startswith("HYP"):
                s.hypothesis = val[:300]
            elif key.startswith("EXPECT") or key.startswith("MILE"):
                s.milestones = [m.strip()[:120] for m in val.replace(",", ";").split(";") if m.strip()][:6]
            elif key.startswith("ASSUM"):
                s.assumptions = val[:200]
            elif key.startswith("TOOL"):
                ops = []
                for tok in val.replace(";", ",").split(","):
                    tok = tok.strip().strip("`'\" ")
                    if tok in names:
                        ops.append(tok)
                    elif tok.rstrip(".*") in fams:
                        ops.append(tok.rstrip(".*") + ".")
                s.tools = sorted(set(ops))
            elif key.startswith("P"):
                try:
                    v = float(val.split()[0].rstrip("%"))
                    s.p0 = min(1.0, max(0.0, v / 100.0 if v > 1.0 else v))
                except (ValueError, IndexError):
                    s.p0 = None
        out.append(s)
        if len(out) >= k:
            break
    return out


# ================================================================================================ delays
@dataclass
class DelayModel:
    """Discrete-time hazard of D = productive steps of an *effective* strategy until its first objective-level
    evidence, D in 1..H, learned with censoring as a mixture cure model: a pursuit that ended without evidence after
    c productive steps is either ineffective or effective with D > c; EM weights it by P(effective | survived c).
    Prior (``prior_kind``): ``umix`` - a mixture of uniform delays on 1..m for m in ``prior_ranges`` with weights
    ``prior_weights`` (heavy-tailed, but with increasing hazard within each range: persisting through part of a
    range brings the evidence nearer); ``geom`` - a mixture of geometric delays with means ``prior_means``
    (decreasing hazard: the longer without evidence, the longer the expected remaining wait - measured in the lab to
    abandon effective strategies too early). Worth ``prior_n`` pseudo-pursuits; the base rate of effectiveness has a
    Beta(prior_n p_eff0, prior_n (1-p_eff0)) prior."""
    H: int = 48
    prior_kind: str = "umix"
    prior_ranges: Tuple[int, ...] = (4, 8, 16, 32)
    prior_weights: Tuple[float, ...] = (0.35, 0.35, 0.2, 0.1)
    prior_means: Tuple[float, ...] = (1.5, 4.0, 10.0, 30.0)
    prior_n: float = 4.0
    p_eff0: float = 0.5
    events: List[int] = field(default_factory=list)     # observed delays (effective pursuits)
    censored: List[int] = field(default_factory=list)   # productive steps of pursuits that ended without evidence
    _haz: Optional[List[float]] = None
    _p: Optional[float] = None
    parent: Optional["DelayModel"] = None             # hierarchical: a strategy's own model shrinks to its parent's

    def prior_pmf(self) -> List[float]:
        if self.parent is not None:                   # the pooled (parent) model's current delay distribution
            S = self.parent.survival()
            return [0.0] + [max(0.0, S[d - 1] - S[d]) for d in range(1, self.H)] + [max(0.0, S[self.H - 1])]
        pm = [0.0] * (self.H + 1)
        if self.prior_kind == "umix":
            tw = sum(self.prior_weights)
            for m, w in zip(self.prior_ranges, self.prior_weights):
                m = max(1, min(self.H, int(m)))
                for d in range(1, m + 1):
                    pm[d] += w / tw / m
            return pm
        for m in self.prior_means:
            q = 1.0 / max(1.0, m)
            for d in range(1, self.H + 1):
                pm[d] += q * (1 - q) ** (d - 1) / len(self.prior_means)
        tail = 1.0 - sum(pm[1:])
        pm[self.H] += max(0.0, tail)                     # the mass beyond H sits at H (censoring horizon)
        return pm

    def _fit(self) -> None:
        pm0 = self.prior_pmf()
        S0 = [1.0] * (self.H + 2)
        for d in range(1, self.H + 1):
            S0[d] = S0[d - 1] - pm0[d]
        h0 = [0.0] + [pm0[d] / S0[d - 1] if S0[d - 1] > 1e-12 else 1.0 for d in range(1, self.H + 1)]
        ev = [min(self.H, max(1, int(x))) for x in self.events]
        ce = [min(self.H, max(0, int(x))) for x in self.censored]
        p = self.p_eff0
        haz = h0[:]
        for _ in range(12 if ce else 1):
            S = [1.0] * (self.H + 1)
            for d in range(1, self.H + 1):
                S[d] = S[d - 1] * (1 - haz[d])
            w = [p * S[c] / (p * S[c] + 1 - p) if (p * S[c] + 1 - p) > 1e-12 else 0.0 for c in ce]
            at_risk = [0.0] * (self.H + 2)
            n_ev = [0.0] * (self.H + 2)
            for d in ev:
                n_ev[d] += 1.0
                for j in range(1, d + 1):
                    at_risk[j] += 1.0
            for c, wi in zip(ce, w):
                for j in range(1, c + 1):
                    at_risk[j] += wi
            prior_risk = [self.prior_n * S0[j - 1] for j in range(self.H + 1)]
            haz = [0.0] + [(self.prior_n * S0[j - 1] * h0[j] + n_ev[j]) / (prior_risk[j] + at_risk[j])
                           if (prior_risk[j] + at_risk[j]) > 1e-12 else h0[j] for j in range(1, self.H + 1)]
            p = (self.prior_n * self.p_eff0 + len(ev) + sum(w)) / (self.prior_n + len(ev) + len(ce))
        self._haz, self._p = haz, p

    def hazard(self) -> List[float]:
        if self._haz is None or self.parent is not None:
            self._fit()
        return self._haz  # type: ignore[return-value]

    def base_rate(self) -> float:
        if self._p is None or self.parent is not None:
            self._fit()
        return float(self._p)  # type: ignore[arg-type]

    def survival(self) -> List[float]:
        h = self.hazard()
        S = [1.0] * (self.H + 1)
        for d in range(1, self.H + 1):
            S[d] = S[d - 1] * (1 - h[d])
        return S

    def remaining_pmf(self, k: int) -> List[Tuple[int, float]]:
        """P(D = k + r | D > k), r = 1..H-k (the remaining productive steps of an effective strategy)."""
        S = self.survival()
        h = self.hazard()
        k = min(max(0, int(k)), self.H - 1)
        out = []
        for d in range(k + 1, self.H + 1):
            pd = S[d - 1] * h[d] / S[k] if S[k] > 1e-12 else 0.0
            if d == self.H:
                pd = S[d - 1] / S[k] if S[k] > 1e-12 else 0.0     # everything left sits at the horizon
            out.append((d - k, pd))
        return out

    def observe(self, delay: Optional[int], censored_at: Optional[int] = None) -> None:
        if delay is not None:
            self.events.append(int(delay))
        elif censored_at is not None and censored_at > 0:
            self.censored.append(int(censored_at))
        self._haz = self._p = None
        if len(self.events) + len(self.censored) > 512:
            self.events, self.censored = self.events[-256:], self.censored[-256:]

    def state_dict(self) -> Dict[str, Any]:
        return {"events": list(self.events[-256:]), "censored": list(self.censored[-256:])}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.events = [int(x) for x in d.get("events") or []]
        self.censored = [int(x) for x in d.get("censored") or []]
        self._haz = self._p = None


class DelayFamily:
    """A pooled delay model and one per strategy key (a strategy kind recurring across objectives: its text, or the
    nearest known strategy), each shrunk to the pooled one with ``child_n`` pseudo-pursuits: a strategy with its
    own history uses its own delays, an unfamiliar one the pooled distribution."""

    def __init__(self, child_n: float = 2.0, **kw: Any):
        self.pool = DelayModel(**kw)
        self.child_n = float(child_n)
        self.kids: Dict[str, DelayModel] = {}

    def get(self, key: Optional[str]) -> DelayModel:
        if key is None or key not in self.kids:
            return self.pool
        return self.kids[key]

    def observe(self, key: Optional[str], delay: Optional[int], censored_at: Optional[int] = None) -> None:
        self.pool.observe(delay, censored_at)
        if key is not None:
            k = self.kids.setdefault(key, DelayModel(H=self.pool.H, prior_n=self.child_n, parent=self.pool))
            k.observe(delay, censored_at)

    def state_dict(self) -> Dict[str, Any]:
        return {"pool": self.pool.state_dict(), "kids": {k: v.state_dict() for k, v in list(self.kids.items())[-64:]}}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.pool.load_state_dict(d.get("pool") or {})
        self.kids = {}
        for k, v in (d.get("kids") or {}).items():
            m = DelayModel(H=self.pool.H, prior_n=self.child_n, parent=self.pool)
            m.load_state_dict(v)
            self.kids[k] = m


# ================================================================================================ milestones
@dataclass
class MilestoneModel:
    """What intermediate outcomes say about the strategy (directive 3B), learned from experience: for a verified
    positive intermediate outcome of kind m produced under a strategy, the Bayes factor
        BF_m = P(m observed in a pursuit | the pursuit achieved the objective) / P(m observed | it did not)
    with Beta(1, 1) priors on both rates - so an outcome kind that has not yet been seen to discriminate carries no
    weight (BF ~ 1): superficial procedural success does not establish a strategy. Pursuits that ended without the
    objective count as "did not" with weight 1 - P(effective) at their end (they may have been abandoned early)."""
    a_pos: Dict[str, float] = field(default_factory=dict)     # m seen in achieving pursuits
    n_pos: float = 0.0                                         # achieving pursuits
    a_neg: Dict[str, float] = field(default_factory=dict)     # m seen in non-achieving pursuits (weighted)
    n_neg: float = 0.0
    bf_max: float = 4.0

    @staticmethod
    def kind(metric: str) -> str:
        """The outcome kind: the metric up to its last '.' plus the entity (exact) - e.g. ``servicelab.healthy.cache``;
        ``family`` gives the prefix (``servicelab.healthy.``)."""
        return str(metric)

    @staticmethod
    def family(metric: str) -> str:
        m = str(metric)
        return m.rsplit(".", 1)[0] + "." if "." in m else m

    def bf(self, metric: str) -> float:
        def one(key: str) -> Tuple[float, float]:
            pp = (self.a_pos.get(key, 0.0) + 1.0) / (self.n_pos + 2.0)
            pn = (self.a_neg.get(key, 0.0) + 1.0) / (self.n_neg + 2.0)
            return pp / pn, self.a_pos.get(key, 0.0) + self.a_neg.get(key, 0.0)
        b, n = one(self.kind(metric))
        if n < 3:
            b, _ = one(self.family(metric))
        return float(min(self.bf_max, max(1.0 / self.bf_max, b)))

    def observe_pursuit(self, metrics: Sequence[str], achieved: bool, w_ineffective: float = 1.0) -> None:
        keys = set()
        for m in metrics:
            keys.add(self.kind(m))
            keys.add(self.family(m))
        if achieved:
            self.n_pos += 1.0
            for k in keys:
                self.a_pos[k] = self.a_pos.get(k, 0.0) + 1.0
        else:
            w = min(1.0, max(0.0, float(w_ineffective)))
            self.n_neg += w
            for k in keys:
                self.a_neg[k] = self.a_neg.get(k, 0.0) + w

    def state_dict(self) -> Dict[str, Any]:
        return {"a_pos": dict(self.a_pos), "n_pos": self.n_pos, "a_neg": dict(self.a_neg), "n_neg": self.n_neg}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.a_pos = {k: float(v) for k, v in (d.get("a_pos") or {}).items()}
        self.a_neg = {k: float(v) for k, v in (d.get("a_neg") or {}).items()}
        self.n_pos, self.n_neg = float(d.get("n_pos", 0.0)), float(d.get("n_neg", 0.0))


# ================================================================================================ evidence
@dataclass
class Evidence2:
    """One strategy's evidence in the current objective (from its own actions only)."""
    k_prod: int = 0          # productive steps of the current pursuit without objective-level evidence
    k_max: int = 0           # longest such run over its pursuits (the delay is a property of the strategy)
    attempts: int = 0        # state-changing attempts with a matured procedural verdict
    exec_ok: int = 0         # of which the intended intermediate change was verified (or no verification exists)
    exec_fail: int = 0       # verified procedural failures
    obj_pos: int = 0         # verified objective-level progress events
    k_after: int = 0         # credited decisions after the first objective-level progress
    pos_after: int = 0
    confirmed_fail: bool = False      # a verified negative objective-level observation of this strategy
    milestones: List[str] = field(default_factory=list)   # verified positive intermediate outcome metrics
    last_exec_failed: bool = False
    pending: int = 0         # its actions whose verification is still pending
    n: int = 0               # decisions under it
    info: int = 0            # information actions under it
    complete: bool = False   # its procedure has nothing left to do (only the outcome is awaited; lab / environments
                             # that report it)


@dataclass
class Est2:
    v: float
    sd: float
    p_eff: float
    c_exec: float
    prod: float              # productivity: P(a decision under it is a state-changing attempt)
    f_obj: float             # P(objective-level evidence at its next decision)
    f_exec: float            # P(its next state-changing attempt succeeds procedurally)
    rem: float               # expected remaining decisions to objective-level evidence, given effective
    p_complete: float        # P(success within the remaining budget)


def competence(ev: Evidence2, a0: float = 2.0, b0: float = 1.0) -> float:
    """Execution competence: P(an attempt achieves its intended intermediate change), Beta(a0, b0) prior. Recent
    success weighs as much as old failure: an adapted tactic that works restores competence."""
    return (ev.exec_ok + a0) / (ev.attempts + a0 + b0)


def time_pmf(rem_pmf: Sequence[Tuple[int, float]], c: float, R: int) -> List[float]:
    """P(T = t), t = 1..R, T = decisions until the remaining r productive steps are done when each decision is
    productive with probability c (negative binomial for each r, mixed over the remaining-delay posterior)."""
    R = max(0, int(R))
    c = min(1.0, max(1e-3, float(c)))
    out = [0.0] * (R + 1)
    for r, w in rem_pmf:
        if w <= 0 or r > R:
            continue
        # NB: P(T = t) = C(t-1, r-1) c^r (1-c)^(t-r), t >= r
        lc = math.log(c)
        l1c = math.log(1 - c) if c < 1 else -1e9
        for t in range(r, R + 1):
            lp = math.lgamma(t) - math.lgamma(r) - math.lgamma(t - r + 1) + r * lc + (t - r) * l1c
            out[t] += w * math.exp(lp)
    return out


def stopping_value2(P: float, pt: Sequence[float], gamma: float, R: int, fallback: float) -> Tuple[float, float]:
    """max over tau in 0..R of [P sum_{t<=tau} gamma^t pt(t) + gamma^tau (1 - P F(tau)) fallback]: pursuing a strategy
    with the option to abandon it after tau decisions for the fallback (the best alternative started afresh).
    Returns (value, P(success by the optimal tau))."""
    best, best_ps = float(fallback), 0.0
    acc, F = 0.0, 0.0
    for tau in range(1, max(0, int(R)) + 1):
        if tau < len(pt):
            acc += gamma ** tau * pt[tau]
            F += pt[tau]
        val = P * acc + gamma ** tau * (1.0 - P * F) * fallback
        if val > best + 1e-12:
            best, best_ps = val, P * F
    return best, best_ps


def productivity(ev: Evidence2, a0: float = 1.5, b0: float = 0.5) -> float:
    """P(a decision under the strategy is a state-changing attempt), Beta(a0, b0) prior: information decisions are
    not evidence about effectiveness, but they cost time - an approach that only reads never reaches its outcome
    (live: Ornith's read-first strategies; ServiceLab-Causal smoke run: entrenchment on a read-only approach)."""
    return (ev.n - ev.info + a0) / (ev.n + a0 + b0)


def estimate2(ev: Evidence2, p0: float, delay: DelayModel, milestones: Optional[MilestoneModel], gamma: float,
              R: int, fallback: float, use_milestones: bool = True, exec_split: bool = True,
              use_prod: bool = True) -> Est2:
    """The unlearned (bootstrap) estimate of one strategy, generation 2. ``exec_split`` false: execution failures
    count as productive steps without evidence (generation 1's confusion of execution with strategy). Decisions per
    productive step: 1 / (competence x productivity)."""
    R = max(0, int(R))
    pr = productivity(ev) if use_prod else 1.0
    c = competence(ev) if exec_split else 1.0
    if ev.confirmed_fail:
        return Est2(0.0, 1e-3, 0.0, c, pr, 0.0, c, float("inf"), 0.0)
    if ev.obj_pos > 0:                        # verified strategic progress: it works; next evidence at rate rho
        rho = min(1.0, (min(ev.pos_after, ev.k_after) + 1.0) / (ev.k_after + 2.0)) * pr
        x = gamma * (1.0 - rho)
        v = gamma * rho * (1.0 - x ** R) / (1.0 - x) if R > 0 else 0.0
        return Est2(v, math.sqrt(rho * (1 - rho)) * v + 1e-3, 1.0, c, pr, rho, c, 1.0 / max(rho, 1e-6),
                    1.0 - (1 - rho) ** R)
    odds = p0 / max(1e-9, 1.0 - p0)
    if use_milestones and milestones is not None:
        for m in dict.fromkeys(ev.milestones):
            odds *= milestones.bf(m)
    p0m = odds / (1.0 + odds)
    S = delay.survival()
    km = min(int(ev.k_max), delay.H)
    P = p0m * S[km] / (p0m * S[km] + 1.0 - p0m) if (p0m * S[km] + 1.0 - p0m) > 1e-12 else 0.0
    kc = min(int(ev.k_prod), km)
    rem = delay.remaining_pmf(kc)
    pt = time_pmf(rem, c * pr, R)
    v, ps = stopping_value2(P, pt, gamma, R, fallback)
    n = sum(w for _, w in rem)
    f_obj = P * (pt[1] if len(pt) > 1 else 0.0)
    mrem = sum(r * w for r, w in rem) / n / max(1e-6, c * pr) if n > 0 else float("inf")
    mg = sum(gamma ** t * pt[t] for t in range(1, len(pt)))
    return Est2(v, math.sqrt(max(P * (1 - P), 0.0)) * mg + 1e-3, P, c, pr, f_obj, c, mrem, ps)


# ================================================================================================ decisions
def _phi(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _Phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def vpi(mu: float, sd: float, best: float) -> float:
    if sd <= 1e-9:
        return max(0.0, mu - best)
    d = (best - mu) / sd
    return sd * (_phi(d) - d * _Phi(-d))


def decide2(rows: List[Dict[str, Any]], cur: Optional[str], switch_cost: float, w_R: float, use_vpi: bool = True,
            suspend: bool = True, vpi_scale: float = 1.0) -> Dict[str, Any]:
    """The strategic decision. ``rows``: per strategy {sid, v, sd, p_eff, confirmed_fail, complete, last_exec_failed,
    pending}; v is the value of continuing for the current strategy, of starting afresh for the others.
    index = v + w_R VPI(sd) - xi [s != current]. Kinds: start | continue | adapt | investigate | switch | terminate |
    suspend | none."""
    live = [r for r in rows if not r.get("confirmed_fail")]
    if not live:
        return {"sid": None, "kind": "none" if cur is None else "terminate"}
    cand = live
    curr = next((r for r in live if r["sid"] == cur), None)
    if suspend and curr is not None and curr.get("complete") and curr.get("pending", 0) > 0:
        # its procedure is complete and its outcome is pending: nothing more to do through it now - pursue the best
        # alternative meanwhile (the pending outcome stays attributed to it)
        others = [r for r in live if r["sid"] != cur]
        if others:
            b = max(others, key=lambda r: (round(r["v"], 9), r.get("tie", 0.0)))
            return {"sid": b["sid"], "kind": "suspend", "suspended": cur}
    vb = max(r["v"] for r in cand)
    for r in cand:
        r["vpi"] = (vpi_scale * w_R * vpi(r["v"], r.get("sd") or 0.0, vb)) if (use_vpi and r["v"] < vb) else 0.0
        r["index"] = r["v"] + r["vpi"] - (switch_cost if (cur is not None and r["sid"] != cur) else 0.0)
    best = max(cand, key=lambda r: (round(r["index"], 9), r.get("tie", 0.0)))
    if cur is None or (curr is None and any(r["sid"] == cur for r in rows)):
        if cur is not None:
            return {"sid": best["sid"], "kind": "terminate", "terminated": cur}
        return {"sid": best["sid"], "kind": "start"}
    if curr is None:                                         # current no longer eligible
        return {"sid": best["sid"], "kind": "switch"}
    if best["sid"] == cur:
        return {"sid": cur, "kind": "adapt" if curr.get("last_exec_failed") else "continue"}
    kind = "switch" if best["v"] - switch_cost >= curr["v"] else "investigate"
    return {"sid": best["sid"], "kind": kind}


# ================================================================================================ information
@dataclass
class InfoGate:
    """Value of information actions from their effect on what CAM does next (directive 2, VOI). ``streak`` counts
    consecutive information decisions since the last state-changing attempt or strategic event (start / switch /
    adapt after an execution failure): the first information action after an attempt keeps its full prior mass,
    each further one in a row multiplies the information mass by ``decay`` (floor ``floor``) - repeated reading,
    checking and deliberation lose value unless something is done with what was learned; one attempt reopens it.
    Information is never excluded. (A first version also reopened the gate whenever the policy's preferred state-
    changing operation changed after a read; with a debug-scale policy that preference changes at random, so the
    gate almost never closed - ServiceLab-Causal trace, docs/MULTISCALE2.md section 4. ``after_info`` still records
    whether the preference changed, as a diagnostic.)"""
    decay: float = 0.35
    floor: float = 0.02
    streak: int = 0
    last_choice: Optional[str] = None
    changed: int = 0
    unchanged: int = 0

    def factor(self) -> float:
        return max(self.floor, self.decay ** self.streak)

    def open(self) -> None:
        self.streak = 0

    def after_action(self) -> None:
        """A state-changing attempt was executed: what was learned has been acted on."""
        self.streak = 0

    def after_info(self, preferred_before: Optional[str], preferred_after: Optional[str]) -> bool:
        ch = preferred_before is not None and preferred_after is not None and preferred_before != preferred_after
        if ch:
            self.changed += 1
        else:
            self.unchanged += 1
        self.streak += 1
        return ch

    def state_dict(self) -> Dict[str, Any]:
        return {"streak": self.streak, "last_choice": self.last_choice, "changed": self.changed,
                "unchanged": self.unchanged}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        self.streak = int(d.get("streak", 0))
        self.last_choice = d.get("last_choice")
        self.changed, self.unchanged = int(d.get("changed", 0)), int(d.get("unchanged", 0))


# ================================================================================================ authority
@dataclass
class PolicyPoint:
    t: int                   # decision index in the objective
    chose_learned: bool
    q: float                 # P(follow the learned preference) at this point
    qhat_l: float            # learned model's value of the learned choice (predictable control variate)
    qhat_b: float            # ... of the bootstrap's choice


class PolicyTest:
    """Authority from demonstrated policy effectiveness (directive 4).

    ``mode = "remainder"`` (default): at the *first* point of an objective where the learned strategic policy's choice
    differs from the bootstrap's (before it the two act identically), a coin with P(learned) = q = clip(lambda, q_min,
    1 - q_min) decides which policy controls every strategic decision for the rest of the objective. When the
    objective closes, the doubly robust score
        s = (Y - Qhat(A)) (I / q - (1 - I) / (1 - q)) + Qhat(l) - Qhat(b),
    Y = the verified discounted return from that point to the objective's end, is an unbiased estimate of the value of
    the learned policy minus the bootstrap's from there on (for any predictable Qhat); |s| <= 1 / q_min for Y, Qhat
    in [0, 1], so x = q_min s in [-1, 1] has E[x] <= 0 when the learned policy is no better, and feeds an anytime-valid
    restart betting test once per objective. ``mode = "points"``: the first ``k_rand`` disagreement points are each
    randomised and control returns to the mixture afterwards - this measures one-step deviations, not the policy,
    and in the strategy lab it never granted authority to a learned policy that was much better (section 2).
    Authority = log-wealth / log(1/alpha), clipped; it falls again when the evidence turns. The learned policy's share
    of the randomised objectives is q = clip(authority, q_min, 1 - q_min): ``q_min`` of them while it is untested
    (bounded exploration), up to 1 - q_min once it has earned authority (the bootstrap keeps q_min so degradation can
    still be detected). With q_min = 0.5 the share stays 1/2 whatever the evidence (strategy lab, misleading ratings:
    authority 0.70 after 150 objectives changed nothing)."""

    def __init__(self, alpha: float = 0.05, q_min: float = 0.2, k_rand: int = 2, seed: int = 0,
                 mode: str = "remainder"):
        self.alpha, self.q_min, self.k_rand, self.mode = float(alpha), float(q_min), int(k_rand), str(mode)
        self.test = RestartBetting(alpha=alpha)
        self.rng = random.Random(f"ms2-policy:{seed}")
        self.points: List[PolicyPoint] = []
        self.controller: Optional[bool] = None             # remainder mode: does the learned policy control now?
        self.history: List[Dict[str, float]] = []

    def level(self) -> float:
        return float(max(0.0, min(1.0, self.test.log_w / math.log(1.0 / self.alpha))))

    def choose(self, t: int, lam: float, qhat_l: float, qhat_b: float) -> Tuple[bool, Optional[float]]:
        """At a disagreement point: (follow the learned choice?, q or None when the point is not randomised)."""
        q = min(1.0 - self.q_min, max(self.q_min, float(lam))) if self.q_min < 0.5 else 0.5
        if self.mode == "remainder":
            if self.controller is not None:
                return self.controller, None
            i = self.rng.random() < q
            self.controller = bool(i)
            self.points.append(PolicyPoint(int(t), bool(i), q, float(qhat_l), float(qhat_b)))
            return i, q
        if len(self.points) >= self.k_rand:
            return (lam >= 0.5), None
        i = self.rng.random() < q
        self.points.append(PolicyPoint(int(t), bool(i), q, float(qhat_l), float(qhat_b)))
        return i, q

    def close(self, returns_from: Sequence[float]) -> Optional[float]:
        """The objective closed; ``returns_from[t]``: verified discounted return from decision t to its end."""
        self.controller = None
        if not self.points:
            return None
        tot = 0.0
        for p in self.points:
            Y = min(1.0, max(0.0, float(returns_from[p.t]) if p.t < len(returns_from) else 0.0))
            qa = p.qhat_l if p.chose_learned else p.qhat_b
            w = (1.0 / p.q) if p.chose_learned else (-1.0 / (1.0 - p.q))
            # each point's score is bounded by 1 / min(q, 1 - q), a predictable quantity: scaling by it keeps
            # E[x] <= 0 under the null and uses the test's full range at every q
            tot += ((Y - qa) * w + (p.qhat_l - p.qhat_b)) * min(p.q, 1.0 - p.q)
        k = 1 if self.mode == "remainder" else self.k_rand
        x = max(-1.0, min(1.0, tot / k))
        self.test.update(x)
        self.history.append({"x": x, "n": float(len(self.points)), "level": self.level()})
        self.points = []
        return x

    def state_dict(self) -> Dict[str, Any]:
        return {"test": self.test.state_dict(), "points": [p.__dict__ for p in self.points],
                "controller": self.controller, "history": self.history[-200:], "rng": list(self.rng.getstate()[1]),
                "rng_v": self.rng.getstate()[0], "mode": self.mode}

    def load_state_dict(self, d: Dict[str, Any]) -> None:
        if d.get("test"):
            self.test.load_state_dict(d["test"])
        self.points = [PolicyPoint(**p) for p in d.get("points") or []]
        self.controller = d.get("controller")
        self.history = list(d.get("history") or [])
        try:
            self.rng.setstate((d["rng_v"], tuple(d["rng"]), None))
        except Exception:  # noqa: BLE001
            pass


@dataclass
class CalibrationLog:
    """Model accuracy, kept apart from policy usefulness: prequential log-loss of the learned and the bootstrap
    one-step forecasts on the same matured labels (gen 1's authority test, now only a diagnostic)."""
    n: int = 0
    ll_net: float = 0.0
    ll_boot: float = 0.0

    def add(self, f_net: float, f_boot: float, y: float, floor: float = 0.02) -> None:
        def ll(p: float) -> float:
            p = min(1 - floor, max(floor, p))
            return -(y * math.log(p) + (1 - y) * math.log(1 - p))
        self.n += 1
        self.ll_net += ll(f_net)
        self.ll_boot += ll(f_boot)

    def summary(self) -> Dict[str, float]:
        return {"n": self.n, "ll_net": self.ll_net / max(1, self.n), "ll_boot": self.ll_boot / max(1, self.n)}


def returns_from(rewards: Sequence[float], gamma: float) -> List[float]:
    """Verified discounted return from each decision to the end."""
    out = [0.0] * (len(rewards) + 1)
    for t in range(len(rewards) - 1, -1, -1):
        out[t] = float(rewards[t]) + gamma * out[t + 1]
    return out
