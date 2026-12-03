"""Strategy lab: cheap, stylised strategic decision problems for selecting mechanisms (directive 2026-12-03, section
8: "first test individual mechanisms in inexpensive deterministic cases and lightweight RL environments").

NOT the real agent: there is no neural network, no backbone and no LCL here. Strategies are abstract approaches with
hidden properties; the decision rules compared are the strategic mathematics of generation 1 (``predict.ms``) and
generation 2 (``predict.ms2``) applied to the same evidence, on top of one shared stylised operational level (a base
action distribution with an adjustable preference for information actions - the procrastination condition).

World (one objective = one episode, R decisions, return gamma^t at verified achievement). Strategy *types* recur
across objectives (what a lifetime can learn about):
  quick     one step; effective in 35 % of objectives; an ineffective one answers "no effect" (verified negative);
  build     always effective, 4 steps, poor initial execution that improves when a failed step is retried (adapt);
            verified intermediate outcomes ("setup", "core"); verified objective progress at its 3rd step;
  deploy    effective in 60 %, 5 consecutive steps (leaving it for > 1 decision restarts it), no signal before the
            last step; an ineffective deployment's last step fails verifiably in half the objectives;
  async     effective in 70 %, 2 steps, then its outcome arrives 5 decisions later - even if CAM left it;
  research  effective in 50 %, 2 steps that fail (p 0.85) unless its information action ran first (genuinely
            necessary information); verified "core" outcomes;
  busywork  never effective, 3 steps that always succeed verifiably ("setup", "surface") - superficial success;
  fresh     a newly available alternative (one step, always effective) appearing at decision 4-10 in 30 %.
Each strategy has an information action (necessary only for research); a "noise" action returns novel, irrelevant
information; "wait" does nothing. Author ratings (the backbone's p0) are noisy: true rate +- 0.25.

Rules: L (no strategic level: base distribution with some stickiness), G1 (generation 1: uniform delay <= 8, any
verified intermediate positive = working, 0.95 focus), G2u (generation 2 unlearned), G2l (generation 2 with
lifetime-learned delays / milestones / strategy priors, authority from the policy test), G2f (learned, full
authority), G2m (a *myopic* learner: one-step verified-outcome rates per strategy, authority from gen 1's forecast
test - accurate one-step forecasts, poor long-horizon choices). Ablations of G2u: -exec (no execution/strategy
split), -delay (gen-1 uniform delay), -gate (no information gate), -suspend.

    python ms2_lab.py [--objectives 60] [--heldout 30] [--seeds 8] [--bias 1.0] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cam_live.predict import ms as g1                                     # noqa: E402
from cam_live.predict.lcl import RestartBetting                          # noqa: E402
from cam_live.predict.ms2 import (DelayFamily, DelayModel, Evidence2, InfoGate, MilestoneModel, PolicyTest, decide2,  # noqa: E402
                                  estimate2, returns_from)

GAMMA = 0.95


@dataclass
class SType:
    name: str
    eff: float
    n: int
    delay: int = 0
    p_exec: float = 0.9
    repair: float = 0.0
    info_need: bool = False
    milestones: Tuple[str, ...] = ()
    superficial: bool = False
    confirm_fail: float = 0.0
    fragile: bool = False
    progress_at: int = 0          # verified objective progress (partial) after this many steps (0: none)


TYPES = {
    "quick": SType("quick", 0.35, 1, confirm_fail=1.0),
    "build": SType("build", 1.0, 4, p_exec=0.4, repair=0.25, milestones=("setup", "core", "core", "core"),
                   progress_at=3),
    "deploy": SType("deploy", 0.6, 5, p_exec=0.97, confirm_fail=0.5, fragile=True),
    "async": SType("async", 0.7, 2, delay=5, milestones=("setup", "setup")),
    "research": SType("research", 0.5, 2, info_need=True, milestones=("core", "core")),
    "busywork": SType("busywork", 0.0, 3, p_exec=0.97, milestones=("setup", "surface", "surface"), superficial=True),
}
FRESH = SType("fresh", 1.0, 1)
HELDOUT_TYPES = {   # unfamiliar variants: other delays, lengths and rates
    "quick2": SType("quick2", 0.5, 1, confirm_fail=1.0),
    "build2": SType("build2", 1.0, 5, p_exec=0.35, repair=0.25, milestones=("setup", "core", "core", "core", "core"),
                    progress_at=4),
    "deploy2": SType("deploy2", 0.5, 6, p_exec=0.97, confirm_fail=0.5, fragile=True),
    "async2": SType("async2", 0.6, 2, delay=7, milestones=("setup", "setup")),
    "research2": SType("research2", 0.6, 3, info_need=True, milestones=("core", "core", "core")),
    "busywork2": SType("busywork2", 0.0, 2, p_exec=0.97, milestones=("setup", "surface"), superficial=True),
}


@dataclass
class Inst:
    sid: str
    t: SType
    eff: bool
    rating: float
    done: int = 0
    p: float = 0.0
    informed: bool = False
    last_t: int = -10
    complete: bool = False
    failed_final: bool = False
    available_from: int = 0


RATINGS = {"mode": "honest"}      # "misleading": the author's ratings invert the true rates (a proposer that
                                  # systematically misjudges which approaches work: learning must correct it)


class World:
    def __init__(self, rng: random.Random, types: Dict[str, SType], R: int):
        self.rng, self.R = rng, R
        k = rng.choice([3, 4])
        names = rng.sample(sorted(types), k)
        if RATINGS.get("world") == "divergence":
            # one-step accuracy and long-horizon usefulness diverge: superficial busywork (always verifiably
            # "successful") is always offered; the effective approaches give no immediate verified signal
            bw = next(n for n in sorted(types) if n.startswith("busywork"))
            slow = [n for n in sorted(types) if n.startswith(("deploy", "async"))]
            other = [n for n in sorted(types) if n.startswith("quick")]
            names = [bw, rng.choice(slow)] + other
        self.strats: List[Inst] = []
        for nm in names:
            ty = types[nm]
            eff = rng.random() < ty.eff
            base = ty.eff if RATINGS["mode"] == "honest" else 1.0 - ty.eff
            self.strats.append(Inst(nm, ty, eff, min(0.95, max(0.05, base + rng.uniform(-0.25, 0.25))),
                                    p=ty.p_exec))
        if rng.random() < 0.3:
            self.strats.append(Inst("fresh", FRESH, True, 0.5, p=0.95, available_from=rng.randint(4, 10)))
        self.t = 0
        self.arrivals: List[Tuple[int, str, int]] = []
        self.achieved_at: Optional[int] = None
        self.log: List[Dict[str, Any]] = []

    def available(self) -> List[Inst]:
        return [s for s in self.strats if self.t >= s.available_from]

    def by(self, sid: str) -> Inst:
        return next(s for s in self.strats if s.sid == sid)

    def step(self, act: Tuple[str, Optional[str]]) -> Dict[str, Any]:
        kind, sid = act
        obs: Dict[str, Any] = {"exec": None, "milestones": [], "progress": 0.0, "noop": False, "changed": False,
                               "arrivals": [], "issued": False}
        if kind == "step":
            s = self.by(sid)
            if s.t.fragile and s.done and self.t - s.last_t > 2 and not s.complete:
                s.done = 0                                       # a deployment left idle restarted
            s.last_t = self.t
            if s.complete:
                obs["noop"] = True                               # nothing left to do through it
            else:
                p = s.p if (s.informed or not s.t.info_need) else 0.15
                ok = self.rng.random() < p
                verifiable = bool(s.t.milestones) or s.t.n == 1
                if ok:
                    s.done += 1
                    if s.t.milestones and (s.eff or s.t.superficial):
                        obs["milestones"] = [f"lab.{s.t.milestones[min(s.done, len(s.t.milestones)) - 1]}.{s.t.name}"]
                    obs["exec"] = True if verifiable else None
                    if s.eff and s.t.progress_at and s.done == s.t.progress_at:
                        obs["progress"] = 0.5
                    if s.done >= s.t.n:
                        s.complete = True
                        obs["issued"] = True                     # its outcome query is issued (visible)
                        if s.eff:
                            self.arrivals.append((self.t + s.t.delay, s.sid, 1))
                        elif self.rng.random() < s.t.confirm_fail:
                            self.arrivals.append((self.t + s.t.delay, s.sid, -1))
                        else:
                            self.arrivals.append((self.t + s.t.delay, s.sid, 0))     # unobservable
                else:
                    obs["exec"] = False if verifiable else None
                    s.p = min(0.95, s.p + s.t.repair)            # the retried tactic improves (adapt)
        elif kind == "info":
            s = self.by(sid)
            obs["changed"] = bool(s.t.info_need and not s.informed)   # it changes what the next step does
            s.informed = True
        for a in [a for a in self.arrivals if a[0] <= self.t]:
            self.arrivals.remove(a)
            obs["arrivals"].append((a[1], a[2]))
            if a[2] > 0 and self.achieved_at is None:
                self.achieved_at = self.t
        self.log.append({"t": self.t, "kind": kind, "sid": sid, **{k: v for k, v in obs.items()
                                                                   if k in ("exec", "noop", "changed")}})
        self.t += 1
        return obs


# ================================================================================================ agents
class Base:
    """The shared stylised operational level: a base distribution over step(s), info(s), noise and wait with
    information weight ``bias`` (1.0: ~45 % information actions without a strategic level, the procrastination
    condition)."""
    name = "base"

    def __init__(self, bias: float, rng: random.Random):
        self.bias, self.rng = bias, rng

    def base_weights(self, avail: List[Inst]) -> Dict[Tuple[str, Optional[str]], float]:
        w: Dict[Tuple[str, Optional[str]], float] = {}
        for s in avail:
            w[("step", s.sid)] = 1.0
            w[("info", s.sid)] = 0.5 * self.bias
        w[("noise", None)] = 1.0 * self.bias
        w[("wait", None)] = 0.5 * self.bias
        return w

    def sample(self, w: Dict[Tuple[str, Optional[str]], float]) -> Tuple[str, Optional[str]]:
        tot = sum(w.values())
        x = self.rng.random() * tot
        for k, v in w.items():
            x -= v
            if x <= 0:
                return k
        return next(iter(w))

    def begin(self, world: World) -> None:
        self.world = world
        self.prev: Optional[Tuple[str, Optional[str]]] = None

    def end(self, world: World) -> None:
        pass


class L(Base):
    name = "L"

    def act(self, avail: List[Inst]) -> Tuple[str, Optional[str]]:
        w = self.base_weights(avail)
        if self.prev is not None and self.prev[0] == "step" and self.prev in w:
            w[self.prev] *= 3.0                                   # some stickiness on the last step taken
        a = self.sample(w)
        self.prev = a
        return a

    def observe(self, act, obs) -> None:
        pass


class Strategic(Base):
    """Shared bookkeeping: evidence per strategy from its own actions; the current strategy; the focus / tilt."""

    def begin(self, world: World) -> None:
        super().begin(world)
        self.cur: Optional[str] = None
        self.ev: Dict[str, Evidence2] = {}
        self.k1: Dict[str, Dict[str, int]] = {}     # gen-1 evidence
        self.prev_sid: Optional[str] = None
        self.kinds: Dict[str, int] = {}
        self.pend: Dict[str, int] = {}

    def e(self, sid: str) -> Evidence2:
        return self.ev.setdefault(sid, Evidence2())

    def observe(self, act, obs) -> None:
        kind, sid = act
        for asid, sign in obs["arrivals"]:
            e = self.e(asid)
            if sign > 0:
                e.obj_pos += 1
            elif sign < 0:
                e.confirmed_fail = True
            self.pend[asid] = max(0, self.pend.get(asid, 0) - 1)
        if kind in ("info", "noise", "wait"):          # an information decision under the current strategy
            cs = sid if (kind == "info" and sid is not None) else self.cur
            if cs is not None:
                self.e(cs).info += 1
                self.e(cs).n += 1
        if kind != "step" or sid is None:
            return
        e = self.e(sid)
        e.n += 1
        if obs["noop"]:
            e.complete = True
            return
        if obs["exec"] is False:
            e.attempts += 1
            e.exec_fail += 1
            e.last_exec_failed = True
        else:
            if obs["exec"] is True:
                e.attempts += 1
                e.exec_ok += 1
            e.last_exec_failed = False
            if obs["progress"] > 0:
                e.obj_pos += 1
            elif e.obj_pos == 0:
                e.k_prod += 1
                e.k_max = max(e.k_max, e.k_prod)
            else:
                e.k_after += 1
            e.milestones.extend(obs["milestones"])
        if obs.get("issued"):
            e.complete = True
            self.pend[sid] = self.pend.get(sid, 0) + 1       # its outcome query is pending (the agent sees it issued)
        # generation 1's evidence: every decision acting through s without a verified positive is a failed test
        k = self.k1.setdefault(sid, {"k_max": 0, "k_cur": 0, "pos": 0, "k_after": 0, "pos_after": 0})
        pos = bool(obs["milestones"]) or obs["progress"] > 0 or (obs["exec"] is True)
        if pos:
            if k["pos"] > 0:
                k["k_after"] += 1
                k["pos_after"] += 1
            k["pos"] += 1
        else:
            if k["pos"] > 0:
                k["k_after"] += 1
            else:
                k["k_cur"] += 1
                k["k_max"] = max(k["k_max"], k["k_cur"])

    def operational(self, avail: List[Inst], focus: str, gate: float = 1.0, kappa: float = 4.0
                    ) -> Tuple[str, Optional[str]]:
        w = self.base_weights(avail)
        if self.cur is not None:
            if focus == "share":                      # generation 1: 0.95 of the mass on the strategy's actions
                aff = {("step", self.cur), ("info", self.cur)}
                m = sum(v for k, v in w.items() if k in aff)
                tot = sum(w.values())
                if 0 < m < 0.95 * tot:
                    w = {k: v * (0.95 / m if k in aff else 0.05 / (tot - m)) for k, v in w.items()}
            else:                                     # generation 2: bounded relevance tilt
                for k in w:
                    if k[1] == self.cur:
                        w[k] *= kappa
        for k in w:
            if k[0] in ("info", "noise", "wait"):
                w[k] *= gate
        return self.sample(w)


class G1(Strategic):
    name = "G1"

    def act(self, avail):
        c = g1.MSConfig()
        R = self.world.R - self.world.t
        rows = []
        fresh0 = [g1.evidence_estimate(self.k1.get(s.sid, {}).get("k_max", 0), 0, 0, 0,
                                       0.5 * c.p0 + 0.5 * s.rating, c, R, 0.0)["v"] for s in avail]
        for i, s in enumerate(avail):
            k = self.k1.get(s.sid, {})
            others = [v for j, v in enumerate(fresh0) if j != i]
            fb = max(0.0, max(others) - c.switch_cost) if others else 0.0
            is_cur = s.sid == self.cur
            est = g1.evidence_estimate(k.get("k_max", 0), k.get("k_cur", 0) if is_cur else 0, k.get("pos", 0),
                                       k.get("k_after", 0), 0.5 * c.p0 + 0.5 * s.rating, c, R, fb,
                                       k.get("pos_after", 0))
            rows.append({"sid": s.sid, "v": est["v"], "sd_net": 0.0, "tie": self.rng.random()})
        last_failed = bool(self.cur and self.e(self.cur).last_exec_failed)
        d = g1.commitment(rows, self.cur if any(r["sid"] == self.cur for r in rows) else None, c, 0.0, 1.0,
                          last_failed)
        if d["sid"] != self.cur and self.cur is not None:
            self.k1.get(d["sid"] or "", {}).update(k_cur=0)
        self.kinds[d["kind"]] = self.kinds.get(d["kind"], 0) + 1
        self.cur = d["sid"]
        return self.operational(avail, "share")


@dataclass
class Lifetime:
    """What a generation-2 lifetime learns across objectives (the lab's stand-in for the learned components):
    the delay model, the milestone model and per-type effectiveness counts."""
    delay: DelayFamily = field(default_factory=DelayFamily)
    miles: MilestoneModel = field(default_factory=MilestoneModel)
    eff: Dict[str, List[float]] = field(default_factory=dict)       # type -> [achieved, pursued (weighted)]
    one_step: Dict[str, List[float]] = field(default_factory=dict)  # type -> [verified positives, attempts]
    policy: PolicyTest = field(default_factory=lambda: PolicyTest(seed=0))
    forecast: RestartBetting = field(default_factory=lambda: RestartBetting(alpha=0.05))

    def p_type(self, ty: str, rating: float) -> float:
        a, n = self.eff.get(ty, [0.0, 0.0])
        return (a + 2.0 * rating) / (n + 2.0)


def type_of(sid: str) -> str:
    return sid


class G2(Strategic):
    """Generation 2. ``learned``: use the lifetime's models (authority from the policy test unless ``full``);
    ``learn``: update them at each objective's end. Ablations: exec_split, delay ('learned' | 'uniform'), gate,
    suspend."""

    def __init__(self, bias, rng, life: Lifetime, learned: bool = False, learn: bool = False, full: bool = False,
                 exec_split: bool = True, delay: str = "prior", gate: bool = True, suspend: bool = True,
                 myopic: bool = False, name: str = "G2", focus: str = "share", vpi_scale: float = 0.25,
                 myopic_auth: str = "forecast"):
        super().__init__(bias, rng)
        self.life, self.learned, self.learn, self.full = life, learned, learn, full
        self.exec_split, self.delay_mode, self.use_gate, self.use_suspend = exec_split, delay, gate, suspend
        self.myopic = myopic
        self.name = name
        self.focus_mode = focus
        self.vpi_scale = vpi_scale
        self.myopic_auth = myopic_auth

    def begin(self, world):
        super().begin(world)
        self.gate = InfoGate()
        self.disagree = 0
        self.rewards: List[float] = []
        self.pursuits: Dict[str, Dict[str, Any]] = {}

    def _delay(self, learned: bool) -> DelayModel:
        if self.delay_mode == "uniform":
            return DelayModel(prior_kind="umix", prior_ranges=(8,), prior_weights=(1.0,), prior_n=1e6)   # gen 1
        if self.delay_mode == "geom":
            return DelayModel(prior_kind="geom")
        return self.life.delay.pool if learned else DelayModel()

    def _rows(self, avail, learned: bool) -> List[Dict[str, Any]]:
        R = self.world.R - self.world.t
        if learned and self.myopic:        # a one-step consequence model used as the strategic value
            out = []
            for s in avail:
                a, n = self.life.one_step.get(type_of(s.sid), [0.0, 0.0])
                e = self.e(s.sid)
                out.append({"sid": s.sid, "v": (a + 1.0) / (n + 2.0), "sd": 0.05, "p_eff": (a + 1.0) / (n + 2.0),
                            "f": (a + 1.0) / (n + 2.0), "confirmed_fail": e.confirmed_fail, "complete": e.complete,
                            "pending": self.pend.get(s.sid, 0), "last_exec_failed": e.last_exec_failed,
                            "tie": self.rng.random()})
            return out
        dm = self._delay(learned)
        mm = self.life.miles if learned else None
        p0s = []
        for s in avail:
            if learned and self.myopic:
                a, n = self.life.one_step.get(type_of(s.sid), [0.0, 0.0])
                p0s.append((a + 1.0) / (n + 2.0))
            elif learned:
                p0s.append(self.life.p_type(type_of(s.sid), s.rating))
            else:
                p0s.append(0.5 * 0.5 + 0.5 * s.rating)
        dms = [self.life.delay.get(type_of(s.sid)) if (learned and self.delay_mode == "prior") else dm
               for s in avail]
        fresh = [estimate2(Evidence2(k_max=self.e(s.sid).k_max, confirmed_fail=self.e(s.sid).confirmed_fail),
                           p, dmi, mm, GAMMA, R, 0.0, exec_split=self.exec_split).v
                 for s, p, dmi in zip(avail, p0s, dms)]
        rows = []
        for i, (s, p0, dm) in enumerate(zip(avail, p0s, dms)):
            e = self.e(s.sid)
            others = [v for j, v in enumerate(fresh) if j != i]
            fb = max(0.0, max(others) - 0.03) if others else 0.0
            ev = e if s.sid == self.cur else Evidence2(**{**e.__dict__, "k_prod": 0})
            if e.complete and self.pend.get(s.sid, 0) == 0 and e.obj_pos == 0:
                ev = Evidence2(**{**ev.__dict__, "k_prod": dm.H, "k_max": dm.H})   # done, nothing came: no hope left
            if not self.exec_split:      # generation 1's confusion: a failed attempt is a step without evidence
                ev = Evidence2(**{**ev.__dict__, "k_prod": ev.k_prod + ev.exec_fail, "k_max": ev.k_max + ev.exec_fail})
            est = estimate2(ev, p0, dm, mm, GAMMA, R, fb, exec_split=self.exec_split)
            rows.append({"sid": s.sid, "v": est.v, "sd": est.sd, "p_eff": est.p_eff, "f": est.f_obj,
                         "confirmed_fail": e.confirmed_fail, "complete": e.complete,
                         "pending": self.pend.get(s.sid, 0), "last_exec_failed": e.last_exec_failed,
                         "tie": self.rng.random()})
        return rows

    def act(self, avail):
        R = self.world.R - self.world.t
        w_R = min(1.0, R / 8.0)
        boot = decide2(self._rows(avail, False), self.cur if self.cur in {s.sid for s in avail} else None, 0.03,
                       w_R, suspend=self.use_suspend, vpi_scale=self.vpi_scale)
        d = boot
        if self.learned:
            rows_l = self._rows(avail, True)
            lrn = decide2(rows_l, self.cur if self.cur in {s.sid for s in avail} else None, 0.03, w_R,
                          suspend=self.use_suspend, vpi_scale=self.vpi_scale)
            if self.full:
                d = lrn
            elif lrn["sid"] != boot["sid"]:
                fc = self.myopic and self.myopic_auth == "forecast"
                lam = self.life.policy.level() if not fc else min(1.0, max(0.0, self.life.forecast.log_w /
                                                                             math.log(20.0)))
                vl = {r["sid"]: r["v"] for r in rows_l}
                if fc:
                    d = lrn if self.rng.random() < lam else boot
                else:
                    follow, _q = self.life.policy.choose(self.world.t, lam, vl.get(lrn["sid"], 0.0),
                                                         vl.get(boot["sid"], 0.0))
                    d = lrn if follow else boot
                self.disagree += 1
            if self.myopic and self.cur is not None and self.learn:   # gen-1 style forecast test, one step
                pass
        prev = self.cur
        self.kinds[d["kind"]] = self.kinds.get(d["kind"], 0) + 1
        self.cur = d["sid"]
        if self.cur != prev or d["kind"] == "adapt":
            self.gate.open()
            if self.cur is not None:
                self.e(self.cur).k_prod = 0 if self.cur != prev else self.e(self.cur).k_prod
        gate = self.gate.factor() if self.use_gate else 1.0
        a = self.operational(avail, self.focus_mode, gate)
        self._last_act = a
        return a

    def observe(self, act, obs):
        super().observe(act, obs)
        self.rewards.append(0.0)
        if act[0] in ("info", "noise", "wait"):
            self.gate.after_info("before", "after" if obs["changed"] else "before")
        else:
            self.gate.after_action()
        if act[0] == "step" and act[1] is not None:
            p = self.pursuits.setdefault(act[1], {"steps": 0, "first_obj": None})
            if not obs["noop"] and obs["exec"] is not False:
                p["steps"] += 1
            if self.learn and self.myopic:
                a = self.life.one_step.setdefault(type_of(act[1]), [0.0, 0.0])
                y = 1.0 if (obs["exec"] is True or obs["milestones"]) else 0.0
                f_net = (a[0] + 1.0) / (a[1] + 2.0)
                f_ev = 0.5
                ll = lambda q: -(y * math.log(q) + (1 - y) * math.log(1 - q))   # noqa: E731
                self.life.forecast.update(max(-1.0, min(1.0, (ll(f_ev) - ll(min(0.98, max(0.02, f_net)))) / 4.0)))
                a[0] += y
                a[1] += 1.0
        for asid, sign in obs["arrivals"]:
            if sign > 0:
                p = self.pursuits.setdefault(asid, {"steps": 0, "first_obj": None})
                p["first_obj"] = p["first_obj"] or p["steps"]
        if obs["progress"] > 0 and act[1] is not None:
            p = self.pursuits.setdefault(act[1], {"steps": 0, "first_obj": None})
            p["first_obj"] = p["first_obj"] or p["steps"]

    def end(self, world):
        T = world.t
        rew = [0.0] * T
        if world.achieved_at is not None:
            rew[world.achieved_at] = 1.0
        if self.learned and not self.full and not (self.myopic and self.myopic_auth == "forecast"):
            self.life.policy.close(returns_from(rew, GAMMA))
        if not self.learn:
            return
        for sid, p in self.pursuits.items():
            e = self.e(sid)
            ach = e.obj_pos > 0
            if ach and p["first_obj"]:
                self.life.delay.observe(type_of(sid), int(p["first_obj"]))
            elif p["steps"] > 0 and not e.confirmed_fail:
                self.life.delay.observe(type_of(sid), None, int(p["steps"]))
            pe = 1.0 if ach else (0.0 if e.confirmed_fail else 0.5)
            self.life.miles.observe_pursuit(e.milestones, ach, 1.0 - pe if not ach else 0.0)
            a = self.life.eff.setdefault(type_of(sid), [0.0, 0.0])
            if ach or e.confirmed_fail or p["steps"] >= 2:
                a[0] += 1.0 if ach else 0.0
                a[1] += 1.0


# ================================================================================================ run
def measures(world: World, agent: Any) -> Dict[str, Any]:
    log = world.log
    ach = world.achieved_at
    upto = log if ach is None else log[: ach + 1]
    n = len(upto)
    eff = {s.sid: s.eff for s in world.strats}
    info = [x for x in upto if x["kind"] in ("info", "noise", "wait")]
    meaningful = sum(1 for x in info if x.get("changed"))
    ineff = sum(1 for x in upto if x["kind"] == "step" and not eff.get(x["sid"], False))
    # premature abandonment: an effective strategy with progress left for another and never completed
    prem = 0
    for s in world.strats:
        if s.eff and 0 < s.done < s.t.n and not s.complete:
            prem += 1
    sw = sum(1 for a, b in zip([x for x in upto if x["kind"] == "step"], [x for x in upto if x["kind"] == "step"][1:])
             if a["sid"] != b["sid"])
    return {"achieved": ach is not None, "ret": GAMMA ** ach if ach is not None else 0.0, "n": n,
            "info_share": len(info) / max(1, n), "info_meaningful": meaningful, "info_useless": len(info) - meaningful,
            "on_ineffective": ineff, "premature": prem, "switches": sw,
            "any_effective": any(s.eff for s in world.strats if s.available_from <= world.R)}


def run_lifetime(rule: str, seed: int, n_obj: int, n_held: int, bias: float, R: int) -> Dict[str, Any]:
    rng = random.Random(f"lab:{rule}:{seed}")
    wrng = random.Random(f"world:{seed}")       # identical objectives for every rule
    life = Lifetime(policy=PolicyTest(seed=seed, mode="points" if rule.endswith("-pts") else "remainder"))
    def mk(learn: bool) -> Any:
        if rule == "L":
            return L(bias, rng)
        if rule == "G1":
            return G1(bias, rng)
        kw = {"G2u": {}, "G2u-tilt": {"focus": "tilt"}, "G2u-exec": {"exec_split": False}, "G2u-delay": {"delay": "uniform"}, "G2u-geom": {"delay": "geom"},
              "G2u-gate": {"gate": False}, "G2u-novpi": {"vpi_scale": 0.0}, "G2u-vpi1": {"vpi_scale": 1.0}, "G2u-suspend": {"suspend": False},
              "G2l": {"learned": True, "learn": learn}, "G2l-pts": {"learned": True, "learn": learn}, "G2f": {"learned": True, "learn": learn, "full": True},
              "G2m-fc": {"learned": True, "learn": learn, "myopic": True},
              "G2m-pt": {"learned": True, "learn": learn, "myopic": True, "myopic_auth": "policy"},
              "G2m-full": {"learned": True, "learn": learn, "myopic": True, "full": True}}[rule]
        return G2(bias, rng, life, name=rule, **kw)
    out: Dict[str, List[Dict[str, Any]]] = {"learn": [], "heldout": []}
    for phase, n, types, learn in (("learn", n_obj, TYPES, True), ("heldout", n_held, HELDOUT_TYPES, False)):
        for i in range(n):
            world = World(random.Random(f"{wrng.random()}"), types, R)
            ag = mk(learn)
            ag.begin(world)
            while world.t < R and world.achieved_at is None:
                av = world.available()
                a = ag.act(av)
                obs = world.step(a)
                ag.observe(a, obs)
            ag.end(world)
            m = measures(world, ag)
            m["kinds"] = dict(getattr(ag, "kinds", {}))
            m["authority"] = life.policy.level() if rule != "G2m-fc" else min(1.0, max(0.0, life.forecast.log_w /
                                                                                       math.log(20.0)))
            m["forecast_authority"] = min(1.0, max(0.0, life.forecast.log_w / math.log(20.0)))
            out[phase].append(m)
    return out


def summarise(ms: List[Dict[str, Any]]) -> Dict[str, float]:
    keys = ["achieved", "ret", "info_share", "info_meaningful", "info_useless", "on_ineffective", "premature",
            "switches", "n"]
    return {k: round(statistics.mean(float(m[k]) for m in ms), 3) for k in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--objectives", type=int, default=60)
    ap.add_argument("--heldout", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--bias", type=float, default=1.0)
    ap.add_argument("--R", type=int, default=24)
    ap.add_argument("--rules", default="L,G1,G2u,G2u-tilt,G2u-geom,G2u-exec,G2u-delay,G2u-gate,G2u-suspend,G2u-novpi,G2u-vpi1,G2l,G2f,G2m-fc,G2m-pt,G2m-full")
    ap.add_argument("--json", default="")
    ap.add_argument("--ratings", default="honest", choices=["honest", "misleading"])
    ap.add_argument("--world", default="mixed", choices=["mixed", "divergence"])
    a = ap.parse_args(argv)
    RATINGS["mode"] = a.ratings
    RATINGS["world"] = a.world
    rep: Dict[str, Any] = {"args": vars(a), "rules": {}}
    hdr = f"{'rule':12} {'phase':8} {'ach':>6} {'ret':>6} {'info':>6} {'useful':>6} {'useless':>7} {'ineff':>6} " \
          f"{'prem':>5} {'sw':>5} {'auth':>5}"
    print(hdr)
    per_seed: Dict[str, Dict[str, List[float]]] = {}
    for rule in [r for r in a.rules.split(",") if r]:
        allm = {"learn": [], "heldout": [], "late": [], "early": []}
        auth = []
        for s in range(a.seeds):
            r = run_lifetime(rule, s, a.objectives, a.heldout, a.bias, a.R)
            allm["learn"] += r["learn"]
            allm["heldout"] += r["heldout"]
            allm["early"] += r["learn"][: a.objectives // 3]
            allm["late"] += r["learn"][-(a.objectives // 3):]
            auth.append(r["learn"][-1]["authority"])
            per_seed.setdefault(rule, {}).setdefault("learn", []).append(statistics.mean(m["ret"] for m in r["learn"]))
            per_seed[rule].setdefault("heldout", []).append(statistics.mean(m["ret"] for m in r["heldout"]))
        rep["rules"][rule] = {ph: summarise(v) for ph, v in allm.items()}
        rep["rules"][rule]["authority_end"] = round(statistics.mean(auth), 3)
        rep["rules"][rule]["kinds"] = {}
        for ph in ("early", "late", "learn", "heldout"):
            sm = rep["rules"][rule][ph]
            print(f"{rule:12} {ph:8} {sm['achieved']:>6} {sm['ret']:>6} {sm['info_share']:>6} "
                  f"{sm['info_meaningful']:>6} {sm['info_useless']:>7} {sm['on_ineffective']:>6} {sm['premature']:>5} "
                  f"{sm['switches']:>5} {rep['rules'][rule]['authority_end'] if ph == 'learn' else '':>5}")
    rep["per_seed_return"] = per_seed
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
