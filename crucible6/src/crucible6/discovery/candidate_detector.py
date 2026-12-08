"""Untargeted, EVALUATOR-SIDE candidate detector (directive Part III section 8; protocol section 6).

    det = CandidateDetector(cfg)
    cands = det.observe(trajectory_record)          # -> list[Candidate]; det keeps the learner's history
    rows = det.observe_stream(records)              # several records in training order + change points

It reads only trajectory.TrajectoryRecord (event provenance of the world: actions taken, success flags, credited
chemistry and its attributed reaction, energy, positions, carried units, per-reaction cell / agent counts) and the
evaluator-side world params needed for fingerprints. It never reads learner internals and never writes anything a
learner reads. Its output is a CANDIDATE: a hypothesis for the verifier, never a discovery (protocol section 2).

Analyses (all thresholds in DetectorConfig, declared before use):
* transformations: every reaction instance that fires (agent REACT or spontaneous cell reaction), fingerprinted
  canonically; one candidate per instance key not seen before in this learner's history (proposed level D0: a
  novel observation);
* resource acquisition: positive credited chemistry from the agent's own REACT, grouped by law; proposed D3 when it
  repeats (>= n_min_events events in >= n_min_worlds worlds and >= n_min_agents agent-episodes), else D0;
* repeatable action-effect relationships: for every (action class, effect) pair, the conditional effect rate given
  the action against the rate given any other action (lift, one-sided binomial tail p, Bonferroni over the tested
  pairs); proposed D0 (elementary mechanics) unless the effect is an energy acquisition (then it is the resource
  candidate above);
* persistent functional structures: matter an agent RELEASEs into a cell that is GRASPed back from the same cell
  after >= persist_min ticks (a cache), by any agent; proposed D5 (a functional artifact) when it repeats;
* unusual combinations: ordered pairs of event types within `window` ticks of the same agent whose co-occurrence
  exceeds a circular-shift (time-shuffled) baseline by `lift_min`; proposed D4, with the parts' fingerprints as
  hypothesised parents (a combination is only ever a hypothesis: dependency edges need ablation evidence);
* change points (observe_stream): Poisson binary segmentation of each candidate law's event rate over the stream's
  records (statistical_analysis.poisson_change_points); a rate increase marks the checkpoint interval where the
  phenomenon became frequent.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from .. import schema
from ..benchmarks.statistical_analysis import binom_sf, poisson_change_points
from . import mechanism_fingerprint as MF


@dataclasses.dataclass(frozen=True)
class DetectorConfig:
    n_min_events: int = 5          # repeated: at least this many events ...
    n_min_worlds: int = 2          # ... in at least this many worlds ...
    n_min_agents: int = 2          # ... by at least this many agent-episodes
    lift_min: float = 2.0
    alpha: float = 1e-3            # family-wise, Bonferroni over the tested pairs
    window: int = 8                # combination window (ticks)
    persist_min: int = 16          # a cache persists at least this many ticks before reuse
    shuffle_reps: int = 8          # circular-shift baselines per combination


@dataclasses.dataclass
class Candidate:
    kind: str
    fingerprint: dict
    proposed_level: str
    evidence: dict
    first_occurrence: dict
    parents: list = dataclasses.field(default_factory=list)       # hypothesised parent fingerprints (combinations)
    new_in_history: bool = True

    @property
    def law_key(self) -> str:
        return self.fingerprint["law_key"]

    def label(self) -> str:
        return MF.short(self.fingerprint)


EFFECTS = ("credit+", "carry+", "carry-", "moved", "ok")


def _effects(tr) -> dict:
    """Per tick and agent booleans [T, B, A] of the observable world effects of the agent's own action."""
    r = tr.rec
    v = r["valid"].astype(bool)
    T = r["actions"].shape[0]
    carry = r["carry_units"].astype(np.int64)
    pos = r["pos"].astype(np.int64)
    nxt_carry = np.concatenate([carry[1:], carry[-1:]], 0)
    nxt_pos = np.concatenate([pos[1:], pos[-1:]], 0)
    last = np.zeros(v.shape, bool)
    last[T - 1] = True
    alive_next = np.concatenate([v[1:], np.zeros_like(v[:1])], 0)
    known = v & ~last & alive_next                       # the next tick's state is observed
    return {"credit+": v & (r["credited"] > 0),
            "carry+": known & (nxt_carry > carry), "carry-": known & (nxt_carry < carry),
            "moved": known & np.any(nxt_pos != pos, axis=-1), "ok": v & (r["ok"] > 0)}


def _classes(cfg, actions: np.ndarray) -> np.ndarray:
    n = schema.n_actions(cfg)
    table = np.array([MF.action_class(cfg, a) for a in range(n)], dtype=object)
    return table[np.clip(actions, 0, n - 1)]


def _first(mask: np.ndarray):
    """(t, b, a) of the earliest True in [T, B, A(, ...)] (by t), or None."""
    idx = np.argwhere(mask)
    if idx.size == 0:
        return None
    i = int(np.argmin(idx[:, 0]))
    return tuple(int(x) for x in idx[i])


class CandidateDetector:
    def __init__(self, cfg, config: DetectorConfig = DetectorConfig()):
        self.cfg, self.c = cfg, config
        self.seen_instances: dict = {}       # instance_key -> first occurrence
        self.seen_laws: dict = {}
        self.history: list = []              # per observed record: {law_key: (events, exposure)}

    # ---------------------------------------------------------------------------------------------- helpers
    def _occ(self, tr, t, b, a=None) -> dict:
        h = tr.header
        return {"run_id": h.get("run_id"), "record_source": h.get("source"), "checkpoint": h.get("checkpoint"),
                "world": h["aliases"][b] if h.get("aliases") else b, "tick": int(t), "agent_slot": a,
                "exact_transition": tr.exact_transition(t, b)}

    def _repeated(self, n_events, n_worlds, n_agents) -> bool:
        return (n_events >= self.c.n_min_events and n_worlds >= self.c.n_min_worlds
                and n_agents >= self.c.n_min_agents)

    # ---------------------------------------------------------------------------------------------- analyses
    @staticmethod
    def _missing(tr) -> set:
        return set(tr.header.get("missing_fields", ()))

    def transformations(self, tr) -> list:
        if {"rx_cell", "rx_agent", "params"} & self._missing(tr):
            return []
        out = {}
        for b in range(tr.B):
            R = tr.n_reactions(b)
            p = tr.params[b]
            for src, key in (("agent", "rx_agent"), ("cell", "rx_cell")):
                cnt = np.asarray(tr.world[key])[:, b, :R]
                for r in np.flatnonzero(cnt.sum(0) > 0):
                    fp = (MF.agent_transformation(p, int(r)) if src == "agent"
                          else MF.cell_transformation(self.cfg, p, int(r)))
                    t0 = int(np.flatnonzero(cnt[:, r] > 0)[0])
                    e = out.setdefault(fp["instance_key"], {"fp": fp, "events": 0, "worlds": set(), "first": None})
                    e["events"] += int(cnt[:, r].sum())
                    e["worlds"].add(b)
                    if e["first"] is None or t0 < e["first"][0]:
                        e["first"] = (t0, b)
        cands = []
        for k, e in out.items():
            new = k not in self.seen_instances
            occ = self._occ(tr, e["first"][0], e["first"][1])
            if new:
                self.seen_instances[k] = occ
            cands.append(Candidate("transformation", e["fp"], "D0",
                                   {"events": e["events"], "worlds": len(e["worlds"])}, occ, new_in_history=new))
        return cands

    def resource_acquisition(self, tr) -> list:
        r = tr.rec
        pos = (r["credited"] > 0) & r["valid"].astype(bool)
        groups = {}
        partial = bool({"r_star", "params"} & self._missing(tr))
        for t, b, a in np.argwhere(pos):
            rs = int(r["r_star"][t, b, a])
            if partial:                       # no attribution in the record: the law only, no instance structure
                fp = MF.make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"])
            elif rs < 0:
                continue
            else:
                fp = MF.agent_reaction_intake(tr.params[b], rs)
            g = groups.setdefault(fp["law_key"], {"fp": fp, "events": 0, "worlds": set(), "agents": set(),
                                                  "credit": 0, "instances": {}, "first": None})
            g["events"] += 1
            g["worlds"].add(int(b))
            g["agents"].add((int(b), int(a)))
            g["credit"] += int(r["credited"][t, b, a])
            g["instances"][fp["instance_key"]] = fp["instance"]["structure"]
            if g["first"] is None or t < g["first"][0]:
                g["first"] = (int(t), int(b), int(a))
        v = r["valid"].astype(bool)
        net = np.where(v, r["credited"], 0).sum()
        cands = []
        for k, g in groups.items():
            rep = self._repeated(g["events"], len(g["worlds"]), len(g["agents"]))
            new = k not in self.seen_laws
            occ = self._occ(tr, *g["first"])
            if new:
                self.seen_laws[k] = occ
            cands.append(Candidate("resource_acquisition", g["fp"], "D3" if rep else "D0",
                                   {"positive_events": g["events"], "worlds": len(g["worlds"]),
                                    "agent_episodes": len(g["agents"]), "positive_credit": g["credit"],
                                    "net_credit_all_reacts": int(net), "repeated": rep,
                                    "instances": list(g["instances"].values())}, occ, new_in_history=new))
        return cands

    def action_effects(self, tr) -> list:
        if {"carry_units", "pos", "ok"} & self._missing(tr):
            return []
        eff = _effects(tr)
        v = tr.rec["valid"].astype(bool)
        cls = _classes(self.cfg, tr.rec["actions"])
        tests = []
        for ac in MF.ACTION_CLASSES:
            m = v & (cls == ac)
            if not m.any():
                continue
            for en in EFFECTS:
                e = eff[en]
                tests.append((ac, en, m, e))
        m_tests = max(len(tests), 1)
        cands = []
        for ac, en, m, e in tests:
            n_a, k_a = int(m.sum()), int((m & e).sum())
            other = v & ~m
            n_o, k_o = int(other.sum()), int((other & e).sum())
            p0 = (k_o + 0.5) / (n_o + 1.0)
            pa = k_a / max(n_a, 1)
            lift = pa / p0
            pval = binom_sf(k_a, n_a, p0) if n_a else 1.0
            hits = np.argwhere(m & e)
            worlds = len({int(x[1]) for x in hits})
            agents = len({(int(x[1]), int(x[2])) for x in hits})
            if not (pval * m_tests < self.c.alpha and lift >= self.c.lift_min
                    and self._repeated(k_a, worlds, agents)):
                continue
            if en == "credit+":
                continue                      # energy acquisition is the resource candidate (by law), not here
            fp = MF.action_effect(ac, {"carry+": "agent_carry:+", "carry-": "agent_carry:-", "moved": "position",
                                       "ok": "success"}[en])
            # C6-SCI-3: the pooled binomial above treats actor-ticks as independent; ticks cluster by world, so it
            # is a SCREENING statistic only. The world-level sign test (worlds where the effect rate given the
            # action exceeds the rate otherwise, one-sided against 1/2) is reported beside it.
            wpos = wn = 0
            for bb in range(m.shape[1]):
                ma, mo = m[:, bb], other[:, bb]
                if ma.any() and mo.any():
                    wn += 1
                    wpos += int((ma & e[:, bb]).sum() / ma.sum() > (mo & e[:, bb]).sum() / mo.sum())
            p_world = float(binom_sf(wpos, wn, 0.5)) if wn else 1.0
            t, b, a = _first(m & e)
            new = fp["law_key"] not in self.seen_laws
            if new:
                self.seen_laws[fp["law_key"]] = self._occ(tr, t, b, a)
            cands.append(Candidate("action_effect", fp, "D0",
                                   {"n_action": n_a, "k_effect": k_a, "rate_given_action": pa,
                                    "rate_otherwise": k_o / max(n_o, 1), "lift": lift, "p_bonferroni":
                                    min(1.0, pval * m_tests), "p_pooled_is": "screening only (C6-SCI-3)",
                                    "worlds_tested": wn, "worlds_positive": wpos,
                                    "p_world_sign": p_world, "worlds": worlds, "agent_episodes": agents},
                                   self._occ(tr, t, b, a), new_in_history=new))
        return cands

    def structures(self, tr) -> list:
        """RELEASE into cell c, later GRASP from c (>= persist_min ticks later, any agent) = a reused matter cache."""
        if {"pos", "dir", "ok"} & self._missing(tr):
            return []
        r = tr.rec
        cls = _classes(self.cfg, r["actions"])
        ok = (r["ok"] > 0) & r["valid"].astype(bool)
        dirs = np.asarray(schema.DIRS)
        H, W = self.cfg.height, self.cfg.width
        events, first, worlds, agents = 0, None, set(), set()
        for b in range(tr.B):
            drops = {}
            T = r["actions"].shape[0]
            for t in range(T):
                for a in range(tr.A):
                    if not ok[t, b, a]:
                        continue
                    c = cls[t, b, a]
                    if c not in ("RELEASE", "GRASP"):
                        continue
                    y, x = (int(v) for v in r["pos"][t, b, a])
                    dy, dx = (int(v) for v in dirs[int(r["dir"][t, b, a])])
                    cell = (y + dy, x + dx)
                    if not (0 <= cell[0] < H and 0 <= cell[1] < W):
                        continue
                    if c == "RELEASE":
                        drops.setdefault(cell, t)
                    elif cell in drops and t - drops[cell] >= self.c.persist_min:
                        events += 1
                        worlds.add(b)
                        agents.add((b, a))
                        if first is None or t < first[0]:
                            first = (t, b, a)
                        drops.pop(cell)
        if not events:
            return []
        fp = MF.functional_structure("matter_cache", "release_then_grasp")
        rep = self._repeated(events, len(worlds), len(agents))
        new = fp["law_key"] not in self.seen_laws
        if new:
            self.seen_laws[fp["law_key"]] = self._occ(tr, *first)
        return [Candidate("structure", fp, "D5" if rep else "D0",
                          {"reuse_events": events, "worlds": len(worlds), "agent_episodes": len(agents),
                           "persist_min": self.c.persist_min, "repeated": rep}, self._occ(tr, *first),
                          new_in_history=new)]

    def combinations(self, tr) -> list:
        """Ordered pairs (e1 then e2 within `window` ticks, same agent) above a circular-shift baseline."""
        if "ok" in self._missing(tr):
            return []
        r = tr.rec
        v = r["valid"].astype(bool)
        cls = _classes(self.cfg, r["actions"])
        ok = (r["ok"] > 0) & v
        types = {f"{c}:ok": ok & (cls == c) for c in ("GRASP", "RELEASE", "APPLY_HEAT", "MOVE", "REACT")}
        types["credit+"] = v & (r["credited"] > 0)
        rng = np.random.default_rng(0xC0B1)
        W = self.c.window
        out = []
        names = list(types)
        for n1 in names:
            for n2 in names:
                if n1 == n2 or n2 != "credit+":
                    continue                  # combinations are scored against an energy outcome (utility)
                e1, e2 = types[n1], types[n2]
                obs = _pair_count(e1, e2, W)
                if obs < self.c.n_min_events:
                    continue
                base = np.mean([_pair_count(_circ_shift(e1, rng), e2, W) for _ in range(self.c.shuffle_reps)])
                lift = (obs + 0.5) / (base + 0.5)
                if lift < self.c.lift_min:
                    continue
                hits = np.argwhere(e2 & _preceded(e1, W))
                worlds = len({int(x[1]) for x in hits})
                agents = len({(int(x[1]), int(x[2])) for x in hits})
                if not self._repeated(obs, worlds, agents):
                    continue
                p1 = MF.action_effect(n1.split(":")[0], "success")
                p2 = MF.make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"])
                fp = MF.combination([p1, p2], "agent_energy:+")
                t, b, a = _first(e2 & _preceded(e1, W))
                new = fp["law_key"] not in self.seen_laws
                if new:
                    self.seen_laws[fp["law_key"]] = self._occ(tr, t, b, a)
                out.append(Candidate("combination", fp, "D4",
                                     {"pairs": int(obs), "shuffled_baseline": float(base), "lift": float(lift),
                                      "window": W, "worlds": worlds, "agent_episodes": agents},
                                     self._occ(tr, t, b, a), parents=[p1, p2], new_in_history=new))
        return out

    # ---------------------------------------------------------------------------------------------- entry points
    def observe(self, tr) -> list:
        cands = (self.transformations(tr) + self.resource_acquisition(tr) + self.action_effects(tr)
                 + self.structures(tr) + self.combinations(tr))
        v = tr.rec["valid"].astype(bool)
        self.history.append({"checkpoint": tr.header.get("checkpoint"), "exposure": int(v.sum()),
                             "events": {c.law_key: _event_count(c) for c in cands}})
        return cands

    def observe_stream(self, records: list) -> dict:
        """Observe records in training order; returns {"candidates": [...], "change_points": {law_key: {...}}}."""
        allc = []
        for tr in records:
            allc.extend(self.observe(tr))
        laws = {c.law_key: c for c in allc}
        cps = {}
        for k, c in laws.items():
            counts = [h["events"].get(k, 0) for h in self.history]
            expo = [max(h["exposure"], 1) for h in self.history]
            idx = poisson_change_points(counts, expo, min_seg=1)
            if idx:
                i = idx[0]
                cps[k] = {"label": c.label(), "first_increase_record": i,
                          "interval": {"after": self.history[i - 1]["checkpoint"], "by": self.history[i]["checkpoint"]},
                          "rates": [ci / ei for ci, ei in zip(counts, expo)]}
        return {"candidates": allc, "change_points": cps}


def _event_count(c: Candidate) -> int:
    ev = c.evidence
    for k in ("positive_events", "events", "k_effect", "reuse_events", "pairs"):
        if k in ev:
            return int(ev[k])
    return 0


def _preceded(e1: np.ndarray, W: int) -> np.ndarray:
    """[T, B, A]: True at t when e1 occurred at some t' in [t - W, t - 1]."""
    T = e1.shape[0]
    c = np.concatenate([np.zeros_like(e1[:1], dtype=np.int64), np.cumsum(e1.astype(np.int64), 0)], 0)
    t = np.arange(T)
    lo = np.clip(t - W, 0, T)
    return (c[t] - c[lo]) > 0


def _pair_count(e1, e2, W) -> int:
    return int((e2 & _preceded(e1, W)).sum())


def _circ_shift(e: np.ndarray, rng) -> np.ndarray:
    T = e.shape[0]
    s = int(rng.integers(T // 4, max(T // 4 + 1, 3 * T // 4)))
    return np.roll(e, s, axis=0)
