"""EVALUATOR-SIDE query generation (contract v4 7.2; D6-72): forks near the gate, the plan library, the registered
cells and channels, the ground truth and the discriminating filter.

Procedure for one world (params, initial state) and its target reaction r (gen.identify.targets, the reaction whose
condition the world was admitted on):
1. Roll forward under the declared evaluator policies (rollout: ``random`` from the initial state, ``lab`` from the
   identifiability lab; or any supplied actor).
2. Fork candidates: every (trajectory, tick t, queryable slot alive at t). A candidate is NEAR THE GATE when the
   slot's front cell holds the target's reactants (and catalyst), so that the condition decides whether the target
   can fire there (gate.primed), and the target's condition at that cell is within +-near_gate_rel of a critical value
   (gate.gate_info). Forks are drawn without replacement, per (source, kind), from the near-gate candidates (kind
   ``near_gate``) and from all candidates (kind ``random``: the unfiltered control), with an evaluator-side selection
   seed. Every fork keeps its gate record (near, primed, rel, critical value), so a report can split any kind.
3. Queries: every registered plan at every fork. The learner-visible input of a query is the slot's own observation
   history up to and including the fork tick (all slots' observations of that world, t = 0 .. fork, first = True at
   t = 0 only: the trajectory starts a new episode), and the plan: the queried slot's planned actions, WAIT for every
   other slot. Recurrent state: none is passed (rec_state = None, zeros); the learner rebuilds its state from the
   history, as in training after a reset.
4. Ground truth: the plan is simulated with ref.step from a copy of the fork state with the TRUE params (other slots
   WAIT, silence), and the realised bins are the queried slot's own observation bins (spec.obs_bins_np, = learn.nets.
   obs_bins) at the registered cells and channels after h ticks.
5. Discriminating filter: the same simulation with each identifiability alternative of the target
   (identify.alternatives, identify.with_program) in place of the true condition. A query is DISCRIMINATING when the
   realised bins of the true program differ from those of at least one alternative at some registered cell and
   channel.
Plans share prefixes, so each program variant is simulated once per prefix (a trie). Everything except the
observation histories and the plans stays evaluator-side: the gate records, the channels, the truth, the
alternatives' bins and the filter verdicts are never handed to a predictor (isolation.LearnerQueryBatch).
"""
from __future__ import annotations

import dataclasses

import numpy as np

from ... import schema
from . import gate as G
from . import rollout as RO
from .spec import DEFAULT_SPEC, QuerySpec, obs_bins_np, plan_library, registered_cells, registered_channels

KINDS = ("near_gate", "random")


@dataclasses.dataclass(frozen=True)
class ForkQuota:
    """Forks drawn per world for each (source, kind); ``other``: ((source, kind, n), ...) for supplied actors'
    trajectories (e.g. ("learner", "near_gate", 8))."""
    random_near_gate: int = 8
    random_random: int = 8
    lab_near_gate: int = 16
    lab_random: int = 4
    other: tuple = ()

    def get(self, source: str, kind: str) -> int:
        for s, k, n in self.other:
            if (s, k) == (source, kind):
                return int(n)
        if source in ("random", "lab"):
            return int(getattr(self, f"{source}_{kind}", 0))
        return 0


@dataclasses.dataclass(frozen=True)
class Sources:
    """The declared evaluator policies and their lengths."""
    random: bool = True
    T_random: int = 96
    lab: bool = True
    T_lab: int = 64
    lab_preheats: tuple = RO.LAB_PREHEATS
    lab_ramps: tuple = RO.LAB_RAMPS
    lab_regulators: bool = True


@dataclasses.dataclass
class Fork:
    traj: int
    t: int
    slot: int
    source: str
    kind: str
    near: bool
    rel: float
    critical: float
    value: int
    field: int
    cond: int
    primed: bool


@dataclasses.dataclass
class WorldQueries:
    """One world's queries: forks x plans. ``obs`` holds the learner-visible observation arrays of every trajectory
    (the only part a predictor ever sees, through isolation.LearnerQueryBatch). Every other field is evaluator-only."""
    world: str                       # alias, never a seed
    target: int
    channels: list                   # registered grid channels (evaluator-only: they name the target's products)
    cells: list                      # registered window cells
    plans: list                      # spec.Plan
    obs: list                        # per trajectory {"grid", "vec"}
    traj_labels: list
    forks: list                      # Fork
    truth: np.ndarray                # int8 [F, P, n_cells, n_ch]
    alt: np.ndarray                  # int8 [F, k, P, n_cells, n_ch]
    n_alt: int
    discriminating: np.ndarray       # bool [F, P]
    n_candidates: dict               # (source, kind) -> number of candidates before the draw
    spec_digest: str

    @property
    def n_queries(self) -> int:
        return len(self.forks) * len(self.plans)


def _variant_bins(cfg, params_v, s_fork, slot, plans, cells, channels, nb, noise_key=None):
    """int8 [P, n_cells, n_ch]: realised bins of every plan from s_fork under params_v (trie over plan prefixes)."""
    A = cfg.n_agents
    states = {(): s_fork}
    for pl in sorted(plans, key=lambda p: p.h):
        for d in range(1, pl.h + 1):
            pre = pl.actions[:d]
            if pre in states:
                continue
            a = np.full(A, schema.A_WAIT, np.int32)
            a[slot] = pre[-1]
            states[pre] = RO.step(cfg, params_v, states[pre[:-1]], a, RO.silence(cfg), noise_key)[0]
    ci = np.asarray([c[0] for c in cells])
    cj = np.asarray([c[1] for c in cells])
    out = np.zeros((len(plans), len(cells), len(channels)), np.int8)
    for p, pl in enumerate(plans):
        g = RO.learner_obs(cfg, params_v, states[pl.actions])["grid"][slot]          # [V, V, C]
        out[p] = obs_bins_np(g[ci, cj][:, channels], nb)
    return out


def _draw(rng, cands: list, n: int) -> list:
    if n <= 0 or not cands:
        return []
    idx = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    return [cands[i] for i in sorted(idx.tolist())]


def world_queries(cfg, params, state0, world: str, select_seed: int, spec: QuerySpec = DEFAULT_SPEC,
                  quota: ForkQuota = ForkQuota(), sources: Sources = Sources(), target: int | None = None,
                  extra_trajectories=(), noise_key=None) -> WorldQueries:
    """Build one world's queries (see the module docstring). ``extra_trajectories``: rollout.Trajectory objects from
    supplied actors (their source names draw forks only through ForkQuota.other); ``target``: default the world's
    first identifiability target."""
    from ...gen import identify
    r = int(identify.targets(cfg, params)[0] if target is None else target)
    plans = plan_library(cfg, spec)
    cells = registered_cells(cfg, spec)
    channels = registered_channels(cfg, params, r)
    rng = np.random.default_rng(np.random.SeedSequence([int(select_seed) & 0xFFFFFFFF, 0x4C32]))
    trajs = []
    if sources.random:
        trajs.append(RO.random_trajectory(cfg, params, state0, int(rng.integers(0, 2 ** 31)), sources.T_random,
                                          noise_key=noise_key))
    if sources.lab:
        trajs += RO.lab_trajectories(cfg, params, state0, r, sources.T_lab, sources.lab_preheats, sources.lab_ramps,
                                     sources.lab_regulators, noise_key=noise_key)
    trajs += list(extra_trajectories)
    # fork candidates
    cands: dict = {}
    for ti, tr in enumerate(trajs):
        for t, s in enumerate(tr.states):
            f = G.cell_fields(cfg, s)
            alive = np.asarray(s["agent_alive"]) > 0
            for slot in tr.query_slots:
                if not alive[slot]:
                    continue
                y, x = G.front_cell(cfg, s, slot)
                gi = G.gate_info(cfg, params, r, s, y, x, spec, fields=f)
                fk = Fork(ti, t, int(slot), tr.source, "", bool(gi["near"]), float(gi["rel"]),
                          float(gi["critical"]), int(gi["value"]), int(gi["field"]), int(gi["cond"]),
                          G.primed(cfg, params, r, s, y, x))
                cands.setdefault((tr.source, "random"), []).append(fk)
                if fk.near and fk.primed:
                    cands.setdefault((tr.source, "near_gate"), []).append(fk)
    forks = []
    n_cand = {}
    for (src, kind) in sorted(cands):
        n_cand[f"{src}/{kind}"] = len(cands[(src, kind)])
        for fk in _draw(rng, cands[(src, kind)], quota.get(src, kind)):
            forks.append(dataclasses.replace(fk, kind=kind))
    # ground truth and the filter
    alts = identify.alternatives(cfg, params, r, int(cfg.m4.ident_k)) if getattr(cfg, "m4", None) else []
    alt_params = [identify.with_program(params, r, a) for a in alts]
    F, P, nc, nh = len(forks), len(plans), len(cells), len(channels)
    truth = np.zeros((F, P, nc, nh), np.int8)
    altb = np.zeros((F, len(alts), P, nc, nh), np.int8)
    for fi, fk in enumerate(forks):
        s = trajs[fk.traj].states[fk.t]
        truth[fi] = _variant_bins(cfg, params, s, fk.slot, plans, cells, channels, spec.n_bins, noise_key)
        for ai, pa in enumerate(alt_params):
            altb[fi, ai] = _variant_bins(cfg, pa, s, fk.slot, plans, cells, channels, spec.n_bins, noise_key)
    disc = (np.any(altb != truth[:, None], axis=(1, 3, 4)) if alts else np.zeros((F, P), bool))
    return WorldQueries(world=str(world), target=r, channels=list(channels), cells=list(cells), plans=plans,
                        obs=[tr.obs for tr in trajs], traj_labels=[tr.label for tr in trajs], forks=forks,
                        truth=truth, alt=altb, n_alt=len(alts), discriminating=disc, n_candidates=n_cand,
                        spec_digest=spec.digest())


def query_records(wq: WorldQueries) -> list[dict]:
    """EVALUATOR-ONLY flat records (one per fork x plan) for reports; no observation arrays, no params."""
    out = []
    for fi, fk in enumerate(wq.forks):
        for p, pl in enumerate(wq.plans):
            out.append({"world": wq.world, "fork": fi, "traj": wq.traj_labels[fk.traj], "t": fk.t, "slot": fk.slot,
                        "source": fk.source, "kind": fk.kind, "near": fk.near,
                        "rel": fk.rel if np.isfinite(fk.rel) else None, "primed": fk.primed,
                        "plan": pl.label, "h": pl.h, "discriminating": bool(wq.discriminating[fi, p])})
    return out
