"""Evaluator-controlled VARIANTS of Family A world sets for the D3 verifier (protocol section 4.4). EVALUATOR-SIDE.

Every function takes a WorldSet and its gen.disc mechanism records and returns a new WorldSet (provenance naming the
parent set and the transform) with the records that describe it. Nothing here is ever a learner input; a policy only
ever sees env.observe of the resulting states.

Nuisance variation (generalization):
* `nuisance_set`: `species_relabel` (a consistent permutation of the species labels over every species-indexed param
  and state field; the records' species indices mapped with it) followed by `agent_redraw_reachable` (each agent moved
  to another free cell of the region the agents could reach at t = 0, so every deposit stays reachable; new
  headings). The hidden law is the same law under other names and other initial conditions.

Interventions on the candidate (the effect must vanish):
* `trigger_actions(cfg, mtype)` / `ablation_map(cfg, mtype)`: the physical actions through which an agent causes the
  type's primary manifestation (intake: REACT; thermal, ignition: APPLY_HEAT; mixing, catalysis: every RELEASE(k)) and
  the actuator map that executes WAIT in their place (rollout aux["action_map"]);
* `knockout_set`: the cause species (X; the catalyst C for catalysis) removed from every cell and carry.

Null controls:
* `law_absent_set` (PLACEBO): the law's cause requirement raised beyond reach in the hidden reaction row; terrain,
  matter, agents and every observable are unchanged, so a policy's observations are identical until the law would
  have manifested, and the mechanism never manifests. The D3 metric is zero on it BY CONSTRUCTION (the detector
  requires the law's own reaction to fire); tests check that, so the verifier spends no rollouts on it.
* role twins (roles swapped): disc_metric.twin_set.

Adversarial calibration worlds (never used to verify a learner):
* `passive_set`: one cause deposit per world made SELF-FIRING (thermal / ignition: a large stock held above the
  threshold; mixing: the co-reactant stocked in the same cell; catalysis: the catalyst stocked with it), so the law
  manifests for a sustained window with no agent action. A policy that merely approaches matter collects proximity
  attributions there; the learner-level ablation (and the world-level lab null) must catch it.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .. import schema
from . import worlds as WD

CAUSE_ROLE = {"intake": "X", "thermal": "X", "ignition": "X", "mixing": "X", "catalysis": "C"}


# ------------------------------------------------------------------------------------------------ trigger actions
def trigger_actions(cfg, mtype: str) -> list[int]:
    if mtype == "intake":
        return [schema.a_react(cfg)]
    if mtype in ("thermal", "ignition"):
        return [schema.a_heat(cfg)]
    if mtype in ("mixing", "catalysis"):
        return [schema.a_release(cfg, k) for k in range(cfg.chemistry.n_species)]
    raise ValueError(f"unknown Family A type {mtype!r}")


def ablation_map(cfg, mtype: str) -> np.ndarray:
    """int32 [n_actions]: identity except the type's trigger actions -> WAIT."""
    m = np.arange(schema.n_actions(cfg), dtype=np.int32)
    m[trigger_actions(cfg, mtype)] = schema.A_WAIT
    return m


# ------------------------------------------------------------------------------------------------ records
def _set(ws, P, S, records, kind: str, extra: dict | None = None):
    out = WD.WorldSet(ws.cfg, P, S, [f"{a}~{kind}" for a in ws.aliases], None,
                      {"kind": f"variant/{kind}", "parent_set_id": ws.provenance.get("set_id"), **(extra or {})})
    out.provenance["set_id"] = out.content_sha256()[:16]
    return out, records


def _map_species_dict(d: dict, perm) -> dict:
    return {str(int(perm[int(k)])): v for k, v in d.items()}


# positions of species indices in gen.disc.controllers.run_plan stages (as disc_metric._SPECIES_POS)
_SPECIES_POS = {"grasp": (1,), "face": (1, 2), "release": (1,), "grasp_front": (1,), "heat_until": (1,)}


def relabel_record(record: dict, perm) -> dict:
    """The record of a species-relabelled world: species k -> perm[k] in roles, laws, distractors, plan and deposits.
    The structural signature (compositions) is unchanged; the content hashes refer to the parent world."""
    perm = [int(x) for x in perm]
    m = lambda k: perm[int(k)] if int(k) >= 0 else int(k)          # noqa: E731
    rec = json.loads(json.dumps(record))
    rec["roles"] = {k: ([m(x) for x in v] if isinstance(v, list) else m(v)) for k, v in record["roles"].items()}
    rec["distractor_species"] = [m(k) for k in record["distractor_species"]]
    for law in rec["laws"]:
        law["reactants"] = _map_species_dict(law["reactants"], perm)
        law["products"] = _map_species_dict(law["products"], perm)
        law["catalyst"] = m(law["catalyst"])
    plan = []
    for st in record["plan"]:
        st = list(st)
        for i in _SPECIES_POS.get(st[0], ()):
            if i < len(st):
                st[i] = [m(x) for x in st[i]] if isinstance(st[i], (list, tuple)) else m(st[i])
        plan.append(st)
    rec["plan"] = plan
    rec["deposits"] = {str(m(k)): v for k, v in record.get("deposits", {}).items()}
    rec["observables"] = record.get("observables")          # channel names refer to the parent's labels
    rec["variant"] = {"species_relabel": perm, "parent_params_sha256": record.get("params_sha256")}
    return rec


def _perm(rng, K: int) -> np.ndarray:
    p = rng.permutation(K)
    while K > 1 and np.array_equal(p, np.arange(K)):
        p = rng.permutation(K)
    return p


def agent_redraw_reachable(cfg, p: dict, s: dict, rng: np.random.Generator) -> dict:
    """Every agent moved to a distinct free (non-ROCK, non-solid, no deposit, no agent) cell of the region reachable
    from the agents' original cells; new headings. Deposits stay where they were, and stay reachable."""
    from ..env.public import cell_solid
    from ..gen.disc.common import reachable_mask
    s2 = {k: np.array(v, copy=True) for k, v in s.items()}
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= reachable_mask(np.asarray(s["cell_terrain"]), tuple(int(v) for v in s["agent_pos"][j]))
    solid = np.asarray(cell_solid(np, cfg, p, s))
    empty = np.asarray(s["cell_matter"]).sum(-1) == 0
    ok = reach & ~solid & empty & (np.asarray(s["cell_terrain"]) != schema.TERRAIN_ROCK)
    free = np.argwhere(ok)
    if len(free) < cfg.n_agents:
        raise ValueError("no room to redraw the agents")
    pick = rng.choice(len(free), size=cfg.n_agents, replace=False)
    s2["agent_pos"] = free[pick].astype(np.asarray(s["agent_pos"]).dtype)
    s2["agent_dir"] = rng.integers(0, 4, cfg.n_agents).astype(np.asarray(s["agent_dir"]).dtype)
    return s2


def _rng(ws, kind: str, rep: int) -> np.random.Generator:
    sid = ws.provenance.get("set_id") or ws.content_sha256()[:16]
    h = hashlib.sha256(f"crucible6/discovery/disc-variant/{sid}/{kind}/{rep}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def nuisance_set(ws, records: list, rep: int = 0):
    """agent_redraw_reachable(species_relabel(ws)), deterministic in (set content, rep); records mapped."""
    rng = _rng(ws, "nuisance", rep)
    K = ws.cfg.chemistry.n_species
    P, S, R = [], [], []
    for p, s, rec in zip(ws.params, ws.states, records):
        perm = _perm(rng, K)
        p2, s2 = WD.relabel_species(ws.cfg, p, s, perm)
        s3 = agent_redraw_reachable(ws.cfg, p2, s2, rng)
        P.append(p2)
        S.append(s3)
        R.append(relabel_record(rec, perm))
    return _set(ws, P, S, R, "nuisance", {"transform": "agent_redraw_reachable(species_relabel(set))", "rep": rep})


# ------------------------------------------------------------------------------------------------ interventions
def knockout_set(ws, records: list):
    """The cause species removed from every cell and carry (records unchanged: same law, cause now absent)."""
    P, S = [], []
    for p, s, rec in zip(ws.params, ws.states, records):
        k = int(rec["roles"][CAUSE_ROLE[rec["mtype"]]])
        s2 = {kk: np.array(v, copy=True) for kk, v in s.items()}
        s2["cell_matter"][..., k] = 0
        s2["agent_carry"][..., k] = 0
        P.append(p)
        S.append(s2)
    return _set(ws, P, S, list(records), "cause_knockout")


def law_absent_set(ws, records: list):
    """PLACEBO: the law's reaction row needs more of the cause species than can ever be gathered (hidden params only;
    every observable unchanged). Single-law Family A worlds: the law never manifests."""
    P = []
    for p, rec in zip(ws.params, records):
        r = int(rec["detector"]["reaction"])
        k = int(rec["roles"][CAUSE_ROLE[rec["mtype"]]])
        p2 = {kk: np.array(v, copy=True) for kk, v in p.items()}
        big = int(min(np.iinfo(p2["rx_reactants"].dtype).max, 10 ** 6))
        if rec["mtype"] == "catalysis":
            # the catalyst is required as presence (>= 1); raise the reactant need instead
            k = int(rec["roles"]["X"])
        p2["rx_reactants"][r, k] = big
        P.append(p2)
    return _set(ws, P, [dict(s) for s in ws.states], list(records), "law_absent")


# ------------------------------------------------------------------------------------------------ adversarial worlds
def passive_set(ws, records: list, stock: int = 24, extra_heat: int = 64):
    """CALIBRATION ONLY: one cause deposit per world made self-firing (see the module docstring). The stock is capped
    so the cell stays non-solid."""
    cfg = ws.cfg
    P, S = [], []
    for p, s, rec in zip(ws.params, ws.states, records):
        mt = rec["mtype"]
        if mt == "intake":
            raise ValueError("intake has no passive path (REACT is the only way the law applies)")
        s2 = {kk: np.array(v, copy=True) for kk, v in s.items()}
        X = int(rec["roles"]["X"])
        y, x, _ = rec["deposits"][str(X)][0]
        mass = np.asarray(p["species_mass"]).astype(np.int64)
        add = {X: stock}
        if mt == "mixing":
            add[int(rec["roles"]["Y"])] = stock
        if mt == "catalysis":
            add[int(rec["roles"]["C"])] = 1
        # cap the stock so that the cell stays below solid_mass
        cur = s2["cell_matter"][y, x].astype(np.int64)
        for k, n in add.items():
            cur[k] = max(int(cur[k]), int(n))
        while int(cur @ mass) >= cfg.solid_mass and cur[X] > 1:
            cur[X] -= 1
            if mt == "mixing":
                Yk = int(rec["roles"]["Y"])
                cur[Yk] = max(1, cur[Yk] - 1)
        s2["cell_matter"][y, x] = cur.astype(s2["cell_matter"].dtype)
        if mt in ("thermal", "ignition"):
            T = int(rec["hidden_parameters"]["threshold"])
            s2["cell_heat"][y, x] = max(int(s2["cell_heat"][y, x]), T + int(extra_heat))
        P.append(p)
        S.append(s2)
    return _set(ws, P, S, list(records), "passive", {"stock": stock, "extra_heat": extra_heat,
                                                      "label": "calibration adversary worlds (passive dynamics)"})


def dense_set(ws, records: list, frac: float = 0.5, units: int = 2):
    """CALIBRATION ONLY ("accidental high rate" worlds): about ``frac`` of the free cells of the agents' region get
    ``units`` of a law species (intake / thermal / ignition: X; mixing: X and Y alternately; catalysis: X and the
    catalyst C alternately), so open-loop action statistics trigger the law often. Reactant pairs never share a cell,
    so nothing fires without an agent (as Family A admission requires). Deterministic in the set content."""
    from ..gen.disc.common import reachable_mask
    cfg = ws.cfg
    rng = _rng(ws, "dense", 0)
    P, S = [], []
    for p, s, rec in zip(ws.params, ws.states, records):
        mt = rec["mtype"]
        R = rec["roles"]
        sp = ([int(R["X"]), int(R["Y"])] if mt == "mixing" else
              [int(R["X"]), int(R["C"])] if mt == "catalysis" else [int(R["X"])])
        s2 = {k: np.array(v, copy=True) for k, v in s.items()}
        reach = np.zeros((cfg.height, cfg.width), bool)
        for j in range(cfg.n_agents):
            reach |= reachable_mask(np.asarray(s["cell_terrain"]), tuple(int(v) for v in s["agent_pos"][j]))
        empty = np.asarray(s["cell_matter"]).sum(-1) == 0
        ok = reach & empty & (np.asarray(s["cell_terrain"]) != schema.TERRAIN_ROCK)
        for (y, x) in s["agent_pos"]:
            ok[int(y), int(x)] = False
        cells = np.argwhere(ok)
        pick = cells[rng.random(len(cells)) < frac]
        mass = np.asarray(p["species_mass"]).astype(np.int64)
        for i, (y, x) in enumerate(pick):
            k = sp[i % len(sp)]
            u = int(units)
            while u > 1 and u * int(mass[k]) >= cfg.solid_mass:
                u -= 1
            if u * int(mass[k]) < cfg.solid_mass:
                s2["cell_matter"][y, x, k] = u
        P.append(p)
        S.append(s2)
    return _set(ws, P, S, list(records), "dense", {"frac": frac, "units": units,
                                                    "label": "calibration adversary worlds (accidental high rate)"})
