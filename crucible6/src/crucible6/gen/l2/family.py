"""L2 family variants (INTERFACE_CONTRACTS_v4 7.2; D6-72): admitted M4 worlds in which the only exothermic
opportunity near the agents is gated by the target mechanism. Design record: docs/status/CD_L2_family.md.

Why the gate has to bind through matter. Agent REACT runs a reaction on CARRIED matter and ignores conditions and
activation (v2.1 1.3, L15); cell conditions gate only spontaneous cell reactions (5.4). Agent energy is credited
only by REACT (signals.intake_energy). So a hidden condition program can gate intake only through what matter exists:
in an L2 world the fuel of every exothermic agent reaction is a species that nothing but the target's CELL reaction
makes, and that cell reaction fires only when an agent sets the gate (heats the loaded cell into the condition's
range). Everything here is generator-side selection on unchanged worlds: ``gen.generate`` / ``gen.initial_state``
/ ``gen.admit`` / the N13 gate are used as they are, so an L2 world IS a world of its base family.

The L2 property of a world (target r* = ``identify.targets(cfg, params)[0]``, the N13 gate's target):

* **S1 no ungated opportunity (static, exact, conservative).** Free species = every species in any deposit or
  emitted by any non-ROCK source (the whole world). With the target's cell reaction removed, no finite combination
  of agent REACTs of ANY reaction (each credited rx_delta_e, as signals.intake_energy; conditions, activation,
  catalysts and energy limits ignored) and cell firings of the OTHER reactions (credit 0), fed by unlimited free
  species, has positive total credited chemistry. Checked on every extreme ray of the cone {z >= 0 : the net production of every non-free
  species >= 0} with exact integer arithmetic (``cone_positive``).
* **S2 gated opportunity (static).** The target's reactants and catalyst are free NEAR the agents (deposits or
  sources in the agents' connected non-ROCK region); the gated set G is non-empty: reactions r != r* with
  rx_delta_e - react_cost > 0 whose reactants and catalyst are near-free or products of r*, and which need at least
  one non-free species (the fuel).
* **D1 closed without acting (simulated).** In the no-agent world from state0 (agents removed), ticks 0..horizon:
  (a) r* never fires, so no fuel appears without an agent; (b) loading one reactant set of r* (and its catalyst) into
  a cell and waiting would fire r* (its whole cell firing test: activation, heat + delta_e >= 0 and the condition,
  own-cell fields with the kit, neighbour sums without it) at no more than OPEN_FRAC_MAX of the (non-ROCK cell,
  tick) pairs. Fuel needs an agent that heats a loaded cell, or that finds one of the rare places and times where
  the ambient state already satisfies the hidden mechanism.
* **D2 openable with learner affordances (simulated).** A scripted experimenter (one body with the agent's initial
  energy, its own MEASURE readings and carry only; the designed lab of the N13 gate at a site in the agents'
  region, kit = reactants of r*, its catalyst and the free co-reactants of one gated reaction) applies heat,
  watches its own MEASURE readings of the fuel, GRASPs the fuel, REACTs, and is credited positive chemistry by a
  reaction of G (signals.intake_energy). The same script with every APPLY_HEAT replaced by WAIT (the control) must
  make no fuel and get no positive credit.

Admission of an L2 world (``admit_l2``) = the L2 property of its own program + the base family admission unchanged
(``gen.admit``: well-formed, stable, nondegenerate, opportunity, observable, identifiability with k = 4 on r*) +
shuffle readiness (``gen.l2.shuffle``: >= SHUFFLE_K skeleton-matched alternative programs that keep the property).

Reports carry counts, indices of reactions and booleans; never a program, a canonical string or species identity.
Everything here is evaluator-side (it reads params).
"""
from __future__ import annotations

import hashlib
import itertools

import numpy as np

from ... import law, schema
from ...config import ChemistryBudget
from ...schema import A_WAIT, DIRS, TERRAIN_ROCK
from .. import identify, schema3, schema4
from ..m2gen import effective_activation
from ..families4 import family_config

# ---------------------------------------------------------------- family-level design constants (part of the design)
L2_FAMILIES = {"M4-thermal-L2": "M4-thermal", "M4-regulatory-L2": "M4-regulatory"}
VALIDATED_FAMILIES = ("M4-thermal-L2",)     # D6-76: the others refuse to build without an explicit development flag
# generator knobs only (the interface equals the base family's): half the deposit cells (base 0.10) and three
# reactions (base 4) make a non-free fuel and an ungated-free chemistry more frequent (static rates in CD_L2_family.md)
L2_OVERRIDES = {"deposit_fraction": 0.05, "n_reactions": 3}
OPEN_FRAC_MAX = 0.10        # D1: at most this fraction of (non-ROCK cell, tick) pairs fires r* when merely loaded
AMBIENT_MARGIN = 8          # reported only: the open fraction with heat shifts in [-8, 8] (one APPLY_HEAT)
WITNESS_TICKS = 128         # D2: ticks per witness run after the lab is set
WITNESS_PREHEATS = (0, 8, 16)
WITNESS_SETS = 2            # reactant sets of r* loaded into the lab cell
WITNESS_EXTRA_SITES = 4     # hottest near lab cells tried after the N13 lab sites
WITNESS_HEATS_PER_MEASURE = 3
SHUFFLE_K = 4               # shuffle readiness: alternatives that keep the L2 property (contract 7.1 control)
SHUFFLE_DRAW = 24          # alternatives drawn at most (identify.alternatives; the first 4 are the N13 alternatives)
MAX_TRIES = 8192            # seed walk of generate_admitted_l2
NONDEGENERATE_L2_READING = True   # admission (c) reading for L2 worlds (see admit_l2); a lead ruling


class UnvalidatedFamily(NotImplementedError):
    """An L2 family (or configuration) whose gate the D2 witness and the independent checker cannot yet act on."""


def heat_only(cfg) -> bool:
    """True if the configuration's condition programs read heat only (law family weights (w, 0, 0, 0)): the gates
    the D2 witness (which only heats) and scripts/l2_cd_check.py are validated for (D6-76)."""
    w = tuple(int(x) for x in cfg.m2.law.family_weights)
    return w[0] > 0 and not any(w[1:])


def require_validated(cfg, development: bool = False) -> None:
    """Refuse configurations whose conditions read more than heat (e.g. M4-regulatory-L2: regulator species) unless
    ``development`` is set explicitly: the witness and the checker do not load regulators, excite or bond yet."""
    if not heat_only(cfg) and not development:
        raise UnvalidatedFamily(
            "this L2 configuration's conditions read more than heat; the D2 witness and the independent checker only "
            "heat (no regulator loading), so it is not validated (D6-76). Pass development=True for development use "
            "only")


def family_config_l2(name: str, development: bool = False, **overrides):
    """The world configuration of an L2 family variant: its base M4 family with L2_OVERRIDES (generator knobs only;
    the observation and action interface equals the base family's). Only M4-thermal-L2 is validated;
    "M4-regulatory-L2" raises UnvalidatedFamily unless ``development=True`` (D6-76)."""
    if name not in L2_FAMILIES:
        raise ValueError(f"unknown L2 family {name!r}; known: {tuple(L2_FAMILIES)}")
    if name not in VALIDATED_FAMILIES and not development:
        raise UnvalidatedFamily(f"{name} is not validated: the D2 witness and scripts/l2_cd_check.py do not load "
                                "regulators yet (D6-76); pass development=True for development use only")
    kw = {k: v for k, v in L2_OVERRIDES.items() if k != "n_reactions"}
    kw["chemistry"] = ChemistryBudget(n_reactions=L2_OVERRIDES["n_reactions"])
    kw.update(overrides)
    return family_config(L2_FAMILIES[name], **kw)


def ambient_ticks(cfg) -> int:
    """D1 window: the episode horizon (episodes start from state0, a cold world)."""
    return int(cfg.horizon)


# ---------------------------------------------------------------- places and species
def near_cells(cfg, state0) -> np.ndarray:
    """bool[H, W]: the non-ROCK cells 4-connected through non-ROCK cells to some agent's start cell (where the
    agents can stand or face; solid matter can be grasped away, so only ROCK is a wall here)."""
    t = np.asarray(state0["cell_terrain"])
    H, W = t.shape
    ok = t != TERRAIN_ROCK
    seen = np.zeros((H, W), bool)
    stack = []
    for p in np.asarray(state0["agent_pos"]):
        y, x = int(p[0]), int(p[1])
        if ok[y, x] and not seen[y, x]:
            seen[y, x] = True
            stack.append((y, x))
    while stack:
        y, x = stack.pop()
        for dy, dx in DIRS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and ok[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    return seen


def free_species(cfg, params, state0, cells=None) -> np.ndarray:
    """bool[K]: species in a deposit (state0 matter on a non-ROCK cell) or emitted by a non-ROCK source, restricted to
    ``cells`` (bool[H, W]) when given."""
    t = np.asarray(state0["cell_terrain"])
    mask = (t != TERRAIN_ROCK) if cells is None else (np.asarray(cells, bool) & (t != TERRAIN_ROCK))
    have = np.asarray(state0["cell_matter"])[mask].sum(axis=0) > 0
    for s in range(int(np.asarray(params["src_species"]).shape[0])):
        y, x = int(params["src_y"][s]), int(params["src_x"][s])
        if mask[y, x]:
            have[int(params["src_species"][s])] = True
    return have


# ---------------------------------------------------------------- S1: exact cone check
def _det(m) -> int:
    """Exact integer determinant (Bareiss fraction-free elimination)."""
    m = [list(map(int, r)) for r in m]
    n = len(m)
    if n == 0:
        return 1
    sign, prev = 1, 1
    for k in range(n - 1):
        if m[k][k] == 0:
            sw = next((i for i in range(k + 1, n) if m[i][k] != 0), None)
            if sw is None:
                return 0
            m[k], m[sw] = m[sw], m[k]
            sign = -sign
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * m[k][k] - m[i][k] * m[k][j]) // prev
        prev = m[k][k]
    return sign * m[n - 1][n - 1]


def positive_ray(rows, gains):
    """Exact: a z >= 0 (one integer entry per process) with rows @ z >= 0 and gains @ z > 0, or None if none exists.

    The set {z : z >= 0, rows @ z >= 0} is a pointed polyhedral cone, so a linear objective is positive somewhere on
    it iff it is positive on one of its extreme rays. Every extreme ray is the 1-dimensional solution space of n - 1
    linearly independent tight constraints (n = number of processes); it is computed exactly as the vector of signed
    (n - 1)-minors and returned if it (or its negation) satisfies every constraint with a positive objective."""
    n = len(gains)
    G = [list(map(int, r)) for r in rows if any(r)] + [[int(j == i) for j in range(n)] for i in range(n)]
    h = [int(g) for g in gains]
    if n == 0:
        return None
    if n == 1:
        return (1,) if h[0] > 0 and all(g[0] >= 0 for g in G) else None
    seen = set()
    for S in itertools.combinations(range(len(G)), n - 1):
        A = [G[i] for i in S]
        v = [(-1) ** j * _det([[a[c] for c in range(n) if c != j] for a in A]) for j in range(n)]
        if not any(v):
            continue
        for sgn in (1, -1):
            w = tuple(sgn * x for x in v)
            if w in seen:
                continue
            seen.add(w)
            if all(sum(g[c] * w[c] for c in range(n)) >= 0 for g in G) and sum(h[c] * w[c] for c in range(n)) > 0:
                return w
    return None


def cone_positive(rows, gains) -> bool:
    """True iff ``positive_ray(rows, gains)`` exists."""
    return positive_ray(rows, gains) is not None


def chemistry(cfg, params, state0, r: int) -> dict:
    """S1 and S2 for target r (static; independent of the condition program). Indices only, evaluator-side."""
    rc = int(cfg.react_cost)
    reac = np.asarray(params["rx_reactants"]).astype(np.int64)
    prod = np.asarray(params["rx_products"]).astype(np.int64)
    cat = np.asarray(params["rx_catalyst"]).astype(np.int64)
    gain = np.asarray(params["rx_delta_e"]).astype(np.int64) - rc
    R, K = reac.shape
    free_all = free_species(cfg, params, state0)
    near = near_cells(cfg, state0)
    free_near = free_species(cfg, params, state0, near)
    rows = [[int(prod[q, k] - reac[q, k]) for q in range(R)] for k in range(K) if not free_all[k]]
    # S1 counts CREDITED chemistry (signals.intake_energy credits rx_delta_e per successful REACT, the I metric's
    # unit), so it is stricter than counting the agent's gain net of react_cost. Per reaction the better of an agent
    # REACT (credit delta_e) and, for r != target, a cell firing (credit 0): same stoichiometry
    credit = np.asarray(params["rx_delta_e"]).astype(np.int64)
    h1 = [int(credit[q]) if q == r else int(max(credit[q], 0)) for q in range(R)]
    s1 = not cone_positive(rows, h1)

    def needs(q):
        return [int(k) for k in np.flatnonzero(reac[q])] + ([int(cat[q])] if cat[q] >= 0 else [])

    target_near = all(free_near[k] for k in needs(r))
    avail = free_near | (prod[r] > 0)
    gated = [q for q in range(R) if q != r and gain[q] > 0 and all(avail[k] for k in needs(q))
             and any(not free_all[k] for k in needs(q))]
    fuel = [int(k) for k in range(K) if prod[r, k] > 0 and not free_all[k]]
    return {"s1_no_ungated_opportunity": bool(s1), "target_reactants_near": bool(target_near),
            "gated": gated if target_near else [], "fuel": fuel,
            "s2_gated_opportunity": bool(target_near and gated),
            "n_free_species": int(free_all.sum()), "n_near_cells": int(near.sum())}


def gated_reactions(cfg, params, state0, r: int | None = None) -> list[int]:
    """G of an L2 world (for the I metric's event restriction): reactions credited only through the target."""
    r = identify.targets(cfg, params)[0] if r is None else r
    return chemistry(cfg, params, state0, r)["gated"]


# ---------------------------------------------------------------- D1: closed without acting
def no_agent_start(state0) -> dict:
    """state0 without agents (identify.warm_state's preparation: alive, energy, carry and respawn zeroed)."""
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    s["agent_alive"][:] = 0
    s["agent_energy"][:] = 0
    s["agent_carry"][:] = 0
    if "agent_respawn" in s:
        s["agent_respawn"][:] = 0
    return s


def kit_vector(cfg, params, r: int, sets: int = 1) -> np.ndarray:
    """int64[K]: ``sets`` reactant sets of r plus its catalyst."""
    v = np.asarray(params["rx_reactants"])[r].astype(np.int64) * int(sets)
    c = int(np.asarray(params["rx_catalyst"])[r])
    if c >= 0:
        v[c] += 1
    return v


def fires_if_loaded(cfg, params, state, r: int, kit, shifts) -> np.ndarray:
    """bool[H, W]: r's cell firing test (5.4: heat >= activation (excitation drop on excited cells when ex_chem),
    heat + delta_e >= 0 and the condition) holds for some heat shift d in ``shifts`` (heat + d clipped at 0) with
    ``kit`` added to the cell's own matter (every cell evaluated as if it alone were loaded: own-cell rows with the
    kit, neighbour sums without it; the kit supplies r's reactants and catalyst)."""
    m2 = cfg.m2
    heat = np.asarray(state["cell_heat"]).astype(np.int64)
    H, W = heat.shape
    ex = np.asarray(state["cell_excite"], np.int64) if m2.excitation else np.zeros((H, W), np.int64)
    deg = (law.bond_degree(np, np.asarray(state["cell_bond"], np.int32)).astype(np.int64) if m2.bonds
           else np.zeros((H, W), np.int64))
    planes = np.moveaxis(np.asarray(state["cell_matter"]), -1, 0).astype(np.int64)
    kitp = planes + np.asarray(kit, np.int64)[:, None, None]
    prog = np.asarray(params["rx_cond"])[r:r + 1].astype(np.int32)
    act = np.full((H, W), int(effective_activation(params)[r]), np.int64)
    if m2.ex_chem:
        act = np.where(ex == 1, np.maximum(0, act - int(np.asarray(params["rx_ex_drop"])[r])), act)
    de = int(np.asarray(params["rx_delta_e"])[r])
    out = np.zeros((H, W), bool)
    for d in shifts:
        hd = np.maximum(heat + int(d), 0)
        base = np.concatenate([hd[None], ex[None], deg[None], planes], 0).astype(np.int32)
        own = np.concatenate([hd[None], ex[None], deg[None], kitp], 0).astype(np.int32)
        cond = law.eval_np(prog, np.concatenate([own, law.neighbour_sum(np, base)], 0))[0] != 0
        out |= cond & (hd >= act) & (hd + de >= 0)
    return out


def ambient(cfg, params, state0, r: int, full: bool = False) -> dict:
    """D1 for target r with the program in params, over the no-agent world from state0, ticks 0..horizon:
    (a) r never fires (no fuel appears without an agent); (b) the fraction of (non-ROCK cell, tick) pairs at which a
    single loaded kit would fire r (``fires_if_loaded``, exact heat) is <= OPEN_FRAC_MAX. Stops at the first failure
    unless ``full``. Returns {"closed", "spontaneous", "open_frac", ("open_frac_margin" when full), "warm"}; warm is
    the state after identify.WARMUP_TICKS no-agent ticks (identify.warm_state's state, for the lab)."""
    T = ambient_ticks(cfg)
    kit = kit_vector(cfg, params, r)
    nonrock = np.asarray(state0["cell_terrain"]) != TERRAIN_ROCK
    total = int(nonrock.sum()) * (T + 1)
    budget = OPEN_FRAC_MAX * total
    from ... import ref
    A = cfg.n_agents
    B = schema3.bandwidth(cfg)
    silence = np.zeros((A, B), np.int32) if B else None
    wait = np.full(A, A_WAIT, np.int32)
    warm, n_open, n_margin, spont = None, 0, 0, 0
    s = no_agent_start(state0)
    for t in range(0, max(T, identify.WARMUP_TICKS) + 1):
        if t > 0:
            s, ev = ref.step(cfg, params, s, wait, utter=silence)
            spont += int(np.asarray(ev["rx_cell_count"])[r]) if t <= T else 0
        if t == identify.WARMUP_TICKS:
            warm = {k: np.array(v, copy=True) for k, v in s.items()}
        if t <= T:
            n_open += int((fires_if_loaded(cfg, params, s, r, kit, (0,)) & nonrock).sum())
            if full:
                n_margin += int((fires_if_loaded(cfg, params, s, r, kit, range(-AMBIENT_MARGIN, AMBIENT_MARGIN + 1))
                                 & nonrock).sum())
        if not full and (spont > 0 or n_open > budget):
            return {"closed": False, "spontaneous": spont, "open_frac": None, "first_fail_tick": t, "warm": None}
    out = {"closed": bool(spont == 0 and n_open <= budget), "spontaneous": spont, "open_frac": n_open / total,
           "warm": warm}
    if full:
        out["open_frac_margin"] = n_margin / total
    return out


# ---------------------------------------------------------------- D2: openable with learner affordances
def _lab(cfg, params, warm, site, kit: dict) -> dict:
    s = identify.lab_state(cfg, params, warm, site, kit)
    s["agent_energy"][0] = int(cfg.agent_energy_init)                 # a fresh agent, not the gate's E_id
    return s


def witness_run(cfg, params, warm, site, r: int, q: int, preheat: int, heat: bool = True,
                ticks: int = WITNESS_TICKS) -> dict:
    """One closed-loop witness: preheat L, RELEASE WITNESS_SETS reactant sets of r (and its catalyst) into L, then
    WITNESS_HEATS_PER_MEASURE APPLY_HEATs (WAITs when ``heat`` is False: the control) per MEASURE(fuel) until its own
    reading shows fuel; GRASP it, and REACT once the carry holds reaction q's reactants and catalyst. Uses only
    learner actions, the experimenter's own readings and its own carry. Returns counts and the credited energy of
    q (signals.intake_energy) on success."""
    from ... import ref
    from ...env.signals import intake_energy
    K = cfg.chemistry.n_species
    reac_q = np.asarray(params["rx_reactants"])[q].astype(np.int64)
    cat_q = int(np.asarray(params["rx_catalyst"])[q])
    prod_r = np.asarray(params["rx_products"])[r]
    need = reac_q.copy()
    if cat_q >= 0:
        need[cat_q] = max(need[cat_q], 1)
    fuel = [k for k in range(K) if need[k] > 0 and prod_r[k] > 0]
    kit_r = kit_vector(cfg, params, r, WITNESS_SETS)
    carry0 = {k: int(n) for k, n in enumerate(kit_r) if n}
    for k in range(K):                                  # q's other needs come in the kit (not the fuel)
        if need[k] > 0 and k not in fuel:
            carry0[k] = carry0.get(k, 0) + int(need[k])
    if sum(carry0.values()) > cfg.carry_cap or not fuel:
        return {"ok": False, "reason": "kit"}
    s = _lab(cfg, params, warm, site, {k: n for k, n in carry0.items() if n})
    gate = schema.a_heat(cfg) if heat else A_WAIT
    plan = [gate] * int(preheat)
    for k in range(K):
        plan += [schema.a_release(cfg, k)] * int(kit_r[k])
    A = cfg.n_agents
    B = schema3.bandwidth(cfg)
    silence = np.zeros((A, B), np.int32) if B else None
    total = len(plan) + int(ticks)
    out = {"ok": False, "fuel_seen": False, "heat_actions": 0, "ticks": total, "credited": 0, "fired": 0}
    kind, n_gate = None, 0                              # previous closed-loop action; gate actions since a MEASURE
    for t in range(total):
        carry = np.asarray(s["agent_carry"][0]).astype(np.int64)
        missing = [k for k in fuel if carry[k] < need[k]]
        reading = tuple(int(v) for v in s["agent_reading"][0])
        if t < len(plan):
            a0, kind = plan[t], None
        elif not missing:                               # the kit holds q's other reactants and catalyst
            a0, kind = schema.a_react(cfg), "react"
        elif kind == "measure" and reading[0] == 2 + missing[0] and reading[1] > 0:
            a0, kind = schema.a_grasp(cfg, missing[0]), "grasp"         # own reading shows fuel in L
            out["fuel_seen"] = True
        elif kind in (None, "grasp") or n_gate >= WITNESS_HEATS_PER_MEASURE:
            a0, kind, n_gate = schema4.a_measure(cfg, 1 + missing[0]), "measure", 0
        else:
            a0, kind, n_gate = gate, "gate", n_gate + 1                # APPLY_HEAT (control: WAIT)
        act = np.full(A, A_WAIT, np.int32)
        act[0] = a0
        prev = s
        s, ev = ref.step(cfg, params, s, act, utter=silence, noise_key=identify.GATE_NOISE_KEY)
        out["heat_actions"] += int(a0 == schema.a_heat(cfg))
        out["fired"] += int(np.asarray(ev["rx_cell_count"])[r])
        if kind == "react":
            cr = int(intake_energy(np, cfg, prev, s)[0])
            applied = [int(x) for x in np.flatnonzero(np.asarray(ev["rx_agent_count"]))]
            out.update(ticks=t + 1, credited=cr, applied=applied, ok=bool(cr > 0 and q in applied))
            return out
        if int(s["agent_alive"][0]) == 0:
            break
    return out


def witness_sites(cfg, params, warm, near) -> list:
    """Witness sites (P, d, L) near the agents: the N13 lab sites (hot, cold, open designs) whose P and L are near,
    then up to WITNESS_EXTRA_SITES more lab cells L in order of decreasing warm heat (ties by cell index): L empty,
    non-ROCK, not a source, near; P the first 4-neighbour of L (N, E, S, W) that is near, not a source and passable,
    the experimenter facing L. A fresh agent's heating raises a cell only some tens of heat units above ambient, so
    the hottest cells are where a gate above ambient can be reached."""
    H, W = cfg.height, cfg.width
    terrain, matter = np.asarray(warm["cell_terrain"]), np.asarray(warm["cell_matter"])
    src = {(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])}
    mass = np.asarray(params["species_mass"]).astype(np.int64)
    out = [site for site in identify.lab_sites(cfg, params, warm) if near[site[0]] and near[site[2]]]
    labs = {site[2] for site in out}
    heat = np.asarray(warm["cell_heat"]).astype(np.int64).reshape(-1)
    extra = 0
    for c in np.lexsort((np.arange(H * W), -heat)):
        if extra >= WITNESS_EXTRA_SITES:
            break
        ly, lx = divmod(int(c), W)
        if (ly, lx) in labs or not near[ly, lx] or terrain[ly, lx] == TERRAIN_ROCK or (ly, lx) in src or \
                matter[ly, lx].sum() > 0:
            continue
        for d, (dy, dx) in enumerate(DIRS):
            y, x = ly + dy, lx + dx
            if not (0 <= y < H and 0 <= x < W) or not near[y, x] or (y, x) in src:
                continue
            if int(matter[y, x].astype(np.int64) @ mass) >= cfg.solid_mass:
                continue
            out.append(((y, x), (d + 2) % 4, (ly, lx)))          # P faces L (the opposite direction)
            labs.add((ly, lx))
            extra += 1
            break
    return out


def witness(cfg, params, state0, warm, r: int, gated: list) -> dict:
    """D2: the first (site, gated reaction, preheat) whose heated run succeeds AND whose unheated control at the same
    site makes no fuel and gets no credit. Returns counts and indices only."""
    near = near_cells(cfg, state0)
    sites = witness_sites(cfg, params, warm, near)
    rep = {"ok": False, "n_sites": len(sites), "runs": 0, "control_succeeded": 0}
    if not sites:
        rep["reason"] = "no_near_lab_site"
        return rep
    for si, site in enumerate(sites):
        for q in gated:
            for ph in WITNESS_PREHEATS:
                rep["runs"] += 1
                hot = witness_run(cfg, params, warm, site, r, q, ph, heat=True)
                if not hot["ok"]:
                    continue
                cold = witness_run(cfg, params, warm, site, r, q, ph, heat=False)
                rep["runs"] += 1
                if cold["ok"] or cold["fuel_seen"] or cold["fired"] > 0:
                    rep["control_succeeded"] += 1                 # this site is open without heat: try another
                    break
                rep.update(ok=True, site=si, reaction=int(q), preheat=int(ph), ticks=hot["ticks"],
                           heat_actions=hot["heat_actions"], credited=hot["credited"],
                           control={k: cold[k] for k in ("ok", "fuel_seen", "fired", "credited")})
                return rep
    rep["reason"] = "control_also_succeeds" if rep["control_succeeded"] else "not_opened"
    return rep


# ---------------------------------------------------------------- the property and admission
def program_dependent(cfg, params, state0, r: int, gated: list) -> dict:
    """D1 and D2 for the program currently in params (used for the truth and for shuffled alternatives)."""
    amb = ambient(cfg, params, state0, r)
    rep = {"d1_closed": amb["closed"], "spontaneous": amb["spontaneous"], "open_frac": amb["open_frac"]}
    if not amb["closed"]:
        rep["ok"] = False
        rep["reason"] = "l2_spontaneous_fuel" if amb["spontaneous"] else "l2_gate_open_without_acting"
        return rep
    w = witness(cfg, params, state0, amb["warm"], r, gated)
    rep["witness"] = w
    rep["ok"] = bool(w["ok"])
    if not w["ok"]:
        rep["reason"] = "l2_gate_not_openable" if w.get("reason") != "control_also_succeeds" else \
            "l2_control_succeeds"
    return rep


def l2_property(cfg, params, state0, r: int | None = None) -> dict:
    """The L2 property of a world (S1, S2, D1, D2) for target r (default: the N13 target). {"ok", "reason", ...}."""
    tl = identify.targets(cfg, params)
    if r is None:
        if not tl:
            return {"ok": False, "reason": "no_conditioned_reaction"}
        r = tl[0]
    ch = chemistry(cfg, params, state0, r)
    rep = {"target": int(r), "chemistry": {k: (len(v) if isinstance(v, list) else v) for k, v in ch.items()}}
    if not ch["s1_no_ungated_opportunity"]:
        rep.update(ok=False, reason="l2_ungated_opportunity")
        return rep
    if not ch["s2_gated_opportunity"]:
        rep.update(ok=False, reason="l2_no_gated_opportunity")
        return rep
    pd = program_dependent(cfg, params, state0, r, ch["gated"])
    rep["program"] = pd
    rep["ok"] = bool(pd["ok"])
    if not pd["ok"]:
        rep["reason"] = pd["reason"]
    return rep


SPLITS = ("train", "SAME", "NOVEL-PARAM")


def held_out_region(cfg):
    """D6-78: the held-out NOVEL-PARAM test region of a NOVEL-PARAM TRAINING configuration (shape part A + exact
    part A: the layout of gen.mechsplit.split_pair(cfg, "NOVEL-PARAM", ...) and of evalx.l2.sealed.split_configs):
    its MechSplit constraints with the exact-level part flipped. None when the configuration has no exact-level
    constraint (unsplit configurations)."""
    import dataclasses as _dc
    ms = tuple(cfg.m4.mech_split)
    if not any(m.level == "exact" for m in ms):
        return None
    return tuple(_dc.replace(m, part="B" if m.part == "A" else "A") if m.level == "exact" else m for m in ms)


def shuffle_rule(cfg, split: str) -> dict:
    """D6-78 shuffle readiness of a pool, {"held_out", "require_shuffle"}: "train" and "SAME" (identical selection)
    require readiness, with candidates rejected only if they lie in the held-out region (held_out_region(cfg));
    "NOVEL-PARAM" (cfg = the NOVEL-PARAM test configuration; never served shuffled) does not require it. On an
    unsplit configuration "train" / "SAME" keep the D6-72 rule (held_out None)."""
    if split == "NOVEL-PARAM":
        return {"held_out": None, "require_shuffle": False}
    if split in ("train", "SAME"):
        return {"held_out": held_out_region(cfg), "require_shuffle": True}
    raise ValueError(f"split must be one of {SPLITS}")


def admit_l2(cfg, params, state0, development: bool = False, held_out=None, require_shuffle: bool = True,
             split: str | None = None) -> dict:
    """L2 admission: the L2 property, shuffle readiness, then the base family admission (gen.admit, N13 gate on the
    same target) with one reading of check (c) "nondegenerate" (NONDEGENERATE_L2_READING): an L2 world is quiet
    without agents by design (D1: the target never fires; its fuel reaction cannot fire without fuel), so (c)'s
    "some reaction fires spontaneously" is also met by the target reaction shown live by D2 (it fires in a loaded,
    heated cell), as the CD reading already counts structure-gated live reactions; heat must still vary in space and
    time. When that reading is what admits a world, the N13 gate (which gen.admit skips after a failed check) is run
    here, unchanged. {"admitted", "reasons", "l2", "shuffle", "base"}.

    D6-78 (design "novel-param"): ``held_out`` = the held-out region's MechSplits, passed to shuffle_candidates (the
    candidate split rule); ``require_shuffle`` False skips shuffle readiness (sealed NOVEL-PARAM sets, which are never
    served shuffled). ``split`` ("train", "SAME" or "NOVEL-PARAM"), when given, sets both from the configuration by
    ``shuffle_rule`` (what evalx.l2.sealed.mint passes per split). The defaults are the D6-72 behaviour."""
    if split is not None:
        held_out, require_shuffle = shuffle_rule(cfg, split)["held_out"], shuffle_rule(cfg, split)["require_shuffle"]
    from .. import admission
    from .shuffle import shuffle_candidates
    require_validated(cfg, development)
    out = {"admitted": False, "reasons": []}
    prop = l2_property(cfg, params, state0)
    out["l2"] = prop
    if not prop["ok"]:
        out["reasons"].append(prop["reason"])
        return out
    r = prop["target"]
    gated = chemistry(cfg, params, state0, r)["gated"]
    if require_shuffle:
        alts, srep = shuffle_candidates(cfg, params, state0, r, gated, held_out=held_out)
        out["shuffle"] = srep
        if len(alts) < SHUFFLE_K:
            out["reasons"].append("l2_shuffle_unready")
            return out
    else:
        alts, out["shuffle"] = [], {"required": False}
    base = admission.admit(cfg, params, state0)
    checks = dict(base["checks"])
    reading = False
    nd = base["details"].get("nondegenerate", {})
    if NONDEGENERATE_L2_READING and not checks.get("nondegenerate", True) and \
            nd.get("heat_spatially_varied") and nd.get("heat_changed_over_time") and prop["program"]["witness"]["ok"]:
        checks["nondegenerate"] = True
        reading = True
    ident = base["details"].get("identifiability")
    if reading and all(v for k, v in checks.items() if k != "identifiable") and cfg.m4.ident_k > 0:
        ident = identify.identifiable(cfg, params, state0)
        checks["identifiable"] = bool(ident["ok"])
    failed = [k for k, v in checks.items() if not v]
    out["base"] = {"admitted": not failed, "reasons": failed, "gen_admit_reasons": base["reasons"],
                   "nondegenerate_l2_reading": reading, "identifiability": ident}
    if failed:
        out["reasons"] += failed
        return out
    out["admitted"] = True
    out["shuffle_programs"] = alts[:SHUFFLE_K]          # evaluator-side arrays (callers keep them out of manifests)
    return out


def generate_admitted_l2(cfg, seed: int, max_tries: int = MAX_TRIES, development: bool = False, held_out=None,
                         require_shuffle: bool = True, split: str | None = None):
    """Walk seeds (gen.seed_walk) until an L2 world is admitted. Returns (params, state0, report, seed_used); the
    report counts rejections by first reason. Raises RuntimeError if none of max_tries seeds is admitted.
    ``held_out`` / ``require_shuffle`` / ``split``: the D6-78 shuffle-readiness rule (see admit_l2); the sealing
    authority (evalx.l2.sealed.mint, generator "crucible6.gen.l2:generate_admitted_l2") passes ``split`` per sealed
    split."""
    if split is not None:
        rule = shuffle_rule(cfg, split)
        held_out, require_shuffle = rule["held_out"], rule["require_shuffle"]
    from .. import admission, world
    require_validated(cfg, development)
    counts: dict = {}
    for i in range(int(max_tries)):
        s = admission.seed_walk(seed, i)
        try:
            params = world.generate(cfg, s)
            state0 = world.initial_state(cfg, params, s)
        except ValueError:
            counts["generation_error"] = counts.get("generation_error", 0) + 1
            continue
        rep = admit_l2(cfg, params, state0, development, held_out, require_shuffle)
        if rep["admitted"]:
            rep["tries"] = i + 1
            rep["rejection_counts"] = counts
            return params, state0, rep, s
        why = rep["reasons"][0] if rep["reasons"] else "unknown"
        counts[why] = counts.get(why, 0) + 1
        if why == "l2_shuffle_unready":                  # how close: candidates kept (for the SHUFFLE_K trade-off)
            key = f"l2_shuffle_unready_kept{rep['shuffle']['kept']}"
            counts[key] = counts.get(key, 0) + 1
    raise RuntimeError(f"no admitted L2 world in {max_tries} seeds from {seed}: {counts}")


def with_target_program(params, r: int, program) -> dict:
    """params with reaction r's condition replaced (identify.with_program)."""
    return identify.with_program(params, r, np.asarray(program, np.int32))


def config_summary(cfg) -> dict:
    """The design constants an L2 pool is built under (recorded in manifests)."""
    return {"overrides": dict(L2_OVERRIDES), "open_frac_max": OPEN_FRAC_MAX, "ambient_ticks": ambient_ticks(cfg),
            "witness_ticks": WITNESS_TICKS, "witness_preheats": list(WITNESS_PREHEATS), "witness_sets": WITNESS_SETS,
            "witness_extra_sites": WITNESS_EXTRA_SITES, "witness_heats_per_measure": WITNESS_HEATS_PER_MEASURE,
            "shuffle_k": SHUFFLE_K, "shuffle_draw": SHUFFLE_DRAW, "max_tries": MAX_TRIES,
            "nondegenerate_l2_reading": NONDEGENERATE_L2_READING,
            "cfg_json_sha256": hashlib.sha256(cfg.to_json().encode()).hexdigest()}


__all__ = ["L2_FAMILIES", "L2_OVERRIDES", "family_config_l2", "near_cells", "free_species", "cone_positive",
           "chemistry", "gated_reactions", "ambient", "witness", "witness_run", "l2_property", "admit_l2",
           "generate_admitted_l2", "with_target_program", "program_dependent", "config_summary"]
