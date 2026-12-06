"""Track D scripted scientist that INSCRIBEs c6claim/1 claims in-world by dictation (INTERFACE_CONTRACTS_v4 6.1,
6.6.1; 3.4-3.5 speech FIFO and INSCRIBE; ruling N17: this script is WS-N's, the claim-strip helper WS-F's).
Track D = privileged design (it reads params to choose material and site), honest action: after the designed
setup every change to the world is an action of the scientist (RELEASE, ATTACH, MOVE/TURN, utterances, INSCRIBE).

The scientist (agent slot 0) builds ONE bonded strip of n cells next to a walkway, then writes the claims one after
another into the strip's records, rewriting it per claim; the evaluator decodes the strip at the checkpoint after each
claim (6.2: "at registered checkpoints the evaluator replays the run ... and decodes every claim strip present"):

* material: a bondable species that cannot react on its own (no reaction whose reactants and catalyst are all that
  species), ``units`` per cell so two cells reach the bond threshold, below solid mass;
* site: n consecutive empty, non-ROCK, unlit (sun 0), non-source cells in a row or column, with a parallel walkway
  of passable, unlit, non-source cells; the strip's head is its first cell, its direction ``along``;
* setup (designed, recorded): agent 0 alive on the walkway's first cell facing the head, carrying n * units of the
  material, with the energy the plan needs; every other agent dead; nothing else is edited;
* build: RELEASE ``units`` into each cell from the walkway, ATTACH each cell to the previous one (strength 1);
* write: a record is L symbols = L / B speech frames; for record r the scientist utters its frames during a 32-tick
  window (B = 2 symbols per tick for L = 64), moving to the walkway cell in front of the record's cell meanwhile, and
  INSCRIBEs at the first tick after the window (that tick's utterance already belongs to the next record: the FIFO
  is updated after actions). Each claim fills the n records in order: its symbols, then 0 (blank) padding; records
  beyond the claim are written blank (erased). The claim's checkpoint is the state after its last INSCRIBE.

Records hold symbols 1..16 (nibbles) only if the world has S >= 16 (6.1). ``e9_config`` is the E9 world: M4-thermal
with S = 16, record_len 64 and an energy cap that covers the dictation (the hidden law is unchanged by these knobs).
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib
import math
from dataclasses import dataclass, field

import numpy as np

from ... import ref, schema
from ...gen import schema3, schema4
from ...gen.families4 import family_config
from ...gen.schema4 import M4Config
from ...ref.step2 import REL_OFF
from ...schema import DIRS, TERRAIN_ROCK
from .claim import words_to_symbols
from .sources import local_hash, fields_of

E9_ENERGY_CAP = 16384
STRIP_HELPER = "crucible6.artifacts.claims:strip_symbols"     # WS-F (N17): strip_symbols(cfg, state, head, along)


class ScriptError(RuntimeError):
    pass


def e9_config(**overrides):
    """The E9 scientist world: M4-thermal (N15) with S = 16 (c6claim/1 symbols, 6.1), record_len 64 (8 words per
    record) and an agent energy cap that covers dictating ten claims; claim_schema c6claim/1 (Track B declared)."""
    base = dict(n_symbols=16, agent_energy_cap=E9_ENERGY_CAP,
                m4=M4Config(ident_k=4, claim_schema="c6claim/1", record_len=64))
    base.update(overrides)
    return family_config("M4-thermal", **base)


# ---------------------------------------------------------------------------------------------- design
def strip_material(cfg, params) -> tuple[int, int] | None:
    """(species, units per cell): bondable, inert on its own, not solid; least mobile first, then fewest units."""
    aff = np.asarray(params["species_bond_aff"]).astype(int)
    thr = int(params["bond_threshold"])
    mass = np.asarray(params["species_mass"]).astype(int)
    mob = np.asarray(params["species_mobility"]).astype(int)
    reac = np.asarray(params["rx_reactants"]).astype(int)
    cat = np.asarray(params["rx_catalyst"]).astype(int)
    out = []
    for k in range(cfg.chemistry.n_species):
        if aff[k] <= 0:
            continue
        alone = any(set(np.flatnonzero(reac[r])) <= {k} and int(cat[r]) in (-1, k) for r in range(len(reac)))
        if alone:
            continue
        units = next((u for u in (1, 2, 3) if 2 * min(u, 3) * aff[k] >= thr), None)
        if units is None or units * mass[k] >= cfg.solid_mass:
            continue
        out.append((int(mob[k]), units, k))
    if not out:
        return None
    _, units, k = min(out)
    return k, units


@dataclass(frozen=True)
class Site:
    cells: tuple          # strip cells, head first
    walk: tuple           # walkway cells, walk[j] faces cells[j]
    along: int            # DIRS index from cells[j] to cells[j + 1]
    face: int             # DIRS index from walk[j] to cells[j]

    @property
    def head(self):
        return self.cells[0]


def find_site(cfg, params, state, n: int) -> Site | None:
    """The first site in scan order (rows before columns, top-left first, walkway below / right first)."""
    H, W = cfg.height, cfg.width
    terrain = np.asarray(state["cell_terrain"])
    matter = np.asarray(state["cell_matter"])
    mass = matter.astype(np.int64) @ np.asarray(params["species_mass"]).astype(np.int64)
    sun = np.asarray(params["sun"])
    sources = {(int(y), int(x)) for y, x in zip(np.asarray(params["src_y"]), np.asarray(params["src_x"]))}

    def ok_strip(c):
        y, x = c
        return (0 <= y < H and 0 <= x < W and terrain[y, x] != TERRAIN_ROCK and not matter[y, x].any()
                and sun[y, x] == 0 and c not in sources)

    def ok_walk(c):
        y, x = c
        return (0 <= y < H and 0 <= x < W and terrain[y, x] != TERRAIN_ROCK and mass[y, x] < cfg.solid_mass
                and sun[y, x] == 0 and c not in sources)

    for along in (1, 2):                                       # east (rows), south (columns)
        sides = (2, 0) if along == 1 else (1, 3)               # walkway below/above, or right/left
        for y in range(H):
            for x in range(W):
                cells = tuple((y + j * DIRS[along][0], x + j * DIRS[along][1]) for j in range(n))
                if not all(ok_strip(c) for c in cells):
                    continue
                for side in sides:
                    walk = tuple((c[0] + DIRS[side][0], c[1] + DIRS[side][1]) for c in cells)
                    if all(ok_walk(c) for c in walk) and not set(walk) & set(cells):
                        return Site(cells, walk, along, (side + 2) % 4)
    return None


def records_of(symbols: list, n_cells: int, L: int) -> list:
    """The claim's symbols over n_cells records of L symbols, 0-padded (a claim must fit)."""
    if len(symbols) > n_cells * L:
        raise ScriptError(f"claim of {len(symbols)} symbols does not fit {n_cells} records of {L}")
    flat = list(symbols) + [0] * (n_cells * L - len(symbols))
    return [flat[j * L:(j + 1) * L] for j in range(n_cells)]


# ---------------------------------------------------------------------------------------------- the plan
@dataclass
class Plan:
    site: Site
    species: int
    units: int
    ticks: list = field(default_factory=list)          # (action id, frame tuple, check) per tick
    checkpoints: list = field(default_factory=list)    # (label, tick index after which the claim is complete)
    records: dict = field(default_factory=dict)        # label -> list of records
    energy: int = 0


def _turns(cur: int, want: int) -> list:
    if cur == want:
        return []
    if (want - cur) % 4 == 1:
        return [schema.A_TURN_R]
    if (want - cur) % 4 == 3:
        return [schema.A_TURN_L]
    return [schema.A_TURN_R, schema.A_TURN_R]


def make_plan(cfg, params, site: Site, species: int, units: int, claims: dict) -> Plan:
    """Open-loop tick plan (actions + utterance frames) with per-tick checks; claims: label -> c6claim/1 words."""
    L, B = schema4.record_len(cfg), schema4.speech_bandwidth(cfg)
    frames_per_record = L // B
    if L % B or schema3.bandwidth(cfg) != B:
        raise ScriptError("the inscription script needs the parallel speech channel with B dividing L")
    if cfg.n_symbols < 16:
        raise ScriptError(f"c6claim/1 symbols need S >= 16 (6.1); this world has S = {cfg.n_symbols}")
    n = len(site.cells)
    plan = Plan(site, species, units)
    silent = (0,) * B
    t = plan.ticks
    pos, d = 0, site.face                                       # walkway index, heading
    a_rel = schema.a_release(cfg, species)
    back = next(r for r in range(3) if (site.face + REL_OFF[r]) % 4 == (site.along + 2) % 4)

    def go(j):
        nonlocal pos, d
        acts = []
        if j != pos:
            step_dir = site.along if j > pos else (site.along + 2) % 4
            acts += _turns(d, step_dir)
            d = step_dir
            acts += [schema.A_MOVE] * abs(j - pos)
            pos = j
        acts += _turns(d, site.face)
        d = site.face
        return acts

    # build
    for j in range(n):
        for a in go(j):
            t.append((a, silent, ("pos",)))
        for _ in range(units):
            t.append((a_rel, silent, ("ok",)))
        if j > 0:
            t.append((schema.a_attach(cfg, back), silent, ("ok",)))
    # write
    pending = None                                             # INSCRIBE due at the next tick
    for label, words in claims.items():
        recs = records_of(words_to_symbols(words), n, L)
        plan.records[label] = recs
        for j, rec in enumerate(recs):
            frames = [tuple(rec[k * B:(k + 1) * B]) for k in range(frames_per_record)]
            acts = ([schema4.a_inscribe(cfg)] if pending else []) + go(j)
            if len(acts) > frames_per_record:
                raise ScriptError("navigation does not fit one record window")
            acts += [schema.A_WAIT] * (frames_per_record - len(acts))
            for k, (a, fr) in enumerate(zip(acts, frames)):
                chk = ("inscribe", pending) if (k == 0 and pending) else ("pos",)
                t.append((a, fr, chk))
            pending = (label, j)
            if j == n - 1:
                plan.checkpoints.append((label, len(t) + 1))   # after the INSCRIBE at tick len(t)
    t.append((schema4.a_inscribe(cfg), silent, ("inscribe", pending)))
    plan.energy = plan_energy(cfg, params, plan)
    return plan


def plan_energy(cfg, params, plan: Plan) -> int:
    """Energy the plan spends (basal, action costs, utterances, INSCRIBE per symbol, bond energy) + 10%."""
    tot = 0
    rec_iter = [rec for recs in plan.records.values() for rec in recs]
    k = 0
    for a, fr, chk in plan.ticks:
        tot += cfg.basal_cost + int(schema4.action_cost(cfg, a))
        tot += cfg.m3.utter_cost * sum(1 for s in fr if s)
        if chk[0] == "inscribe":
            tot += cfg.m4.inscribe_cost * sum(1 for s in rec_iter[k] if s)
            k += 1
        if schema4.decode(cfg, a)[0] == "ATTACH":
            tot += cfg.m2.bond_energy
    return int(math.ceil(tot * 1.1)) + 64


def setup_state(cfg, params, state, plan: Plan) -> dict:
    """The designed setup (recorded): scientist alive at walk[0] facing the head, carrying the strip's material, with
    the plan's energy; every other agent dead with nothing carried."""
    if plan.energy > cfg.agent_energy_cap:
        raise ScriptError(f"the plan needs {plan.energy} energy > cap {cfg.agent_energy_cap}")
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    A, n = cfg.n_agents, len(plan.site.cells)
    s["agent_alive"][:] = 0
    s["agent_energy"][:] = 0
    s["agent_carry"][:] = 0
    s["agent_alive"][0] = 1
    s["agent_pos"][0] = plan.site.walk[0]
    s["agent_dir"][0] = plan.site.face
    s["agent_energy"][0] = plan.energy
    s["agent_carry"][0, plan.species] = n * plan.units
    if int(s["agent_carry"][0].sum()) > cfg.carry_cap:
        raise ScriptError("the strip material exceeds the carry capacity")
    if "agent_speech" in s:
        s["agent_speech"][:] = 0
    for k in range(1, A):
        s["agent_pos"][k] = s["agent_pos"][0]                  # dead agents do not occupy cells
    return s


def state_hash(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        a = np.ascontiguousarray(np.asarray(state[k]))
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def run_plan(cfg, params, state0, plan: Plan, keep_states: bool = False) -> dict:
    """Execute the plan on the reference transition, checking every tick (raises ScriptError on a deviation).
    Returns the trace (actions, utterances), per-tick state hashes, per-tick local hashes of the whole grid (the
    scientist's trajectory), the checkpoint states and optionally every state."""
    A, B = cfg.n_agents, schema4.speech_bandwidth(cfg)
    nb = 3 + cfg.chemistry.n_species
    s = state0
    acts, utts, hashes, traj = [], [], [state_hash(s)], [_grid_hashes(cfg, s, nb)]
    states = [s] if keep_states else None
    cps = dict((tick, lab) for lab, tick in plan.checkpoints)
    out_cp = {}
    for t, (a, fr, chk) in enumerate(plan.ticks):
        act = np.zeros(A, np.int32)
        act[0] = a
        utt = np.zeros((A, B), np.int32)
        utt[0] = fr
        s1, ev = ref.step(cfg, params, s, act, utter=utt)
        if int(s1["agent_alive"][0]) != 1:
            raise ScriptError(f"tick {t}: the scientist died")
        if chk[0] in ("ok", "inscribe") and int(ev["ok"][0]) != 1:
            raise ScriptError(f"tick {t}: action {schema4.decode(cfg, a)} failed")
        if chk[0] == "inscribe":
            lab, j = chk[1]
            want = plan.records[lab][j]
            cell = plan.site.cells[j]
            got = [int(v) for v in np.asarray(s1["cell_record"])[cell]]
            if got != list(want):
                raise ScriptError(f"tick {t}: record {lab}/{j} at {cell} is {got[:8]}..., wanted {want[:8]}...")
        acts.append(act)
        utts.append(utt)
        s = s1
        hashes.append(state_hash(s))
        traj.append(_grid_hashes(cfg, s, nb))
        if keep_states:
            states.append(s)
        if t + 1 in cps:
            out_cp[cps[t + 1]] = (t + 1, s)
    return {"actions": np.stack(acts), "utter": np.stack(utts), "state_hashes": hashes, "trajectory": traj,
            "checkpoints": out_cp, "final": s, "states": states}


def _grid_hashes(cfg, state, nb) -> set:
    f = fields_of(cfg, state)
    return {local_hash(f, y, x, nb) for y in range(cfg.height) for x in range(cfg.width)}


def replay(cfg, params, state0, actions, utter) -> list:
    """Evaluator side: re-run the recorded trace from the setup state; per-tick state hashes and states."""
    s, out, states = state0, [state_hash(state0)], [state0]
    for a, u in zip(actions, utter):
        s, _ = ref.step(cfg, params, s, np.asarray(a, np.int32), utter=np.asarray(u, np.int32))
        out.append(state_hash(s))
        states.append(s)
    return out, states


# ---------------------------------------------------------------------------------------------- strip decoding
def reference_strip_symbols(cfg, state, head, along: int) -> list:
    """N's reference reader (pilots and tests only; E9 evidence uses WS-F's helper): records of head, head + along,
    ... while the cell holds matter and (after the head) is bonded to the previous cell; concatenated; cut at the
    first blank (0) symbol."""
    rec = np.asarray(state["cell_record"])
    matter = np.asarray(state["cell_matter"])
    bond = np.asarray(state["cell_bond"])
    H, W = rec.shape[:2]
    out, prev = [], None
    y, x = head
    while 0 <= y < H and 0 <= x < W and matter[y, x].any():
        if prev is not None and _bond(bond, prev, (y, x)) < 1:
            break
        out += [int(v) for v in rec[y, x]]
        prev = (y, x)
        y, x = y + DIRS[along][0], x + DIRS[along][1]
    if 0 in out:
        out = out[:out.index(0)]
    return out


def _bond(bond, a, b) -> int:
    (ay, ax), (by, bx) = a, b
    if by == ay and bx == ax + 1:
        return int(bond[ay, ax, 0])
    if by == ay and bx == ax - 1:
        return int(bond[by, bx, 0])
    if bx == ax and by == ay + 1:
        return int(bond[ay, ax, 1])
    if bx == ax and by == ay - 1:
        return int(bond[by, bx, 1])
    raise ValueError((a, b))


def load_strip_helper():
    """WS-F's claim-strip helper (N17) if it is on this tree, else None."""
    mod, name = STRIP_HELPER.split(":")
    try:
        return getattr(importlib.import_module(mod), name)
    except (ImportError, AttributeError):
        return None


__all__ = ["e9_config", "strip_material", "find_site", "Site", "Plan", "make_plan", "setup_state", "run_plan",
           "replay", "state_hash", "reference_strip_symbols", "load_strip_helper", "records_of", "ScriptError",
           "STRIP_HELPER", "E9_ENERGY_CAP", "plan_energy"]
