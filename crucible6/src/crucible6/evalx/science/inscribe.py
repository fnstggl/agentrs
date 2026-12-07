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
* site safety (E9/v3, after the E9/v2 world-7 failure: matter fed by a nearby source made a walkway cell solid and
  a MOVE failed): no source within SOURCE_CLEARANCE of the strip or walkway, and the designer's forward run of the
  world without agents keeps walkway mass below half the solid mass and the strip cells empty (``choose_site``);
* setup (designed, recorded): agent 0 alive on the walkway's first cell facing the head, carrying n * units of the
  material, with the energy the plan needs; every other agent dead; nothing else is edited;
* closed loop (E9/v3): the scientist checks its position before every INSCRIBE, GRASPs matter out of a walkway cell
  that became solid, verifies every record after INSCRIBE and re-dictates it (up to MAX_RETRIES), and verifies the
  whole strip before each checkpoint;
* build: RELEASE ``units`` into each cell from the walkway, ATTACH each cell to the previous one (strength 1);
* write: a record is L symbols = L / B speech frames; for record r the scientist utters its frames during an
  L / B-tick window (32 ticks for L = 64, B = 2), moving to the walkway cell in front of the record's cell meanwhile,
  and INSCRIBEs at the next tick (silent). Each claim fills the n records in order: its symbols, then 0 (blank)
  padding; records beyond the claim are written blank (erased). The claim's checkpoint is the state after its
  strip has been verified.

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


SOURCE_CLEARANCE = 2      # E9/v3: no source within Chebyshev distance 2 of a strip or walkway cell
WALK_MASS_FRACTION = 0.5  # E9/v3: in the designer's forward run, walkway mass stays below half the solid mass


def find_site(cfg, params, state, n: int, exclude=()) -> Site | None:
    """The first site in scan order (rows before columns, top-left first, walkway below / right first) with no source
    within SOURCE_CLEARANCE of its cells; ``exclude``: sites already rejected."""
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
                        site = Site(cells, walk, along, (side + 2) % 4)
                        near = any(max(abs(a - sy), abs(b - sx)) <= SOURCE_CLEARANCE
                                   for (a, b) in cells + walk for (sy, sx) in sources)
                        if not near and site not in exclude:
                            return site
    return None


def site_safe(cfg, params, state, site: Site, ticks: int) -> dict:
    """Designer-side forward check (privileged design, the scientist's own world without agents): over ``ticks`` ticks
    every walkway cell stays below WALK_MASS_FRACTION of the solid mass and no matter enters a strip cell."""
    from .sources import remove_agents, wait_step
    mass = np.asarray(params["species_mass"]).astype(np.int64)
    s = remove_agents(state)
    worst_walk, strip_matter = 0, 0
    for _ in range(int(ticks)):
        s, _ = wait_step(cfg, params, s)
        m = np.asarray(s["cell_matter"]).astype(np.int64)
        worst_walk = max(worst_walk, max(int(m[c] @ mass) for c in site.walk))
        strip_matter = max(strip_matter, max(int(m[c].sum()) for c in site.cells))
    ok = worst_walk < WALK_MASS_FRACTION * cfg.solid_mass and strip_matter == 0
    return {"ok": bool(ok), "ticks": int(ticks), "max_walk_mass": worst_walk, "max_strip_units": strip_matter}


def choose_site(cfg, params, state, n: int, ticks: int, max_candidates: int = 8) -> tuple:
    """(site or None, checks): candidates in find_site order, the first that passes ``site_safe``."""
    tried, checks = [], []
    for _ in range(max_candidates):
        site = find_site(cfg, params, state, n, exclude=tuple(tried))
        if site is None:
            break
        chk = site_safe(cfg, params, state, site, ticks)
        checks.append({"head": list(site.head), "along": site.along, **chk})
        if chk["ok"]:
            return site, checks
        tried.append(site)
    return None, checks


def expected_ticks(n_cells: int, n_claims: int, units: int, L: int, B: int) -> int:
    """Nominal length of a scientist run (build + one window per record)."""
    return n_cells * (units + 6) + n_claims * n_cells * (L // B + 1)


def records_of(symbols: list, n_cells: int, L: int) -> list:
    """The claim's symbols over n_cells records of L symbols, 0-padded (a claim must fit)."""
    if len(symbols) > n_cells * L:
        raise ScriptError(f"claim of {len(symbols)} symbols does not fit {n_cells} records of {L}")
    flat = list(symbols) + [0] * (n_cells * L - len(symbols))
    return [flat[j * L:(j + 1) * L] for j in range(n_cells)]


# ---------------------------------------------------------------------------------------------- the plan
MAX_RETRIES = 3           # re-dictations of one record before the scientist gives up (E9/v3)
ENERGY_MARGIN = 1.3       # energy for retries, clearing and navigation beyond the nominal schedule


@dataclass
class Plan:
    site: Site
    species: int
    units: int
    records: dict = field(default_factory=dict)        # label -> list of records (claim symbols, 0-padded)
    checkpoints: list = field(default_factory=list)    # (label, state index after its verified checkpoint); filled
    energy: int = 0                                    # by run_plan (the run is closed-loop)
    events: list = field(default_factory=list)         # retries, clearings, failed moves (filled by run_plan)


def _turn(cur: int, want: int):
    if cur == want:
        return None
    return schema.A_TURN_R if (want - cur) % 4 in (1, 2) else schema.A_TURN_L


def make_plan(cfg, params, site: Site, species: int, units: int, claims: dict) -> Plan:
    """Records per claim and the energy budget. claims: label -> c6claim/1 words, in inscription order."""
    L, B = schema4.record_len(cfg), schema4.speech_bandwidth(cfg)
    if L % B or schema3.bandwidth(cfg) != B:
        raise ScriptError("the inscription script needs the parallel speech channel with B dividing L")
    if cfg.n_symbols < 16:
        raise ScriptError(f"c6claim/1 symbols need S >= 16 (6.1); this world has S = {cfg.n_symbols}")
    plan = Plan(site, species, units)
    n = len(site.cells)
    for label, words in claims.items():
        plan.records[label] = records_of(words_to_symbols(words), n, L)
    plan.energy = plan_energy(cfg, params, plan)
    return plan


def plan_energy(cfg, params, plan: Plan) -> int:
    """Nominal energy (basal per tick, actions, utterances, INSCRIBE per symbol, bonds) times ENERGY_MARGIN."""
    L, B = schema4.record_len(cfg), schema4.speech_bandwidth(cfg)
    n = len(plan.site.cells)
    recs = [r for rs in plan.records.values() for r in rs]
    window = L // B + 1
    ticks = n * (plan.units + 6) + len(recs) * window
    sym = sum(1 for r in recs for v in r if v)
    tot = ticks * cfg.basal_cost + sym * cfg.m3.utter_cost + sym * cfg.m4.inscribe_cost
    tot += len(recs) * int(schema4.action_cost(cfg, schema4.a_inscribe(cfg)))
    tot += n * (plan.units + 1) * 2 + (n - 1) * cfg.m2.bond_energy + len(recs) * 12 * cfg.move_cost
    return int(math.ceil(tot * ENERGY_MARGIN)) + 256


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


class _Run:
    """Closed-loop execution (E9/v3): the scientist perceives its own position, heading and the cells in front of it
    (privileged design, honest action) and checks every effect. Utterances follow a fixed schedule per record: L / B
    frames, then the INSCRIBE tick (silent); after each INSCRIBE the record is verified and re-dictated on failure."""

    def __init__(self, cfg, params, state0, plan: Plan, keep_states: bool):
        self.cfg, self.params, self.plan = cfg, params, plan
        self.A, self.B = cfg.n_agents, schema4.speech_bandwidth(cfg)
        self.nb = 3 + cfg.chemistry.n_species
        self.mass = np.asarray(params["species_mass"]).astype(np.int64)
        self.s = state0
        self.acts, self.utts, self.hashes = [], [], [state_hash(state0)]
        self.traj = [_grid_hashes(cfg, state0, self.nb)]
        self.states = [state0] if keep_states else None

    def tick(self, a: int, frame=None) -> dict:
        act = np.zeros(self.A, np.int32)
        act[0] = a
        utt = np.zeros((self.A, self.B), np.int32)
        if frame is not None:
            utt[0] = frame
        s1, ev = ref.step(self.cfg, self.params, self.s, act, utter=utt)
        if int(s1["agent_alive"][0]) != 1:
            raise ScriptError(f"tick {len(self.acts)}: the scientist died")
        if frame is not None and any(frame) and tuple(int(v) for v in s1["agent_utter"][0]) != tuple(frame):
            raise ScriptError(f"tick {len(self.acts)}: utterance lost (energy {int(s1['agent_energy'][0])})")
        self.acts.append(act)
        self.utts.append(utt)
        self.s = s1
        self.hashes.append(state_hash(s1))
        self.traj.append(_grid_hashes(self.cfg, s1, self.nb))
        if self.states is not None:
            self.states.append(s1)
        return ev

    # ------------------------------------------------------------------ perception
    def pos(self):
        return tuple(int(v) for v in self.s["agent_pos"][0]), int(self.s["agent_dir"][0])

    def solid(self, c) -> bool:
        return int(np.asarray(self.s["cell_matter"])[c] @ self.mass) >= self.cfg.solid_mass

    def nav_action(self, j: int):
        """Next action towards walk[j] facing the strip (None when there): turn, MOVE along the walkway, or GRASP
        from a walkway cell that matter has made solid (the cell is then passable again)."""
        site = self.plan.site
        (y, x), d = self.pos()
        if (y, x) == site.walk[j]:
            return _turn(d, site.face)
        if (y, x) not in site.walk:
            raise ScriptError(f"tick {len(self.acts)}: the scientist left the walkway at {(y, x)}")
        cur = site.walk.index((y, x))
        step = site.along if j > cur else (site.along + 2) % 4
        nxt = site.walk[cur + (1 if j > cur else -1)]
        if self.solid(nxt) and int(self.s["agent_carry"][0].sum()) >= self.cfg.carry_cap:
            return self.dump_action((y, x), d)
        t = _turn(d, step)
        if t is not None:
            return t
        if self.solid(nxt):
            m = np.asarray(self.s["cell_matter"])[nxt]
            k = int(np.argmax(m * self.mass))
            self.plan.events.append({"tick": len(self.acts), "event": "clear", "cell": nxt, "species": k})
            return schema.a_grasp(self.cfg, k)
        return schema.A_MOVE

    def dump_action(self, here, d):
        """Carry full while clearing: RELEASE carried matter into the cell on the far side of the walkway (away
        from the strip), turning to it first."""
        away = (self.plan.site.face + 2) % 4
        c = (here[0] + DIRS[away][0], here[1] + DIRS[away][1])
        H, W = self.cfg.height, self.cfg.width
        if not (0 <= c[0] < H and 0 <= c[1] < W) or int(self.s["cell_terrain"][c]) == TERRAIN_ROCK:
            raise ScriptError(f"tick {len(self.acts)}: a walkway cell is solid, the carry is full and {c} cannot "
                              f"take the matter")
        carry = np.asarray(self.s["agent_carry"][0]).astype(np.int64).copy()
        carry[self.plan.species] = 0                         # never the strip material
        if carry.sum() == 0:
            raise ScriptError(f"tick {len(self.acts)}: a walkway cell is solid and the carry is full of strip material")
        t = _turn(d, away)
        if t is not None:
            return t
        k = int(np.argmax(carry))
        self.plan.events.append({"tick": len(self.acts), "event": "dump", "cell": c, "species": k})
        return schema.a_release(self.cfg, k)

    def go(self, j: int, frames=None, budget: int = 10_000):
        """Navigate to walk[j] facing the strip, consuming ``frames`` (utterances) one per tick if given."""
        k = 0
        while True:
            a = self.nav_action(j)
            if a is None:
                return k
            if k >= budget:
                return k
            ev = self.tick(a, None if frames is None else frames[k])
            if a == schema.A_MOVE and int(ev["ok"][0]) != 1:
                self.plan.events.append({"tick": len(self.acts) - 1, "event": "move failed", "at": self.pos()[0]})
            k += 1

    def record_ok(self, j: int, rec) -> bool:
        return [int(v) for v in np.asarray(self.s["cell_record"])[self.plan.site.cells[j]]] == list(rec)


def run_plan(cfg, params, state0, plan: Plan, keep_states: bool = False) -> dict:
    """Build the strip, then dictate and INSCRIBE every claim, verifying each record and the whole strip before each
    checkpoint (raises ScriptError when a record cannot be written after MAX_RETRIES re-dictations). Returns the trace
    (actions, utterances), per-tick state hashes, per-tick local hashes of the grid (the scientist's trajectory), the
    checkpoint states (label -> (state index, state)) and optionally every state."""
    site = plan.site
    run = _Run(cfg, params, state0, plan, keep_states)
    L, B = schema4.record_len(cfg), schema4.speech_bandwidth(cfg)
    F = L // B
    plan.checkpoints, plan.events = [], []
    # build: RELEASE the material into each cell, ATTACH it to the previous one
    back = next(r for r in range(3) if (site.face + REL_OFF[r]) % 4 == (site.along + 2) % 4)
    for j in range(len(site.cells)):
        run.go(j)
        for _ in range(plan.units):
            if int(run.tick(schema.a_release(cfg, plan.species))["ok"][0]) != 1:
                raise ScriptError(f"tick {len(run.acts) - 1}: RELEASE into {site.cells[j]} failed")
        if j > 0 and int(run.tick(schema.a_attach(cfg, back))["ok"][0]) != 1:
            raise ScriptError(f"tick {len(run.acts) - 1}: ATTACH {site.cells[j - 1]}-{site.cells[j]} failed")
    out_cp = {}

    def write(label, j, rec):
        frames = [tuple(rec[k * B:(k + 1) * B]) for k in range(F)]
        for attempt in range(MAX_RETRIES + 1):
            used = run.go(j, frames, budget=F)                 # navigate while dictating
            for k in range(used, F):
                run.tick(schema.A_WAIT, frames[k])
            here = run.pos() == (site.walk[j], site.face)
            ev = run.tick(schema4.a_inscribe(cfg) if here else schema.A_WAIT)
            if here and int(ev["ok"][0]) == 1 and run.record_ok(j, rec):
                return
            plan.events.append({"tick": len(run.acts) - 1, "event": "re-dictate", "record": [label, j],
                                "in_position": here})
        raise ScriptError(f"record {label}/{j} at {site.cells[j]} not written after {MAX_RETRIES} re-dictations")

    for label, recs in plan.records.items():
        for j, rec in enumerate(recs):
            write(label, j, rec)
        for _ in range(MAX_RETRIES + 1):                       # verify the whole strip before the checkpoint
            bad = [j for j, rec in enumerate(recs) if not run.record_ok(j, rec)]
            if not bad:
                break
            plan.events.append({"tick": len(run.acts), "event": "strip changed", "records": [label, bad]})
            for j in bad:
                write(label, j, recs[j])
        else:
            raise ScriptError(f"the strip does not hold {label} at its checkpoint")
        t = len(run.acts)
        plan.checkpoints.append((label, t))
        out_cp[label] = (t, run.s)
    return {"actions": np.stack(run.acts), "utter": np.stack(run.utts), "state_hashes": run.hashes,
            "trajectory": run.traj, "checkpoints": out_cp, "final": run.s, "states": run.states,
            "events": list(plan.events)}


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


__all__ = ["e9_config", "strip_material", "find_site", "site_safe", "choose_site", "expected_ticks", "Site", "Plan",
           "make_plan", "setup_state", "run_plan", "MAX_RETRIES", "SOURCE_CLEARANCE", "WALK_MASS_FRACTION",
           "replay", "state_hash", "reference_strip_symbols", "load_strip_helper", "records_of", "ScriptError",
           "STRIP_HELPER", "E9_ENERGY_CAP", "plan_energy"]
