"""Shared machinery of the discovery world families (WS-FAM; DISCOVERY_DIRECTIVE Part III 13-14).

Everything here is GENERATOR / EVALUATOR side. A discovery world is an ordinary world of the existing physics (the
reference and jaxb simulators are unchanged): terrain from ``gen.terrain``, species (atom compositions, chemical
potentials, masses, conductances, mobilities) from ``gen.chemistry``, reactions picked from the atom-conserving
candidate set ``gen.chemistry.enumerate_candidates`` of those species, agent placement from ``gen.initial_state``.
What a family adds is a SELECTION over those primitives: which candidate reactions become the world's laws (with
which activation / catalyst), and where deposits of which species lie. The selected law set is the world's hidden
mechanism; it is described by an evaluator-side record (``DiscWorld.record``) and is never part of an observation.

Draw phases: the families draw with ``gen.draws.Draws(seed, STREAM_GEN, phase)`` on phases 40-47, disjoint from the
generator's phases 1-25, so they never shift a number ``gen.generate`` would draw for the same seed.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from ... import rng, schema
from ...config import ChemistryBudget, WorldConfig
from ...schema import TERRAIN_ROCK
from ..chemistry import draw_atoms, draw_compositions, enumerate_candidates, species_properties, to_counts
from ..draws import Draws, counter_base
from ..terrain import TERRAIN_COND, make_terrain

RECORD_SCHEMA = "crucible6/disc-mechanism/v1"

# draw phases of the discovery families (gen phases are 1-25)
PH_MECH = 40          # mechanism choice (reaction, roles, activation)
PH_DEPOSITS = 41      # deposit planting
PH_WALK = 42          # seed walk
PH_CHAIN = 43         # family C chain construction
PH_B = 44             # family B extra variables
PH_ALT = 45           # evaluator-side alternatives (identifiability)
PH_PLAN = 46          # deposit plan (counts, amounts, distractors)
PH_D = 48             # family D mechanism / artifact choice
PH_D_LAYOUT = 49      # family D deposit layout
PH_E = 50             # family E composite choice
PH_F = 51             # family F chain choice
PH_DEF_ALT = 52       # families D-F evaluator-side alternatives (identifiability)

INERT_ACTIVATION = 1 << 20   # a reaction with this activation never fires in a cell (heat cannot reach it)

SPLITS = ("train", "val", "test-same", "test-novel")
REGION_OF_SPLIT = {"train": "A", "val": "A", "test-same": "A", "test-novel": "B"}
PUBLIC_SALT_ID = "public:disc:v1"


class GenerationReject(Exception):
    """A seed does not yield a world of the requested family (the seed walk moves on)."""


# ---------------------------------------------------------------- configuration
PROFILES = ("v1", "v1r3", "v1k10r4", "v2", "v2k10r3")


def disc_config(profile: str = "v1", **overrides) -> WorldConfig:
    """The world configuration of the discovery families.

    profile "v1": a v1 world (the L1 / L4 observation and action layout: view 7, K = 6 species, 4 symbols, 22 action
    ids) on a 12 x 12 map with 2 agents, no sunlight and no renewable sources (the ambient heat is what agents make),
    no generated deposits (the family plants them) and up to 2 reactions. These are generator knobs; the physics is
    the unchanged v1 transition.

    profile "v1r3" (families E, F): "v1" with up to 3 reactions (the chemistry budget is a generator knob; the
    observation and action layout are identical to "v1").

    profile "v2" (family D construction types): "v1" plus the contract v2 layers at their defaults
    (``M2Config()``: bonds, PUSH, excitation, marks, contact conduction, L15 law conditions): the v2-default
    observation and action layout (36 action ids; INTERFACE_CONTRACTS_v2, docs/ACTION_SPACES.md 2.2).

    profiles "v1k10r4" / "v2k10r3" (family F invention types with a pre-empting law, lead ruling (c) of R1 round 2):
    "v1" / "v2" with K = 10 species (the evalx ood_chem chemistry budget; observation grid 21 / 29 channels, 30 / 44
    action ids) and up to 4 / 3 reactions. With K = 6 no seed offers a second decomposition of X together with the
    other roles (0 of 600 seeds measured), so the pre-emption needs the larger species set."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r} (built: {PROFILES})")
    base = dict(height=12, width=12, n_agents=2, view=7, n_symbols=4,
                chemistry=ChemistryBudget(n_reactions={"v1r3": 3, "v1k10r4": 4, "v2k10r3": 3}.get(profile, 2),
                                          n_species=10 if "k10" in profile else 6),
                rock_fraction=0.12,
                deposit_fraction=0.0, n_sources=0, sun_fraction=0.0, sun_max=0, horizon=256)
    if profile in ("v2", "v2k10r3"):
        from ...config import M2Config
        base["m2"] = M2Config()
    base.update(overrides)
    return WorldConfig(**base)


# ---------------------------------------------------------------- seeds
def dev_seeds(family: str, n: int, split: str = "train", tag: str = "dev/v1", start: int = 0) -> list[int]:
    """Development world seeds of a family and split (never sealed): sha256('crucible6/disc/<tag>/<family>/<split>/
    <i>')[:4] little-endian with the top bit clear. Different splits draw from different hash inputs, so their seed
    sets are disjoint with overwhelming probability (callers still check with env.pool.assert_disjoint).
    A variant family ``<family>/<variant>`` (family E's matched worlds) uses its base family's seeds, so the
    variants of one requested seed are matched worlds."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; known {SPLITS}")
    family = family.split("/", 1)[0]
    out, seen, i = [], set(), 0
    while len(out) < n + start:
        s = int.from_bytes(hashlib.sha256(f"crucible6/disc/{tag}/{family}/{split}/{i}".encode()).digest()[:4],
                           "little") & 0x7FFFFFFF
        if s not in seen:
            seen.add(s)
            out.append(s)
        i += 1
    return out[start:]


def seed_walk(seed: int, i: int) -> int:
    """i-th seed tried for a requested seed: the seed itself, then hash-derived successors (phase PH_WALK)."""
    seed = int(seed) & 0xFFFFFFFF
    if i == 0:
        return seed
    return int(rng.hash4(np, np.uint32(seed), np.int64(i), rng.STREAM_GEN, np.uint32(counter_base(PH_WALK))))


# ---------------------------------------------------------------- chemistry primitives (existing machinery)
@dataclass
class Chem:
    comp: np.ndarray          # [K, NA]
    mu: np.ndarray            # [K]
    mass: np.ndarray
    cond: np.ndarray
    mobility: np.ndarray
    cands: list               # [(reactant multiset, product multiset)]
    reac: np.ndarray          # [C, K] counts
    prod: np.ndarray          # [C, K]
    delta_e: np.ndarray       # [C]


def base_chemistry(cfg: WorldConfig, seed: int) -> Chem:
    """Species of ``gen.chemistry`` for this seed (identical to gen.generate's) and every atom-conserving candidate
    reaction over them with its rx_delta_e (mu . reactants - mu . products)."""
    seed = int(seed) & 0xFFFFFFFF
    atom_e, atom_m = draw_atoms(cfg, seed)
    comp = draw_compositions(cfg, seed)
    mu, mass, cond, mob = species_properties(cfg, seed, comp, atom_e, atom_m)
    cands = enumerate_candidates(comp, cfg.chemistry.max_coeff)
    K = cfg.chemistry.n_species
    reac = np.array([to_counts(c[0], K) for c in cands], dtype=np.int64).reshape(-1, K)
    prod = np.array([to_counts(c[1], K) for c in cands], dtype=np.int64).reshape(-1, K)
    de = reac @ mu.astype(np.int64) - prod @ mu.astype(np.int64)
    return Chem(comp, mu, mass, cond, mob, cands, reac, prod, de)


def reaction_rows(chem: Chem, picks: list, activation: list, catalyst: list, cfg: WorldConfig) -> dict:
    """The rx_* params of the chosen candidate indices (in order), with their activation and catalyst."""
    K = cfg.chemistry.n_species
    R = len(picks)
    out = {"rx_reactants": np.zeros((R, K), np.int32), "rx_products": np.zeros((R, K), np.int32),
           "rx_activation": np.zeros(R, np.int32), "rx_catalyst": np.full(R, -1, np.int32),
           "rx_delta_e": np.zeros(R, np.int32)}
    for r, ci in enumerate(picks):
        out["rx_reactants"][r] = chem.reac[ci]
        out["rx_products"][r] = chem.prod[ci]
        out["rx_activation"][r] = int(activation[r])
        out["rx_catalyst"][r] = int(catalyst[r])
        out["rx_delta_e"][r] = int(chem.delta_e[ci])
    return out


def assemble_params(cfg: WorldConfig, seed: int, chem: Chem, rx: dict, v2: dict | None = None) -> dict:
    """World params in schema order: the seed's species, the selected reactions, the standard terrain
    conductances, no sunlight, no sources (the v1 profile). ``v2``: the contract v2 hidden params of a v2-profile world
    (``v2_params``); ignored for v1 worlds."""
    H, W = cfg.height, cfg.width
    vals = {"seed": np.uint32(int(seed) & 0xFFFFFFFF), "species_comp": chem.comp.astype(np.int32),
            "species_mu": chem.mu.astype(np.int32), "species_mass": chem.mass.astype(np.int32),
            "species_cond": chem.cond.astype(np.int32), "species_mobility": chem.mobility.astype(np.int32),
            **rx, "terrain_cond": np.array(TERRAIN_COND, np.int32), "sun": np.zeros((H, W), np.int32)}
    if getattr(cfg, "m2", None) is not None:
        if v2 is None:
            raise ValueError("a v2-profile world needs its v2 params (common.v2_params)")
        vals.update(v2)
    for k in ("src_species", "src_y", "src_x", "src_period", "src_phase"):
        vals[k] = np.zeros(0, np.int32)
    R = rx["rx_reactants"].shape[0]
    return {name: np.asarray(vals[name]).astype(dt).reshape(shape)
            for name, dt, shape in schema.param_fields(cfg, R, 0)}


def v2_params(cfg: WorldConfig, seed: int, rx: dict, cond: np.ndarray | None = None) -> dict:
    """Contract v2 hidden params of a v2-profile world: the EXISTING generator draws (``gen.m2gen.generate_m2``:
    bond affinities, excitability, inhibition, contact conductance, per-reaction excitation drop, scalar laws) for the
    seed and the selected reactions, with the L15 condition programs replaced by ``cond`` (int32 [R, L], selected by
    the family from the law-expression language; None keeps the generated ones)."""
    from ..m2gen import generate_m2
    out = generate_m2(cfg, int(seed) & 0xFFFFFFFF, rx)
    if cond is not None:
        out["rx_cond"] = np.asarray(cond, np.int32).reshape(out["rx_cond"].shape)
    return out


# ---------------------------------------------------------------- layout
def reachable_mask(terrain: np.ndarray, start: tuple) -> np.ndarray:
    """Non-ROCK cells 4-connected through non-ROCK cells to ``start``."""
    H, W = terrain.shape
    ok = terrain != TERRAIN_ROCK
    seen = np.zeros_like(ok)
    stack = [tuple(int(v) for v in start)]
    seen[stack[0]] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in schema.DIRS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and ok[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                stack.append((ny, nx))
    return seen


def base_state(cfg: WorldConfig, params: dict, seed: int) -> dict:
    """gen.initial_state of the profile (terrain from the seed, no generated deposits, agents placed with
    STREAM_INIT); the family then plants deposits."""
    from ..world import initial_state
    return initial_state(cfg, params, seed)


def plant_deposits(cfg: WorldConfig, state: dict, seed: int, plan: list, region: np.ndarray) -> dict:
    """Plant deposits. ``plan`` = [(species, n_cells, units_lo, units_hi)]; each deposit is one distinct cell of
    ``region`` (bool [H, W]) that is not an agent's cell; cells are drawn uniformly (phase PH_DEPOSITS). Returns
    {species: [(y, x, units)]}. Raises GenerationReject if the region is too small."""
    d = Draws(seed, rng.STREAM_GEN, PH_DEPOSITS)
    H, W = cfg.height, cfg.width
    ok = region.copy()
    for (y, x) in state["agent_pos"]:
        ok[int(y), int(x)] = False
    cells = [int(c) for c in np.flatnonzero(ok.reshape(-1))]
    need = sum(int(n) for _, n, _, _ in plan)
    if len(cells) < need:
        raise GenerationReject("deposits: region too small")
    picks = [cells[i] for i in d.sample(len(cells), need)]
    out, j = {}, 0
    for k, n, lo, hi in plan:
        for _ in range(int(n)):
            c = picks[j]
            j += 1
            y, x = divmod(c, W)
            u = d.between(int(lo), int(hi))
            state["cell_matter"][y, x, int(k)] += u
            out.setdefault(int(k), []).append((y, x, u))
    if np.any((state["cell_matter"].astype(np.int64) @ np.asarray(state["_mass"]).astype(np.int64)) >= cfg.solid_mass):
        raise GenerationReject("deposits: a deposit cell is solid")
    return out


# ---------------------------------------------------------------- records
def canon_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_jsonable)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def array_hash(d: dict) -> str:
    """sha256 over field names, dtypes, shapes and bytes, in the dict's order."""
    h = hashlib.sha256()
    for k, v in d.items():
        a = np.ascontiguousarray(np.asarray(v))
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def species_dict(v) -> dict:
    """counts vector -> {species index (str): count} for nonzero entries (JSON-friendly)."""
    return {str(int(k)): int(v[k]) for k in np.flatnonzero(np.asarray(v))}


def region_of(signature: dict, salt_id: str = PUBLIC_SALT_ID) -> str:
    """Mechanism region "A" / "B" of a mechanism signature: sha256(salt_id || canonical signature)[0] & 1. Development
    salts are public ids; sealed salts belong to the lead (never in this repository)."""
    h = hashlib.sha256((salt_id + "|" + canon_json(signature)).encode()).digest()
    return "A" if (h[0] & 1) == 0 else "B"


@dataclass
class DiscWorld:
    """One generated discovery world. ``cfg``, ``params`` and ``state0`` are what the SIMULATOR receives (params hold
    the hidden laws; learners never see params: they see env.observe of states with env.public.public_params).
    ``record`` is the EVALUATOR-SIDE hidden mechanism record. ``summary`` holds generation bookkeeping."""
    family: str
    split: str
    seed_requested: int
    seed_used: int
    cfg: WorldConfig
    params: dict
    state0: dict
    record: dict
    summary: dict = field(default_factory=dict)

    def world_hash(self) -> str:
        return array_hash({**{"p/" + k: v for k, v in self.params.items()},
                           **{"s/" + k: v for k, v in self.state0.items()}})

    def record_hash(self) -> str:
        return hashlib.sha256(canon_json(self.record).encode()).hexdigest()


def finish_record(rec: dict, family: str, split: str, seed_requested: int, seed_used: int, cfg: WorldConfig,
                  params: dict, state0: dict) -> dict:
    out = {"schema": RECORD_SCHEMA, "family": family, "split": split, "seed_requested": int(seed_requested),
           "seed_used": int(seed_used), "config_sha256": hashlib.sha256(cfg.to_json().encode()).hexdigest(),
           "params_sha256": array_hash(params), "state0_sha256": array_hash(state0)}
    out.update(rec)
    out["fingerprint"] = hashlib.sha256(canon_json(rec.get("signature", {})).encode()).hexdigest()[:32]
    return out


def strip_private(state: dict) -> dict:
    return {k: v for k, v in state.items() if not k.startswith("_")}


def ordered_state(cfg: WorldConfig, state: dict) -> dict:
    return {name: np.asarray(state[name]).astype(dt).reshape(shape) for name, dt, shape in schema.state_fields(cfg)}


def cfg_summary(cfg: WorldConfig) -> dict:
    return json.loads(cfg.to_json())


def dataclass_dict(x) -> dict:
    return dataclasses.asdict(x)
