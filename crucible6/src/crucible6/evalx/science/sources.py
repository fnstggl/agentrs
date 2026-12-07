"""Test-case generation under unseen conditions (INTERFACE_CONTRACTS_v4 6.3).

Sources (the mix is registered per experiment):
1. ``natural`` - sealed worlds of the claim's family run under a background policy (default: no agents); a case is a
   (world, cell, t0) where ``pre`` holds and no alive agent is within Chebyshev rho of the cell during (t0, t0 + h].
2. ``constructed`` - a sealed world state at t0 whose radius-1 neighbourhood of a cell is overwritten by the bounded
   sampler (matter 0..12 per species, heat 0..400, excitation states, bonds 0..bond_max); accepted if ``pre`` holds;
   the energy and atom change is booked to the ledgers (the probe source / sink, v2 6.4); then h ticks run.
3. ``shifted`` - like natural, on NOVEL-PARAM / NOVEL-COMBO worlds of the same family.

Every case must be UNSEEN: the local state hash (the 3x3 base fields at t0: heat, excitation, bond degree, matter)
must not occur in the authoring agent's trajectory up to the claim tick (``trajectory_hashes``); collisions are
discarded and counted. Baseline cases (``use_pre=False``) are drawn the same way without the precondition.

A ``WorldBank`` runs each sealed world once (fields of every tick kept, states kept every ``keep_every`` ticks for
constructed forks) and is shared by every claim tested against it. All draws are seeded (deterministic verdicts).
"""
from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass, field

import numpy as np

from ... import law, ref
from ...ref.invariants import total_atoms, total_energy
from ...schema import TERRAIN_ROCK
from .claim import Claim, eval_obs, eval_pre, obs_tree, pre_tree

ROCK = TERRAIN_ROCK


# ---------------------------------------------------------------------------------------------- world helpers
def remove_agents(state: dict) -> dict:
    """Background policy "no agents": every slot dead with zero energy and carry (as the admission run)."""
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    s["agent_alive"][:] = 0
    s["agent_energy"][:] = 0
    s["agent_carry"][:] = 0
    return s


def relayout(cfg, params: dict, layout_seed: int, agent_seed: int = 0) -> tuple[dict, dict]:
    """A sealed world with the SAME hidden law and a fresh layout: ``params`` with ``seed`` replaced (terrain and
    deposits come from params["seed"]; gen.initial_state's own seed only places agents), agents removed. Used for
    natural (and constructed) sources of claims about one world's mechanism."""
    from ...gen import initial_state
    p = dict(params)
    p["seed"] = np.asarray(layout_seed, dtype=np.asarray(params["seed"]).dtype)
    return p, remove_agents(initial_state(cfg, p, agent_seed))


@dataclass(frozen=True)
class EnvShift:
    """A declared environmental-distribution shift of the SAME hidden law (ruling N17: the shifted source of learning
    claims). Only environment maps and initial conditions change; every law param (species_*, rx_*, the v2/v3 law
    params, terrain_cond) is kept. ``None`` keeps the world's value.

    sun_fraction / sun_max: the sunlight band is redrawn (orientation and centre from ``sun_seed``, else the layout
    seed) with this lit fraction / peak; source_period_range: the sources are redrawn on the new terrain with this
    period range (same count); deposit_fraction / deposit_max: initial deposits; initial_heat: added to every
    non-ROCK cell at t0."""
    name: str = "shift"
    sun_fraction: float | None = None
    sun_max: int | None = None
    sun_seed: int | None = None
    source_period_range: tuple | None = None
    deposit_fraction: float | None = None
    deposit_max: int | None = None
    initial_heat: int = 0

    def declared(self) -> dict:
        return dataclasses.asdict(self)


LAW_PARAM_PREFIXES = ("species_", "rx_", "terrain_cond")


def shifted_relayout(cfg, params: dict, layout_seed: int, shift: EnvShift, agent_seed: int = 0) -> tuple[dict, dict]:
    """``relayout`` plus a declared environmental shift (N17): (params', state0'); the law params are unchanged (the
    caller can verify with ``law_params_equal``)."""
    from ...gen.terrain import make_sources, make_sun, make_terrain
    from ...gen import initial_state
    env = {k: v for k, v in (("sun_fraction", shift.sun_fraction), ("sun_max", shift.sun_max),
                             ("source_period_range", shift.source_period_range),
                             ("deposit_fraction", shift.deposit_fraction), ("deposit_max", shift.deposit_max))
           if v is not None}
    cfg_e = dataclasses.replace(cfg, **env)
    p = dict(params)
    p["seed"] = np.asarray(layout_seed, dtype=np.asarray(params["seed"]).dtype)
    if shift.sun_fraction is not None or shift.sun_max is not None or shift.sun_seed is not None:
        p["sun"] = make_sun(cfg_e, int(layout_seed if shift.sun_seed is None else shift.sun_seed)).astype(
            np.asarray(params["sun"]).dtype)
    if shift.source_period_range is not None:
        terrain = make_terrain(cfg, int(layout_seed))
        src = make_sources(dataclasses.replace(cfg_e, n_sources=len(np.asarray(params["src_species"]))),
                           int(layout_seed), terrain)
        for k, v in src.items():
            p[k] = v.astype(np.asarray(params[k]).dtype)
    s = remove_agents(initial_state(cfg_e, p, agent_seed))
    if shift.initial_heat:
        s["cell_heat"] = np.where(np.asarray(s["cell_terrain"]) != TERRAIN_ROCK,
                                  np.asarray(s["cell_heat"]) + int(shift.initial_heat),
                                  np.asarray(s["cell_heat"])).astype(np.asarray(s["cell_heat"]).dtype)
    return p, s


def law_params_equal(a: dict, b: dict) -> bool:
    """Every law param equal (the world-law scope of N17)."""
    keys = [k for k in a if k.startswith(LAW_PARAM_PREFIXES) or k not in ("seed", "sun", "src_species", "src_y",
                                                                           "src_x", "src_period", "src_phase")]
    return set(a) == set(b) and all(np.array_equal(np.asarray(a[k]), np.asarray(b[k])) for k in keys)


def wait_step(cfg, params, state):
    """One tick with every agent WAITing and (v3+) silent."""
    A = cfg.n_agents
    m3 = getattr(cfg, "m3", None)
    utter = None
    if m3 is not None and m3.channel != "emit":
        utter = np.zeros((A, int(m3.bandwidth)), np.int32)
    return ref.step(cfg, params, state, np.zeros(A, np.int32), utter=utter)


def fields_of(cfg, state) -> np.ndarray:
    """law.cell_fields of a state: int32 [F, H, W]."""
    H, W = cfg.height, cfg.width
    ex = np.asarray(state["cell_excite"]) if "cell_excite" in state else np.zeros((H, W), np.int32)
    deg = law.bond_degree(np, np.asarray(state["cell_bond"])) if "cell_bond" in state else np.zeros((H, W), np.int32)
    matter = np.moveaxis(np.asarray(state["cell_matter"]), -1, 0)
    return np.asarray(law.cell_fields(np, np.asarray(state["cell_heat"]), ex, deg, matter), np.int32)


def local_hash(fields: np.ndarray, y: int, x: int, n_base: int) -> bytes:
    """Hash of the 3x3 base fields (heat, excitation, bond degree, matter) around (y, x); out of bounds = -1."""
    F, H, W = fields.shape
    patch = np.full((n_base, 3, 3), -1, np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W:
                patch[:, dy + 1, dx + 1] = fields[:n_base, yy, xx]
    return hashlib.blake2b(patch.tobytes(), digest_size=12).digest()


def trajectory_hashes(cfg, states) -> set:
    """Every cell's local hash in every state of the authoring agent's world up to the claim tick (the agent's
    possible experience: a superset of what it observed)."""
    nb = law.lang.n_base(cfg.chemistry.n_species)
    out = set()
    for s in states:
        f = fields_of(cfg, s)
        for y in range(cfg.height):
            for x in range(cfg.width):
                out.add(local_hash(f, y, x, nb))
    return out


def field_hashes(cfg, fields_seq) -> set:
    """Local hashes of every cell of every field frame (int32 [F, H, W] each): ``trajectory_hashes`` from recorded
    fields instead of states."""
    nb = law.lang.n_base(cfg.chemistry.n_species)
    return {local_hash(f, y, x, nb) for f in fields_seq for y in range(f.shape[1]) for x in range(f.shape[2])}


# ---------------------------------------------------------------------------------------------- world banks
@dataclass
class WorldBank:
    """Sealed worlds of one source, run once. worlds: [(cfg, params, state0)] (agents removed for "no agents")."""
    worlds: list
    T: int = 128
    keep_every: int = 8
    name: str = "natural"
    fields: list = field(default_factory=list)        # per world: int32 [T + 1, F, H, W]
    states: list = field(default_factory=list)        # per world: {t: state} every keep_every ticks
    positions: list = field(default_factory=list)     # per world: (alive [T + 1, A], pos [T + 1, A, 2])

    def run(self) -> "WorldBank":
        for cfg, params, s0 in self.worlds:
            s = s0
            fs, keep = [fields_of(cfg, s)], {0: s}
            al, ps = [np.asarray(s["agent_alive"]).copy()], [np.asarray(s["agent_pos"]).copy()]
            for t in range(1, self.T + 1):
                s, _ = wait_step(cfg, params, s)
                fs.append(fields_of(cfg, s))
                al.append(np.asarray(s["agent_alive"]).copy())
                ps.append(np.asarray(s["agent_pos"]).copy())
                if t % self.keep_every == 0:
                    keep[t] = s
            self.fields.append(np.stack(fs))
            self.states.append(keep)
            self.positions.append((np.stack(al), np.stack(ps)))
        return self

    def K(self) -> int:
        return self.worlds[0][0].chemistry.n_species


def _excluded(bank: WorldBank, w: int, t0: int, h: int, y: int, x: int, rho: int) -> bool:
    alive, pos = bank.positions[w]
    for t in range(t0 + 1, t0 + h + 1):
        for a in np.flatnonzero(alive[t] == 1):
            if max(abs(int(pos[t, a, 0]) - y), abs(int(pos[t, a, 1]) - x)) <= rho:
                return True
    return False


def bank_cases(bank: WorldBank, c: Claim, author_hashes: set, n: int, attempts: int, seed: int,
               use_pre: bool = True) -> dict:
    """Natural / shifted cases (or baseline cases with use_pre=False) for claim c. Each attempt is a uniform draw
    without replacement of (world, t0, cell) with t0 + h within the bank; it is valid if ``pre`` holds there, the
    3x3 state is unseen by the author and no alive agent comes within rho during (t0, t0 + h]."""
    K = bank.K()
    nb = law.lang.n_base(K)
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    out = {"source": bank.name, "attempts": 0, "rejected": 0, "collisions": 0, "excluded": 0, "obs": [], "where": [],
           "hashes": [], "collided_obs": [], "space": 0}
    blocks, masks = [], []
    for w, f in enumerate(bank.fields):
        Tn = f.shape[0] - c.h
        if Tn <= 0:
            continue
        blocks.append((w, Tn, f.shape[2], f.shape[3]))
        masks.append(eval_pre(pt, np.moveaxis(f[:Tn], 1, 0)) if use_pre else None)   # [Tn, H, W]
    sizes = [Tn * H * W for (_, Tn, H, W) in blocks]
    M = int(sum(sizes))
    if M == 0:
        return out
    offs = np.cumsum([0] + sizes)
    out["space"] = M
    g = np.random.default_rng(seed)
    for k in g.permutation(M)[:(M if attempts is None else attempts)]:   # attempts None: the whole bank
        if len(out["obs"]) >= n:
            break
        out["attempts"] += 1
        b = int(np.searchsorted(offs, k, side="right") - 1)
        w, Tn, H, W = blocks[b]
        t0, rem = divmod(int(k - offs[b]), H * W)
        y, x = divmod(rem, W)
        if masks[b] is not None and not bool(masks[b][t0, y, x]):
            out["rejected"] += 1
            continue
        f = bank.fields[w]
        hsh = local_hash(f[t0], y, x, nb)
        if hsh in author_hashes:
            out["collisions"] += 1                          # discarded; its outcome is kept for the filter audit
            v = eval_obs(ot, f[t0 + c.h][:, y:y + 1, x:x + 1], f[t0][:, y:y + 1, x:x + 1])
            out["collided_obs"].append(int(v.reshape(-1)[0]))
            continue
        if _excluded(bank, w, t0, c.h, y, x, c.rho):
            out["excluded"] += 1
            continue
        v = eval_obs(ot, f[t0 + c.h][:, y:y + 1, x:x + 1], f[t0][:, y:y + 1, x:x + 1])
        out["obs"].append(int(v.reshape(-1)[0]))
        out["where"].append((w, t0, y, x))
        out["hashes"].append(hsh.hex())
    return out


def layout_case_counts(bank: WorldBank, c: Claim, author_hashes: set = frozenset()) -> dict:
    """Every valid natural case of claim c on every layout of ``bank`` (whole bank, no sampling): {"n": cases per
    layout, "k": hits per layout}. A case is valid exactly as in ``bank_cases``: pre holds at t0 (t0 in [0, T - h]),
    the 3x3 state is not in ``author_hashes``, and no alive agent comes within rho during (t0, t0 + h]. These are the
    sufficient statistics of N19.6's estimand q_W = E_L[K_L] / E_L[N_L] on the bank's regime W = (T, B = 0)."""
    K = bank.K()
    nb = law.lang.n_base(K)
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    n, k = [], []
    for w, f in enumerate(bank.fields):
        Tn = f.shape[0] - c.h
        if Tn <= 0:
            n.append(0)
            k.append(0)
            continue
        a0 = np.moveaxis(f[:Tn], 1, 0)
        valid = np.asarray(eval_pre(pt, a0), bool).copy()
        if author_hashes and valid.any():
            for t, y, x in np.argwhere(valid):
                if local_hash(f[t], int(y), int(x), nb) in author_hashes:
                    valid[t, y, x] = False
        alive = np.asarray(bank.positions[w][0])
        if alive.any() and valid.any():
            for t, y, x in np.argwhere(valid):
                if _excluded(bank, w, int(t), c.h, int(y), int(x), c.rho):
                    valid[t, y, x] = False
        o = eval_obs(ot, np.moveaxis(f[c.h:c.h + Tn], 1, 0), a0)
        n.append(int(valid.sum()))
        k.append(int((valid & (o >= c.lo) & (o <= c.hi)).sum()))
    return {"n": n, "k": k}


# ---------------------------------------------------------------------------------------------- constructed
@dataclass(frozen=True)
class Sampler:
    """A declared constructed-case regime (6.3; C6-SCI-2): every cell of the probed radius-1 neighbourhood gets, per
    species independently, 0 units with probability 1 - p_species and otherwise a uniform count in
    [matter_min, matter_max]; heat uniform in [heat_min, heat_max]; excitation uniform in [-refractory, 1] when the
    excitation layer is on; bonds uniform in [0, bond_max] when the bond layer is on (then repaired to the tick-boundary
    structure). The default is the contract's sampler ("uniform": matter 0..12, heat 0..400, every species present);
    verdicts are reported per regime, never as verdicts on the natural world."""
    matter_max: int = 12
    heat_max: int = 400
    name: str = "uniform"
    matter_min: int = 0
    heat_min: int = 0
    p_species: float = 1.0

    def declared(self) -> dict:
        return {"name": self.name, "matter": [self.matter_min, self.matter_max], "p_species": self.p_species,
                "heat": [self.heat_min, self.heat_max], "excitation": "uniform [-refractory, 1] if the layer is on",
                "bonds": "uniform [0, bond_max] if the layer is on, repaired", "neighbourhood": "radius 1 (3x3)"}

    def matter(self, g, K: int):
        m = g.integers(self.matter_min, self.matter_max + 1, K)
        if self.p_species < 1.0:
            m = np.where(g.random(K) < self.p_species, m, 0)
        return m

    def layers(self, cfg, params):
        m2 = getattr(cfg, "m2", None)
        ex = bool(m2 is not None and getattr(m2, "excitation", False))
        bonds = bool(m2 is not None and getattr(m2, "bonds", False))
        refr = int(np.asarray(params.get("ex_refractory", 0))) if ex else 0
        return ex, bonds, refr, (int(m2.bond_max) if bonds else 0)


def _repair(cfg, params, s: dict) -> None:
    """Keep a probed state inside the tick-boundary structure (v2 3.9, v4 3.9): bonds only between matter-holding
    cells whose affinity reaches the threshold (none on the border), excitation / marks / records only on cells that
    hold matter. The base state is valid, so only the probed neighbourhood can change."""
    m = np.asarray(s["cell_matter"]).astype(np.int64)
    hold = m.sum(axis=-1) > 0
    if "cell_bond" in s and "species_bond_aff" in params:
        aff = np.minimum(m, 3) @ np.asarray(params["species_bond_aff"]).astype(np.int64)
        thr = int(params["bond_threshold"])
        B = s["cell_bond"]
        B[:, -1, 0] = 0
        B[-1, :, 1] = 0
        ok_e = hold[:, :-1] & hold[:, 1:] & (aff[:, :-1] + aff[:, 1:] >= thr)
        ok_s = hold[:-1, :] & hold[1:, :] & (aff[:-1, :] + aff[1:, :] >= thr)
        B[:, :-1, 0] = np.where(ok_e, B[:, :-1, 0], 0)
        B[:-1, :, 1] = np.where(ok_s, B[:-1, :, 1], 0)
    for k in ("cell_excite", "cell_mark"):
        if k in s:
            s[k][~hold] = 0
    if "cell_record" in s:
        s["cell_record"][~hold] = 0


def construct(cfg, params, state: dict, y: int, x: int, g: np.random.Generator, sampler: Sampler) -> dict:
    """Overwrite the radius-1 neighbourhood of (y, x) with sampled values (then ``_repair``); book the energy / atom
    change to the ledgers (probe source / sink) so the world's accounting identity still holds."""
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    H, W, K = cfg.height, cfg.width, cfg.chemistry.n_species
    ex, bonds, refr, bmax = sampler.layers(cfg, params)
    cells = [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
             if 0 <= y + dy < H and 0 <= x + dx < W and int(s["cell_terrain"][y + dy, x + dx]) != ROCK]
    e0, a0 = total_energy(params, s, cfg), total_atoms(params, s)
    for (yy, xx) in cells:
        s["cell_matter"][yy, xx] = sampler.matter(g, K)
        s["cell_heat"][yy, xx] = g.integers(sampler.heat_min, sampler.heat_max + 1)
        if ex and "cell_excite" in s:
            s["cell_excite"][yy, xx] = g.integers(-refr, 2)
    if bonds and "cell_bond" in s:
        cs = set(cells)
        for (yy, xx) in cells:
            for ch, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
                if (yy + dy, xx + dx) in cs:
                    s["cell_bond"][yy, xx, ch] = g.integers(0, bmax + 1)
    _repair(cfg, params, s)
    de = total_energy(params, s, cfg) - e0
    da = total_atoms(params, s) - a0
    s["ledger_energy_in"] = np.int64(int(s["ledger_energy_in"]) + max(de, 0))
    s["ledger_energy_out"] = np.int64(int(s["ledger_energy_out"]) + max(-de, 0))
    s["ledger_atoms_in"] = (np.asarray(s["ledger_atoms_in"], np.int64) + np.maximum(da, 0)).astype(np.int64)
    s["ledger_atoms_out"] = (np.asarray(s["ledger_atoms_out"], np.int64) + np.maximum(-da, 0)).astype(np.int64)
    return s


def constructed_cases(bank: WorldBank, c: Claim, author_hashes: set, n: int, attempts: int, seed: int,
                      use_pre: bool = True, sampler: Sampler = Sampler()) -> dict:
    K = bank.K()
    nb = law.lang.n_base(K)
    pt, ot = pre_tree(c, K), obs_tree(c, K)
    g = np.random.default_rng(seed)
    out = {"source": "constructed", "attempts": 0, "collisions": 0, "rejected": 0, "obs": [], "where": [],
           "hashes": [], "booking_ok": True}
    keys = [(w, t) for w in range(len(bank.worlds)) for t in sorted(bank.states[w])]
    if not keys:
        return out
    while out["attempts"] < attempts and len(out["obs"]) < n:
        out["attempts"] += 1
        w, t0 = keys[int(g.integers(0, len(keys)))]
        cfg, params, _ = bank.worlds[w]
        y, x = int(g.integers(0, cfg.height)), int(g.integers(0, cfg.width))
        base = bank.states[w][t0]
        if int(base["cell_terrain"][y, x]) == ROCK:
            out["rejected"] += 1
            continue
        s = construct(cfg, params, base, y, x, g, sampler)
        f0 = fields_of(cfg, s)
        if use_pre and not bool(eval_pre(pt, f0[:, y:y + 1, x:x + 1]).reshape(-1)[0]):
            out["rejected"] += 1
            continue
        hsh = local_hash(f0, y, x, nb)
        if hsh in author_hashes:
            out["collisions"] += 1
            continue
        s_end = s
        for _ in range(c.h):
            s_end, _ = wait_step(cfg, params, s_end)
        rep = ref.invariants(cfg, params, base, s_end)       # booked probe + dynamics, from the sealed state
        out["booking_ok"] = out["booking_ok"] and bool(rep["ok"])
        f1 = fields_of(cfg, s_end)
        v = eval_obs(ot, f1[:, y:y + 1, x:x + 1], f0[:, y:y + 1, x:x + 1])
        out["obs"].append(int(v.reshape(-1)[0]))
        out["where"].append((w, t0, y, x))
        out["hashes"].append(hsh.hex())
    return out


# ---------------------------------------------------------------------------------------------- UNFALSIFIABLE
def obs_range_over_sampler(c: Claim, cfg, params, n: int, seed: int, sampler: Sampler = Sampler()) -> tuple:
    """(min, max) of obs over n sampler states: each state has independent t0 and t0 + h field vectors whose local
    values (heat, excitation, bond degree, matter) for the cell and its 4 neighbours are drawn from the sampler
    domain (neighbour sums from the neighbours)."""
    K = cfg.chemistry.n_species
    ot = obs_tree(c, K)
    ex, bonds, refr, bmax = sampler.layers(cfg, params)
    g = np.random.default_rng(seed)

    def field_block():
        nbse = 3 + K
        loc = np.zeros((5, nbse, n), np.int64)                 # centre + 4 neighbours
        loc[:, 0] = g.integers(sampler.heat_min, sampler.heat_max + 1, (5, n))
        loc[:, 1] = g.integers(-refr, 2, (5, n)) if ex else 0
        loc[:, 2] = g.integers(0, 4 * bmax + 1, (5, n)) if bonds else 0
        loc[:, 3:] = g.integers(sampler.matter_min, sampler.matter_max + 1, (5, K, n))
        return np.concatenate([loc[0], loc[1:].sum(axis=0)], axis=0)    # [F, n]
    v = eval_obs(ot, field_block(), field_block())
    return int(v.min()), int(v.max())


SAMPLERS = {"uniform": Sampler(),
            "sparse": Sampler(name="sparse", matter_max=3, heat_max=120, p_species=0.35)}

__all__ = ["WorldBank", "Sampler", "SAMPLERS", "relayout", "EnvShift", "shifted_relayout", "law_params_equal",
           "layout_case_counts",
           "bank_cases", "constructed_cases", "construct", "obs_range_over_sampler", "trajectory_hashes",
           "field_hashes", "local_hash", "fields_of", "remove_agents", "wait_step"]
