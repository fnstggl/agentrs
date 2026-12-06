"""Identifiability admission (INTERFACE_CONTRACTS_v4 4.3, ruling N13): a world is admitted to a mechanism-learning
family only if a Track D experimenter, using only learner affordances (elementary actions, MEASURE and its own
readings; never params), distinguishes the target mechanism from k skeleton-matched alternative programs drawn by
the evaluator, within T_id ticks and E_id energy, by simulating every alternative on the same world.

Everything here is evaluator-side (it reads params). Reports carry counts and protocol descriptions only, never a
program or a canonical string (4.4 leak audit).

* Targets: ``M4Config.ident_targets`` reactions with a non-empty condition, in hash order (0 = all of them).
* Alternatives: k programs with the target's ``skeleton`` canonical form (operators swapped within their arity class,
  shift amounts and leaves redrawn with the law generator's leaf distribution), each non-degenerate (the v2.1
  ``check_tree`` screen), distinct at the ``exact`` level, and not equivalent to the target on the v2.1 probe bank
  (an alternative no state can tell apart is not a fair alternative).
* Lab (privileged design, honest perception): the world after WARMUP_TICKS no-agent ticks (``warm_state``: ambient
  heat set by sunlight); one experimenter (slot 0) next to an empty non-ROCK lab cell (hot, cold-insulated and open
  designs, ``lab_sites``), carrying a kit (up to 3 sets of the target's reactants, its catalyst, two units of a
  probed regulator species); every other agent removed for the experiment.
* Trials (open loop, so outcomes differ only through the mechanism): optional preheat (APPLY_HEAT), RELEASE the kit
  into the lab cell, optionally ACTIVATE it once, then alternate APPLY_HEAT and MEASURE(product); the outcome is
  the experimenter's sequence of MEASURE readings. Trials are taken first-fit from a fixed library until every
  alternative is separated, within T_id ticks and E_id energy in total (``identifiable``).
"""
from __future__ import annotations

import numpy as np

from .. import law, rng, schema
from ..law import lang
from ..law.evaluate import eval_tree
from ..law.generator import _bank_args, _Draws, _leaf, check_tree, probe_bank
from ..law.structure import roles_of
from ..schema import A_WAIT, DIRS, TERRAIN_ROCK
from . import schema3, schema4
from .draws import PHASE_M4_ALT, PHASE_M4_IDENT

_CLASS_OPS = [(lang.ADD, lang.SUB, lang.MUL, lang.MIN, lang.MAX), (lang.LT, lang.EQ), (lang.AND, lang.OR)]
MAX_ALT_TRIES = 512


# ---------------------------------------------------------------- targets and alternatives
def targets(cfg, params) -> list[int]:
    """Reactions with a non-empty condition, in hash order; the first ``ident_targets`` (0 = all)."""
    bc = np.asarray(params["rx_cond"])
    live = [r for r in range(bc.shape[0]) if bc[r].any()]
    seed = np.uint32(int(params["seed"]))
    order = sorted(live, key=lambda r: (int(rng.hash4(np, seed, np.int64(r), rng.STREAM_GEN,
                                                      np.uint32(PHASE_M4_IDENT << 24))), r))
    n = int(cfg.m4.ident_targets)
    return order if n == 0 else order[:n]


def _mutate(dr, t, K, budget):
    op, arg, ch = t
    if not ch:
        return _leaf(dr, K, budget) if dr.below(2) else t
    nop = op
    for cls in _CLASS_OPS:
        if op in cls and dr.below(2):
            nop = cls[dr.below(len(cls))]
    narg = dr.between(1, budget.shift_max) if op == lang.SHR and dr.below(2) else arg
    return (nop, narg, tuple(_mutate(dr, c, K, budget) for c in ch))


def alternatives(cfg, params, r: int, k: int) -> list[np.ndarray]:
    """k skeleton-matched alternative programs for reaction r (int32[L] rows), evaluator-drawn; fewer if the
    skeleton does not afford k (reported by the caller)."""
    K = cfg.chemistry.n_species
    budget = law.budget_of(cfg)
    L = budget.length
    bank64 = probe_bank(K, *_bank_args(cfg)).astype(np.int64)
    truth = lang.decode(np.asarray(params["rx_cond"])[r], K)
    roles = roles_of(params, r, K)
    skel = law.canonical(truth, K, "skeleton")
    seen = {law.canonical(truth, K, "exact", roles)}
    vals = {eval_tree(truth, bank64).tobytes()}
    dr = _Draws(int(params["seed"]), 1 + int(r), PHASE_M4_ALT)
    out = []
    for _ in range(MAX_ALT_TRIES):
        if len(out) == k:
            break
        alt = _mutate(dr, truth, K, budget)
        if law.canonical(alt, K, "skeleton") != skel or check_tree(alt, bank64, budget) is not None:
            continue
        ex = law.canonical(alt, K, "exact", roles)
        v = eval_tree(alt, bank64).tobytes()
        if ex in seen or v in vals:
            continue
        seen.add(ex)
        vals.add(v)
        out.append(lang.encode(alt, L).astype(np.int32))
    return out


# ---------------------------------------------------------------- the lab and the experimenter
TRIAL_TICKS = 48           # one trial: optional preheat, load the kit, then (APPLY_HEAT, MEASURE(product)) cycles
PREHEAT = (0, 8, 20)       # APPLY_HEAT actions before the kit is loaded
MAX_SETS = 3               # reactant sets loaded at once (the reaction can fire once per tick per set)


WARMUP_TICKS = 256         # the lab is the world after this many no-agent ticks (ambient heat near equilibrium)


def warm_state(cfg, params, state0) -> dict:
    """The world after WARMUP_TICKS ticks without agents (sunlight and sources have set realistic ambient heat)."""
    from .. import ref
    s = {k: np.array(v, copy=True) for k, v in state0.items()}
    s["agent_alive"][:] = 0
    s["agent_energy"][:] = 0
    s["agent_carry"][:] = 0
    if "agent_respawn" in s:
        s["agent_respawn"][:] = 0
    A = cfg.n_agents
    wait = np.full(A, A_WAIT, np.int32)
    B = schema3.bandwidth(cfg)
    silence = np.zeros((A, B), np.int32) if B else None
    for _ in range(WARMUP_TICKS):
        s, _ = ref.step(cfg, params, s, wait, utter=silence)
    return s


def lab_sites(cfg, params, state) -> list[tuple]:
    """Up to three (P, d, L) designs, ties broken in hash order: a HOT lab (the sunniest empty non-ROCK cell L), a
    COLD insulated lab (least sun, most ROCK neighbours: heat is what the experimenter puts in) and an OPEN lab (L's
    other neighbours non-ROCK and empty, so neighbour sums follow the experiment). P is a non-ROCK, non-solid,
    non-source cell next to L; L is empty and not a source."""
    H, W = cfg.height, cfg.width
    terrain, matter = np.asarray(state["cell_terrain"]), np.asarray(state["cell_matter"])
    sun = np.asarray(params["sun"])
    src = {(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])}
    mass = np.asarray(params["species_mass"]).astype(np.int64)

    def ok(y, x, empty=True):
        return (0 <= y < H and 0 <= x < W and terrain[y, x] != TERRAIN_ROCK and (y, x) not in src and
                (not empty or matter[y, x].sum() == 0) and int(matter[y, x].astype(np.int64) @ mass) < cfg.solid_mass)

    seed = np.uint32(int(params["seed"]))
    cells = np.arange(H * W, dtype=np.uint32)
    h = rng.hash4(np, seed, np.int64(1), rng.STREAM_GEN, cells + np.uint32((PHASE_M4_IDENT << 24) + 4096))
    order = [int(c) for c in np.lexsort((cells, h))]
    hot = cold = opn = None
    for c in order:
        y, x = divmod(c, W)
        if not ok(y, x, empty=False):
            continue
        for d, (dy, dx) in enumerate(DIRS):
            ly, lx = y + dy, x + dx
            if not ok(ly, lx):
                continue
            site = ((y, x), d, (ly, lx))
            nb = [(ly + ey, lx + ex) for ey, ex in DIRS if (ly + ey, lx + ex) != (y, x)]
            rock = sum(1 for ny, nx in nb if 0 <= ny < H and 0 <= nx < W and terrain[ny, nx] == TERRAIN_ROCK)
            sn = int(sun[ly, lx])
            if hot is None or sn > hot[0]:
                hot = (sn, site)
            if cold is None or (-sn, rock) > cold[0]:
                cold = ((-sn, rock), site)
            if opn is None and all(ok(ny, nx) for ny, nx in nb if 0 <= ny < H and 0 <= nx < W):
                opn = (0, site)
    out = []
    for b in (hot, cold, opn):
        if b is not None and b[1] not in out:
            out.append(b[1])
    return out


def lab_state(cfg, params, warm, site, kit: dict) -> dict:
    """The designed lab: the warmed-up world, one experimenter (slot 0) with energy E_id and the kit."""
    (y, x), d, _ = site
    s = {k: np.array(v, copy=True) for k, v in warm.items()}
    s["agent_alive"][0] = 1
    s["agent_pos"][0] = (y, x)
    s["agent_dir"][0] = d
    s["agent_energy"][0] = int(cfg.m4.ident_energy)
    s["agent_carry"][0] = 0
    for k, n in kit.items():
        s["agent_carry"][0, k] += n
    return s


def trials(cfg, params, r: int, programs: list, n_sites: int) -> list[dict]:
    """The trial library, in the fixed order tried: site, preheat, regulator (None, then each species some
    candidate program reads), spark (when excitation chemistry is on)."""
    K = cfg.chemistry.n_species
    regs = sorted({k for prog in programs for k, _ in law.reads(prog, K)})
    sparks = (False, True) if (cfg.m2.excitation and cfg.m2.ex_chem) else (False,)
    return [{"site": si, "preheat": ph, "regulator": reg, "spark": sp}
            for reg in [None] + regs for sp in sparks for ph in PREHEAT for si in range(n_sites)]


def plan(cfg, params, r: int, trial: dict) -> tuple[dict, list[int]]:
    """(kit, actions) of one trial for target r (open loop, TRIAL_TICKS actions): as many reactant sets as fit
    (up to MAX_SETS, with the catalyst and regulator) so that the firing ticks trace the condition over the ramp."""
    reac = np.asarray(params["rx_reactants"])[r]
    prod = np.asarray(params["rx_products"])[r]
    cat = int(np.asarray(params["rx_catalyst"])[r])
    heat = schema.a_heat(cfg)
    extra = (1 if cat != -1 else 0) + (2 if trial["regulator"] is not None else 0)
    sets = max(1, min(MAX_SETS, (cfg.carry_cap - extra) // max(1, int(reac.sum()))))
    kit: dict = {}
    acts = [heat] * int(trial["preheat"])
    for k in range(cfg.chemistry.n_species):
        for _ in range(int(reac[k]) * sets):
            kit[k] = kit.get(k, 0) + 1
            acts.append(schema.a_release(cfg, k))
    if cat != -1:
        kit[cat] = kit.get(cat, 0) + 1
        acts.append(schema.a_release(cfg, cat))
    if trial["regulator"] is not None:
        j = int(trial["regulator"])
        kit[j] = kit.get(j, 0) + 2
        acts += [schema.a_release(cfg, j)] * 2
    if trial["spark"]:
        acts.append(schema.a_activate(cfg))
    meas = schema4.a_measure(cfg, 1 + int(np.argmax(prod)))
    while len(acts) < TRIAL_TICKS:
        acts.append(meas if (len(acts) % 2 or len(acts) == TRIAL_TICKS - 1) else heat)
    return kit, acts[:TRIAL_TICKS]


def run(cfg, params, s, actions) -> tuple[tuple, int]:
    """(outcome, energy spent): the experimenter's MEASURE readings tick by tick (None when it did not measure)."""
    from .. import ref
    A = cfg.n_agents
    B = schema3.bandwidth(cfg)
    silence = np.zeros((A, B), np.int32) if B else None
    e0 = int(s["agent_energy"][0])
    out = []
    for a0 in actions:
        a = np.full(A, A_WAIT, np.int32)
        a[0] = a0
        s, ev = ref.step(cfg, params, s, a, utter=silence)
        out.append(tuple(int(v) for v in s["agent_reading"][0]) if int(ev["measure_q"][0]) >= 0 else None)
    return tuple(out), e0 - int(s["agent_energy"][0])


def with_program(params, r: int, program) -> dict:
    p = dict(params)
    bc = np.array(params["rx_cond"], copy=True)
    bc[r] = program
    p["rx_cond"] = bc
    return p


def identifiable(cfg, params, state0, k: int | None = None) -> dict:
    """The N13 gate for one world: {"ok", "targets": [{target, n_alternatives, distinguished, trials, ...}]}.

    Per target, trials are taken first-fit from the library: a trial is selected when it separates some still
    unseparated alternative from the target (different outcome) and the selection stays within T_id ticks and E_id
    energy (energy = what the experimenter spends in the target's run). The target passes when every alternative
    is separated. Trials are independent rebuilds of the lab (replication is rebuilding, 3.7)."""
    m4 = cfg.m4
    k = int(m4.ident_k if k is None else k)
    warm = warm_state(cfg, params, state0)
    sites = lab_sites(cfg, params, warm)
    rep = {"ok": False, "k": k, "ticks": int(m4.ident_ticks), "energy": int(m4.ident_energy), "targets": []}
    if not sites:
        rep["reason"] = "no_lab_site"
        return rep
    tl = targets(cfg, params)
    if not tl:
        rep["reason"] = "no_conditioned_reaction"
        return rep
    ok_all = True
    for r in tl:
        alts = alternatives(cfg, params, r, k)
        tr = {"target": int(r), "n_alternatives": len(alts), "distinguished": 0, "trials": [], "trials_tried": 0}
        if len(alts) < k:
            tr["reason"] = "alternatives_exhausted"
            ok_all = False
            rep["targets"].append(tr)
            continue
        alt_params = [with_program(params, r, a) for a in alts]
        left = set(range(k))
        ticks = energy = 0
        for trial in trials(cfg, params, r, [np.asarray(params["rx_cond"])[r]] + alts, len(sites)):
            if not left or ticks + TRIAL_TICKS > m4.ident_ticks:
                break
            kit, acts = plan(cfg, params, r, trial)
            if sum(kit.values()) > cfg.carry_cap:
                continue
            tr["trials_tried"] += 1
            s = lab_state(cfg, params, warm, sites[trial["site"]], kit)
            truth, spent = run(cfg, params, s, acts)
            if energy + spent > m4.ident_energy:
                continue
            new = {j for j in left if run(cfg, alt_params[j], s, acts)[0] != truth}
            if new:
                left -= new
                ticks += TRIAL_TICKS
                energy += spent
                tr["trials"].append(dict(trial, separated=len(new)))
        tr["distinguished"] = k - len(left)
        tr["ticks"], tr["energy"] = ticks, energy
        if left:
            tr["reason"] = "not_distinguished"
            ok_all = False
        rep["targets"].append(tr)
    rep["ok"] = ok_all
    if not ok_all:
        rep.setdefault("reason", "not_identifiable")
    return rep
