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
* Library (``trials``): part 1 is the N13 library unchanged; part 2 (ruling N15, V4-9) manipulates the other
  quantities the candidates read, with learner actions only: neighbour-cell loading, a bonded configuration
  (ATTACH), excitation (ACTIVATE of an excitable load in the lab cell or its neighbour), neighbour heating, amounts
  and heat profiles. Neighbour work uses a bench site (``bench_sites``).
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
# C6-ISO-15: with measure_noise > 0 the lab's MEASUREs need a noise key. The gate's readings never leave the
# evaluator, and every outcome it compares (true program vs alternative) is read on the same ticks by the same slot,
# so the noise is common-mode and the verdict does not depend on the key: a fixed evaluator-side key, not a run secret.
GATE_NOISE_KEY = 0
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


def _field_reads(programs, K: int) -> set:
    """(family, species, is_neighbour_sum) of every READ leaf of the candidate programs (species 0 unless matter)."""
    out = set()
    for prog in programs:
        t = lang.decode(np.asarray(prog), K)
        if t is None:
            continue
        for op, arg, _ in lang.iter_nodes(t):
            if op == lang.READ:
                out.add(lang.field_info(arg, K))
    return out


def _bench_ok(cfg, params, warm, site) -> bool:
    H, W = cfg.height, cfg.width
    terrain, matter = np.asarray(warm["cell_terrain"]), np.asarray(warm["cell_matter"])
    src = {(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])}
    mass = np.asarray(params["species_mass"]).astype(np.int64)
    (y, x), d, (ly, lx) = site
    ld = (d + 3) % 4
    nb = (ly + DIRS[ld][0], lx + DIRS[ld][1])
    pa = (y + DIRS[ld][0], x + DIRS[ld][1])
    if not all(0 <= c[0] < H and 0 <= c[1] < W for c in (nb, pa)):
        return False
    if terrain[nb] == TERRAIN_ROCK or nb in src or matter[nb].sum() > 0:
        return False
    return terrain[pa] != TERRAIN_ROCK and int(matter[pa].astype(np.int64) @ mass) < cfg.solid_mass


def bench_sites(cfg, params, warm, sites) -> tuple[list, int | None]:
    """(sites, bench): the site for neighbour loading, bonding to NB and neighbour heating / sparks, i.e. one whose
    LEFT neighbour of L (NB = L + left, seen from P) is an empty non-ROCK non-source cell and whose access cell
    (PA = P + left, from which the experimenter faces NB) is passable. The first such lab site is used; otherwise a
    dedicated bench site (hash order, same conditions as the lab cells) is APPENDED, so the N13 sites keep their
    indices. bench is None if the world has no such place."""
    for i, site in enumerate(sites):
        if _bench_ok(cfg, params, warm, site):
            return list(sites), i
    H, W = cfg.height, cfg.width
    terrain, matter = np.asarray(warm["cell_terrain"]), np.asarray(warm["cell_matter"])
    src = {(int(y), int(x)) for y, x in zip(params["src_y"], params["src_x"])}
    mass = np.asarray(params["species_mass"]).astype(np.int64)

    def ok(y, x, empty=True):
        return (0 <= y < H and 0 <= x < W and terrain[y, x] != TERRAIN_ROCK and (y, x) not in src and
                (not empty or matter[y, x].sum() == 0) and int(matter[y, x].astype(np.int64) @ mass) < cfg.solid_mass)

    seed = np.uint32(int(params["seed"]))
    cells = np.arange(H * W, dtype=np.uint32)
    h = rng.hash4(np, seed, np.int64(2), rng.STREAM_GEN, cells + np.uint32((PHASE_M4_IDENT << 24) + 8192))
    for c in (int(c) for c in np.lexsort((cells, h))):
        y, x = divmod(c, W)
        if not ok(y, x, empty=False):
            continue
        for d, (dy, dx) in enumerate(DIRS):
            site = ((y, x), d, (y + dy, x + dx))
            if ok(y + dy, x + dx) and _bench_ok(cfg, params, warm, site):
                return list(sites) + [site], len(sites)
    return list(sites), None


def trials(cfg, params, r: int, programs: list, n_sites: int, bench: int | None = None) -> list[dict]:
    """The trial library, in the fixed order tried.

    Part 1 (the N13 library, unchanged, so every world it admitted stays admitted): site, preheat, regulator (None,
    then each matter species a candidate reads, 2 units in the lab cell), spark (with excitation chemistry).
    Part 2 (N15, appended): manipulations of the other quantities the candidates read, learner actions only:
      * neighbour-cell loading (2 or 5 units of a species read as a neighbour sum, into NB next to the lab cell);
      * a bonded configuration (a high-affinity species loaded into NB, then ATTACH L-NB twice) when a candidate
        reads bonds;
      * excitation: an excitable species loaded into L (then ACTIVATE L) or into NB (then ACTIVATE NB) when a
        candidate reads excitation and the excitation layer is on;
      * neighbour heating (12 APPLY_HEAT into NB) when a candidate reads neighbour heat;
      * own-cell amounts 1 and 5 (and 3, 8 at the first site) of each species read in the lab cell;
      * heat profiles: preheats 4 / 12 / 30, a fast ramp (two APPLY_HEAT per MEASURE) and cooling (preheat 20 / 30,
        then only MEASURE)."""
    K = cfg.chemistry.n_species
    regs = sorted({k for prog in programs for k, _ in law.reads(prog, K)})
    sparks = (False, True) if (cfg.m2.excitation and cfg.m2.ex_chem) else (False,)
    out = [{"site": si, "preheat": ph, "regulator": reg, "spark": sp}
           for reg in [None] + regs for sp in sparks for ph in PREHEAT for si in range(n_sites)]
    reads = _field_reads(programs, K)
    nsum_m = sorted({k for fam, k, ns in reads if fam == "matter" and ns})
    own_m = sorted({k for fam, k, ns in reads if fam == "matter" and not ns})
    if bench is not None:
        for j in nsum_m:
            for amt in (2, 5):
                for ph in (0, 8):
                    out.append({"site": bench, "preheat": ph, "regulator": j, "amount": amt, "where": "nbr"})
        if cfg.m2.bonds and any(fam == "bond" for fam, _, _ in reads):
            b = int(np.argmax(np.asarray(params["species_bond_aff"])))
            for ph in (0, 8):
                out.append({"site": bench, "preheat": ph, "regulator": b, "amount": 3, "where": "nbr", "bond": True})
        if cfg.m2.excitation and any(fam == "excite" for fam, _, _ in reads):
            e = int(np.argmax(np.asarray(params["species_excit"])))
            for ph in (8, 20):
                out.append({"site": bench, "preheat": ph, "regulator": e, "amount": 3, "where": "lab", "spark": True})
                out.append({"site": bench, "preheat": ph, "regulator": e, "amount": 3, "where": "nbr",
                            "spark": "nbr"})
        if any(fam == "heat" and ns for fam, _, ns in reads):
            for ph in (0, 8):
                out.append({"site": bench, "preheat": ph, "regulator": None, "nbr_heat": 12})
    for j in own_m:
        for amt in (1, 5):
            for ph in (0, 8):
                for si in range(n_sites):
                    out.append({"site": si, "preheat": ph, "regulator": j, "amount": amt, "where": "lab"})
        for amt in (3, 8):
            out.append({"site": 0, "preheat": 0, "regulator": j, "amount": amt, "where": "lab"})
    # heat profiles: other preheats, a fast ramp, and cooling (preheat, then only MEASURE)
    for ph in (4, 12, 30):
        for si in range(n_sites):
            out.append({"site": si, "preheat": ph, "regulator": None, "ramp": "up"})
    for si in range(n_sites):
        out.append({"site": si, "preheat": 0, "regulator": None, "ramp": "fast"})
        for ph in (20, 30):
            out.append({"site": si, "preheat": ph, "regulator": None, "ramp": "none"})
    return out


def trial_kind(trial: dict) -> str:
    """A label for reports (no species, no program text)."""
    if trial.get("bond"):
        return "bonded_neighbour"
    if trial.get("spark") == "nbr":
        return "neighbour_spark"
    if trial.get("nbr_heat"):
        return "neighbour_heat"
    if trial.get("where") == "nbr":
        return "neighbour_load"
    if trial.get("amount") is not None:
        return "lab_amount" + ("_spark" if trial.get("spark") else "")
    if trial.get("ramp") is not None:
        return {"up": "heat_profile", "fast": "fast_ramp", "none": "cooling"}[trial["ramp"]]
    return ("regulator" if trial["regulator"] is not None else "base") + ("_spark" if trial["spark"] else "")


def plan(cfg, params, r: int, trial: dict) -> tuple[dict, list[int]]:
    """(kit, actions) of one trial for target r (open loop, TRIAL_TICKS learner actions): optional preheat of L,
    the neighbour block when the trial uses NB (TURN_L, MOVE to PA, TURN_R to face NB, heat / load / spark NB, back
    to P facing L), then as many reactant sets as fit (up to MAX_SETS, with the catalyst and a lab-cell regulator),
    ATTACH L-NB (bonded trials), ACTIVATE L (spark trials), and (APPLY_HEAT, MEASURE(product)) cycles."""
    reac = np.asarray(params["rx_reactants"])[r]
    prod = np.asarray(params["rx_products"])[r]
    cat = int(np.asarray(params["rx_catalyst"])[r])
    heat = schema.a_heat(cfg)
    reg, amt = trial["regulator"], int(trial.get("amount", 2))
    where = trial.get("where", "lab")
    extra = (1 if cat != -1 else 0) + (amt if reg is not None else 0)
    sets = max(1, min(MAX_SETS, (cfg.carry_cap - extra) // max(1, int(reac.sum()))))
    kit: dict = {}
    acts = [heat] * int(trial["preheat"])

    def load(k, n):
        kit[k] = kit.get(k, 0) + n
        acts.extend([schema.a_release(cfg, k)] * n)

    nbr = where == "nbr" or trial.get("spark") == "nbr" or trial.get("nbr_heat")
    if nbr:
        acts += [schema.A_TURN_L, schema.A_MOVE, schema.A_TURN_R]      # to PA, facing NB
        acts += [heat] * int(trial.get("nbr_heat", 0))
        if reg is not None and where == "nbr":
            load(int(reg), amt)
        if trial.get("spark") == "nbr":
            acts.append(schema.a_activate(cfg))
        acts += [schema.A_TURN_R, schema.A_MOVE, schema.A_TURN_L]      # back to P, facing L
    for k in range(cfg.chemistry.n_species):
        if reac[k]:
            load(k, int(reac[k]) * sets)
    if cat != -1:
        load(cat, 1)
    if reg is not None and where == "lab":
        load(int(reg), amt)
    if trial.get("bond"):
        acts += [schema.a_attach(cfg, 0)] * 2                           # L - NB (NB is left of L from P)
    if trial.get("spark") is True:
        acts.append(schema.a_activate(cfg))
    meas = schema4.a_measure(cfg, 1 + int(np.argmax(prod)))
    ramp = trial.get("ramp", "up")
    while len(acts) < TRIAL_TICKS:
        if ramp == "none":
            acts.append(meas)                                           # cooling: measure only
        elif ramp == "fast":
            acts.append(meas if (len(acts) % 3 == 2 or len(acts) == TRIAL_TICKS - 1) else heat)
        else:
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
        s, ev = ref.step(cfg, params, s, a, utter=silence, noise_key=GATE_NOISE_KEY)
        out.append(tuple(int(v) for v in s["agent_reading"][0]) if int(ev["measure_q"][0]) >= 0 else None)
    return tuple(out), e0 - int(s["agent_energy"][0])


def with_program(params, r: int, program) -> dict:
    p = dict(params)
    bc = np.array(params["rx_cond"], copy=True)
    bc[r] = program
    p["rx_cond"] = bc
    return p


def trial_library(cfg, params, r: int, k: int, warm, sites):
    """(alternatives, library, sites incl. a bench site, bench index) of target r: what ``identifiable`` and the
    Track D re-runs use (deterministic in the world)."""
    alts = alternatives(cfg, params, r, k)
    sites_ext, bench = bench_sites(cfg, params, warm, sites)
    lib = trials(cfg, params, r, [np.asarray(params["rx_cond"])[r]] + alts, len(sites), bench)
    return alts, lib, sites_ext, bench


def identifiable(cfg, params, state0, k: int | None = None) -> dict:
    """The N13 gate for one world: {"ok", "targets": [{target, n_alternatives, distinguished, trials, ...}]}.

    Per target, trials are taken first-fit from the library (as N13): a trial is selected when it separates some
    still unseparated alternative from the target (different MEASURE outcome; only unseparated alternatives are
    simulated) and the selection stays within T_id ticks and E_id energy (energy = what the experimenter spends in
    the target's run). Trials are independent rebuilds of the lab (replication is rebuilding, 3.7). Library part 1 is
    the N13 library in its original order, so every target N13 passed passes with the same selection. Reports carry
    counts and trial kinds only (no species, no program text)."""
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
    full_ok = True
    for r in tl:
        alts, lib, sites_ext, bench = trial_library(cfg, params, r, k, warm, sites)
        tr = {"target": int(r), "n_alternatives": len(alts), "distinguished": 0, "trials": [], "trials_tried": 0,
              "library_size": len(lib), "bench_site": bench is not None}
        if len(alts) < k:
            tr["reason"] = "alternatives_exhausted"
            full_ok = False
            rep["targets"].append(tr)
            continue
        alt_params = [with_program(params, r, a) for a in alts]
        left = set(range(k))
        ticks = energy = 0
        for idx, trial in enumerate(lib):
            if not left or ticks + TRIAL_TICKS > m4.ident_ticks:
                break
            kit, acts = plan(cfg, params, r, trial)
            if sum(kit.values()) > cfg.carry_cap:
                continue
            tr["trials_tried"] += 1
            s = lab_state(cfg, params, warm, sites_ext[trial["site"]], kit)
            truth, spent = run(cfg, params, s, acts)
            if energy + spent > m4.ident_energy:
                continue
            new = {j for j in left if run(cfg, alt_params[j], s, acts)[0] != truth}
            if new:
                left -= new
                ticks += TRIAL_TICKS
                energy += spent
                tr["trials"].append({"index": int(idx), "kind": trial_kind(trial), "separated": len(new)})
        tr["distinguished"] = k - len(left)
        tr["ticks"], tr["energy"] = ticks, energy
        if left:
            tr["reason"] = "not_distinguished"
            full_ok = False
        rep["targets"].append(tr)
    rep["ok"] = full_ok
    if not full_ok:
        rep.setdefault("reason", "not_identifiable")
    return rep


# ---------------------------------------------------------------- measurement (development seeds only)
def _measure_one(args):
    name, seed, admission = args
    from . import admission as adm
    from . import world
    from .families4 import family_config
    cfg = family_config(name)
    p = world.generate(cfg, seed)
    s0 = world.initial_state(cfg, p, seed)
    g = identifiable(cfg, p, s0)
    row = {"family": name, "seed": int(seed), "gate": bool(g["ok"]), "reason": g.get("reason"),
           "targets": [{k: t.get(k) for k in ("distinguished", "trials_tried", "library_size", "reason")} |
                       {"kinds": [x["kind"] for x in t.get("trials", [])]} for t in g["targets"]]}
    if admission:
        rep = adm.admit(cfg, p, s0)
        row["admitted"] = bool(rep["admitted"])
        row["admission_reasons"] = rep["reasons"]
    return row


def measure(families, n: int, workers: int = 8, admission: bool = True, tag: str = "gate-dev/v2") -> dict:
    """Gate and full-admission pass rates with Wilson 95% intervals on fresh development seeds."""
    import multiprocessing as mp
    from ..evalx.stats import proportion_ci
    from .families4 import dev_seeds
    jobs = [(f, s, admission) for f in families for s in dev_seeds(f, n, tag)]
    with mp.get_context("spawn").Pool(workers) as pool:
        rows = pool.map(_measure_one, jobs, chunksize=1)
    out = {"n_per_family": n, "seed_tag": tag, "families": {}, "rows": rows}
    for f in families:
        fr = [r for r in rows if r["family"] == f]
        e = {"gate": proportion_ci(sum(r["gate"] for r in fr), len(fr))}
        if admission:
            e["full_admission"] = proportion_ci(sum(r["admitted"] for r in fr), len(fr))
        out["families"][f] = e
    return out


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["M4-thermal", "M4-regulatory", "M4-mixed"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-admission", action="store_true")
    ap.add_argument("--tag", default="gate-dev/v2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = measure(a.families, a.n, a.workers, not a.no_admission, a.tag)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print(json.dumps(res["families"], indent=1))
