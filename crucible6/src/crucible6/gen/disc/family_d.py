"""Family D: functional artifacts (RECOVERY_DIRECTIVE 9; DISCOVERY_DIRECTIVE Part I). Worlds in which a persistent,
agent-constructed arrangement causes a useful physical consequence that the world does not produce without it.
Generator / evaluator side only: the learner never receives the family, the type, the record, the plan or the
verdict.

Every type is a SELECTION over existing primitives (``gen.chemistry`` species and atom-conserving candidate
reactions, the v1 transition, and for the construction type the contract v2 layers with the existing v2 draws and one
condition program picked from the law-expression language v2.1). Nothing in ``ref`` / ``jaxb`` / ``gen/*.py`` is
changed, so ``env.pool.generator_source_hash`` is unchanged.

Physics audit (which functional properties the existing physics supports; docs/LEARNABILITY.md section 8):
  controlled reactions   YES  (cell reactions run where an arrangement puts their reactants / catalyst / heat)
  controlled heat        YES  (a lit fuel bed delivers heat at delta_e per tick; plain heating delivers at most
                               heat_units = 8 per agent per tick) -> type ``hearth``
  conduction (heat)      WEAK (species add at most 12 to a cell's conductance of 8; edge g = min of both cells)
  conduction (signal)    v2   (excitation along bonds; needs warm wire cells; E5g-limited in generated worlds)
  containment            v2, WEAK (bonded cells are walls for MOBILE matter, which flows only between cells
                               differing by >= 16-32 units: irrelevant at deposit scale)
  construction-gated     v2   (a reaction whose hidden L15 condition reads the cell's bond degree runs only inside
  reactions                    an agent-built bonded structure) -> type ``vessel``
  storage                v2, WEAK (DETACH returns bond energy to the agent: a lossy store; not built here)
  transport              v2   (PUSH moves loose cells and bonded components <= 8 cells; not built here)
  insulation             NO   (matter only ADDS conductance; nothing an agent can build lowers it; ROCK cannot be
                               made) -> not built; a new primitive would be needed (design note in LEARNABILITY 8)

Types (``MTYPES``):

* ``hearth`` (v1 profile, 2 laws) -- controlled heat / coupled energy conversion.
  Law 0 (bed fuel B): B -> products, exothermic (delta_e >= 32), activation T_B in [16, 40] (ignitable by a few
  APPLY_HEATs). Law 1 (high-temperature process X): X -> P (delta_e >= -30), activation T_X chosen per world ABOVE
  the highest heat that both agents together reach by heating any X deposit where it lies with their initial
  energy, and BELOW the heat a lit bed of B placed into an X cell reaches (both measured by privileged probes with
  law 1 made inert). B and X deposits lie >= 3 cells apart, so lighting B where it lies does not reach X.
  The artifact: B fuel CARRIED INTO a cell holding X (a fuel bed), lit. Its function: X converts in that cell.
* ``vessel`` (v2 profile, 1 law) -- construction-gated reaction (a structure creates the conditions for a
  reaction). Law 0: X -> P (delta_e >= 0, activation 0) with the hidden L15 condition ``bond degree of the cell >=
  k_b`` (k_b in {1, 2}): X converts only in a cell that is part of a bonded structure. No bond exists at the start
  (the generator never places structures; only ATTACH makes bonds). An immobile, reaction-inert glue species G whose
  drawn bond affinity lets two glued cells bond (the "inert immobile structural material" that E5g found scarce) is
  planted >= 2 cells away from every X deposit. The artifact: glue carried into an X cell and a neighbour, bonded
  by ATTACH (k_b times). Its function: X converts there, and any X brought there later converts too.

Admission (each requested seed walks deterministically to the first admitted world):
  (S)  static: the seed's species / candidates (and drawn v2 laws) offer the type's roles, in the split's region;
  (L)  layout: deposits fit with the separations above in the agents' connected region;
  (P)  hearth only: the threshold window [direct peak + 6, bed peak - 6] is non-empty;
  (D1) closed without agents: no reaction fires in ``horizon`` no-agent ticks;
  (D2) reachable: the privileged plan (build, then use) succeeds from state0 for some slot; its control (the
       construction actions replaced by WAIT) and the type's NO-ARTIFACT controls do not (hearth: heating the X cell
       without the bed; lighting each bed-fuel deposit where it lies. vessel: glue placed but not bonded; k_b = 2:
       a single ATTACH);
  (D3) functional: at the checkpoint right after construction, the artifact passes the D6-21 placebo-distribution
       test (``functional.verify``): removing it (hearth: the placed bed fuel; vessel: unbond) changes the target
       reaction's firings over the next 48 ticks (open loop) by more than K = 8 matched loose-matter placebo
       removals + 2, with a clean null removal and exact invariants in every branch.
"""
from __future__ import annotations

import numpy as np

from ... import rng, schema
from ...schema import A_WAIT, DIRS, TERRAIN_ROCK
from ..draws import Draws
from . import common as C
from .family_a import closed_without_agents

MTYPES = ("hearth", "vessel")
FAMILIES_D = tuple(f"D-{t}" for t in MTYPES)
PROFILE = {"hearth": "v1", "vessel": "v2"}
MAX_TRIES = 512

DE_BED_MIN = 32            # bed fuel: delta_e per firing at least this (4x a plain APPLY_HEAT per tick)
DE_PROC_MIN = -30          # process: endothermic by at most this
T_BED = (16, 40)           # bed ignition threshold (2-5 APPLY_HEATs)
BED_UNITS = 8              # units of bed fuel the privileged plan carries into the X cell
T_MARGIN = 6               # T_X lies >= this above the direct bound and below the bed peak
SEP_HEARTH = 3             # Chebyshev distance between bed-fuel and process deposits >= this
SEP_VESSEL = 2             # Chebyshev distance between glue and X deposits >= this
FIRINGS_MIN = 4            # the artifact's X cell holds at least this many reactant sets (functional effect floor)
WAIT_USE = 48              # ticks the privileged plan waits for the function after construction
REL_OFFSET = (3, 0, 1)     # ATTACH(rel): the bonded neighbour g = f + DIRS[(d + REL_OFFSET[rel]) % 4]


def config(mtype: str):
    return C.disc_config(PROFILE[mtype])


# ================================================================================================ shared helpers
def _single(chem, ci) -> int | None:
    nz = np.flatnonzero(chem.reac[ci])
    return int(nz[0]) if len(nz) == 1 else None


def _comp(chem, k) -> list:
    return [int(v) for v in chem.comp[k]]


def _side(chem, vec) -> list:
    return sorted([[_comp(chem, int(k)), int(vec[k])] for k in np.flatnonzero(vec)])


def _reach(cfg, state) -> np.ndarray:
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    return reach


def _cheb_mask(cells, H, W, r) -> np.ndarray:
    """Cells within Chebyshev distance < r of any of ``cells``."""
    m = np.zeros((H, W), bool)
    for (y, x) in cells:
        m[max(0, y - r + 1): y + r, max(0, x - r + 1): x + r] = True
    return m


def plant_groups(cfg, state, seed, groups, region, mass) -> dict:
    """Plant deposit groups in order. ``groups`` = [(species, n_cells, lo, hi, avoid_species, sep)]: each deposit is a
    distinct cell of ``region`` (no agent, not already used, and at Chebyshev distance >= sep from every deposit of
    the species in ``avoid_species``); units in [lo, hi]. One draw stream (phase PH_D_LAYOUT). Returns {species:
    [(y, x, units)]}; raises GenerationReject when a group does not fit or a deposit cell is solid."""
    d = Draws(seed, rng.STREAM_GEN, C.PH_D_LAYOUT)
    H, W = cfg.height, cfg.width
    used = np.zeros((H, W), bool)
    for (y, x) in state["agent_pos"]:
        used[int(y), int(x)] = True
    out: dict = {}
    for (k, n, lo, hi, avoid, sep) in groups:
        ok = region & ~used
        for a in avoid:
            if out.get(a):
                ok &= ~_cheb_mask([(y, x) for (y, x, _) in out[a]], H, W, sep)
        cells = [int(c) for c in np.flatnonzero(ok.reshape(-1))]
        if len(cells) < n:
            raise C.GenerationReject("deposits: region too small")
        for i in d.sample(len(cells), n):
            y, x = divmod(cells[i], W)
            u = d.between(int(lo), int(hi))
            state["cell_matter"][y, x, int(k)] += u
            used[y, x] = True
            out.setdefault(int(k), []).append((y, x, u))
    if np.any((state["cell_matter"].astype(np.int64) @ np.asarray(mass).astype(np.int64)) >= cfg.solid_mass):
        raise C.GenerationReject("deposits: a deposit cell is solid")
    return out


MIN_DEPOSIT_CELLS = 12     # loose matter enough for K = 8 matched placebos after construction (D6-21)


def filler_groups(distractors, n_planned, d: Draws, extra) -> list:
    """Deposit groups that bring the world to MIN_DEPOSIT_CELLS deposit cells: up to 3 deposits (1-8 units) of each
    distractor species (inert: in no law), then extra deposits of ``extra`` = (species, lo, avoid, sep). The loose
    matter is what the D6-21 placebos remove (it never takes part in the artifact's function)."""
    out, n = [], int(n_planned)
    for k in distractors:
        c = min(3, max(0, MIN_DEPOSIT_CELLS - n))
        if c:
            out.append((int(k), c, 1, 8, (), 0))
            n += c
    if n < MIN_DEPOSIT_CELLS:
        k, lo, avoid, sep = extra
        out.append((int(k), MIN_DEPOSIT_CELLS - n, int(lo), 8, tuple(avoid), int(sep)))
    return out


def _inert(params, r) -> dict:
    q = {k: np.array(v, copy=True) for k, v in params.items()}
    q["rx_activation"][r] = C.INERT_ACTIVATION
    return q


def _deposit_record(deposits) -> dict:
    return {str(k): [list(map(int, v)) for v in vs] for k, vs in deposits.items()}


# ================================================================================================ probes (privileged)
def two_agent_direct_peak(cfg, params, state, cell, energy=None, horizon=None) -> int | None:
    """PRIVILEGED PROBE (feasibility reference): both agents walk to face ``cell`` from different sides (one after
    the other, the other WAITing), then both APPLY_HEAT every tick until their energy runs out or the horizon ends.
    Returns the highest heat of ``cell`` (None if it cannot be faced). Run with the process law made inert."""
    from ... import ref
    from .controllers import facing_poses, passable, plan_to
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    if energy is not None:
        s["agent_energy"][:] = int(energy)
    A = cfg.n_agents
    T = int(cfg.horizon if horizon is None else horizon)
    t, taken = 0, []
    heat_id = schema.a_heat(cfg)
    for j in range(A):
        others = [tuple(int(v) for v in s["agent_pos"][i]) for i in range(A) if i != j]
        ok = passable(cfg, params, s, others)
        y, x = (int(v) for v in s["agent_pos"][j])
        ok[y, x] = True
        goals = {g for g in facing_poses(ok, cell, own=(y, x)) if (g[0], g[1]) not in taken}
        start = (y, x, int(s["agent_dir"][j]))
        if start not in goals:
            acts, _ = plan_to(cfg, ok, start, goals)
            if acts is None:
                if j == 0:
                    return None
                continue                                 # a second facing pose may not exist: one agent heats
            for a in acts:
                aa = np.full(A, A_WAIT, np.int32)
                aa[j] = a
                s, _ = ref.step(cfg, params, s, aa)
                t += 1
        taken.append((int(s["agent_pos"][j][0]), int(s["agent_pos"][j][1])))
    best = int(s["cell_heat"][cell])
    while t < T and np.any((s["agent_alive"] > 0) & (s["agent_energy"] > cfg.heat_units)):
        s, _ = ref.step(cfg, params, s, np.full(A, heat_id, np.int32))
        t += 1
        best = max(best, int(s["cell_heat"][cell]))
    return best


# ================================================================================================ hearth
def _hearth_pairs(chem) -> list:
    beds, procs = [], []
    for ci in range(len(chem.cands)):
        k = _single(chem, ci)
        if k is None:
            continue
        de, c = int(chem.delta_e[ci]), int(chem.reac[ci].sum())
        if de >= DE_BED_MIN and c <= 2:
            beds.append(ci)
        if de >= DE_PROC_MIN and c <= 2:
            procs.append(ci)
    out = []
    for cb in beds:
        B = _single(chem, cb)
        for cx in procs:
            X = _single(chem, cx)
            if X == B or chem.prod[cb][X] > 0 or chem.prod[cx][B] > 0:
                continue
            out.append((cb, cx))
    return out


def design_hearth(cfg, seed, region, pair_ok=None):
    """``pair_ok(chem, cb, cx)`` (family F with pre-emption): only (bed, process) pairs it accepts are drawn from;
    None keeps family D's draw unchanged."""
    chem = C.base_chemistry(cfg, seed)
    pairs = _hearth_pairs(chem)
    if pair_ok is not None:
        pairs = [pr for pr in pairs if pair_ok(chem, *pr)]
    if not pairs:
        raise C.GenerationReject("static: no bed / process pair")
    d = Draws(seed, rng.STREAM_GEN, C.PH_D)
    cb, cx = pairs[d.below(len(pairs))]
    B, X = _single(chem, cb), _single(chem, cx)
    T_B = d.between(*T_BED)
    K = cfg.chemistry.n_species
    P = [int(k) for k in np.flatnonzero(chem.prod[cx])]
    Q = [int(k) for k in np.flatnonzero(chem.prod[cb])]
    sig = {"family": "D", "mtype": "hearth", "bed": {"reactants": _side(chem, chem.reac[cb]),
                                                     "products": _side(chem, chem.prod[cb]), "band": T_B // 8},
           "process": {"reactants": _side(chem, chem.reac[cx]), "products": _side(chem, chem.prod[cx])}}
    reg = C.region_of(sig)
    if region is not None and reg != region:
        raise C.GenerationReject("region")
    used = {B, X, *P, *Q}
    others = [k for k in range(K) if k not in used]
    distract = [others[i] for i in d.sample(len(others), min(len(others), 2))] if others else []
    return chem, {"cb": cb, "cx": cx, "B": B, "X": X, "P": P, "Q": Q, "T_B": T_B, "de_B": int(chem.delta_e[cb]),
                  "de_X": int(chem.delta_e[cx]), "c_B": int(chem.reac[cb][B]), "c_X": int(chem.reac[cx][X]),
                  "signature": sig, "region": reg, "distractors": distract}


def hearth_plan(m, bed_cell, units=BED_UNITS, wait=WAIT_USE) -> list:
    return [("grasp", m["B"], units), ("face_cell", list(bed_cell)), ("release", m["B"], units),
            ("ignite", 0, 12), ("wait", wait)]


def _run_until_release(cfg, params, state, rec, slot, plan, energy=None, horizon=None):
    """Run the plan's stages up to and including its last 'release' stage (construction); returns (run, rest, ok)."""
    from .controllers import Run, run_plan
    i_rel = max(i for i, st in enumerate(plan) if st[0] in ("release", "attach"))
    run = Run(cfg, params, state, rec, slot, energy=energy, horizon=horizon)
    res = run_plan(run, [tuple(x) for x in plan[: i_rel + 1]])
    return run, plan[i_rel + 1:], res["stage"] == "done"


def hearth_bed_peak(cfg, params, state, m, bed_cell, slot, ip: int = 1) -> tuple:
    """PRIVILEGED PROBE: the privileged hearth plan with the process law (index ``ip``) inert; the highest heat of the
    bed cell from the moment the bed is built to the end of the wait. Returns (peak or None, units placed)."""
    from .controllers import run_plan
    q = _inert(params, ip)
    R = int(np.asarray(params["rx_reactants"]).shape[0])
    rec = {"detector": {"kind": "cell_firing", "reaction": ip}, "laws": [{}] * R, "n_reactions": R}
    plan = hearth_plan(m, bed_cell)
    run, rest, ok = _run_until_release(cfg, q, state, rec, slot, plan)
    placed = int(run.s["cell_matter"][tuple(bed_cell)][m["B"]])
    if not ok or placed < m["c_B"]:
        return None, placed
    best = int(run.s["cell_heat"][tuple(bed_cell)])
    from .controllers import Run  # noqa: F401
    for st in rest:
        if st[0] == "wait":
            for _ in range(int(st[1])):
                if run.done():
                    break
                run.step(A_WAIT)
                best = max(best, int(run.s["cell_heat"][tuple(bed_cell)]))
        else:
            run_plan(run, [tuple(st)])
            best = max(best, int(run.s["cell_heat"][tuple(bed_cell)]))
    return best, placed


def _mixing_options(chem, products, exclude) -> list:
    out = []
    for ci in range(len(chem.cands)):
        reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
        nz = [int(k) for k in np.flatnonzero(reac)]
        if len(nz) != 2 or int(reac.sum()) != 2 or de < 0:
            continue
        for I in products:
            if I in nz:
                Y = [k for k in nz if k != I][0]
                P2 = [int(k) for k in np.flatnonzero(prod)]
                if Y in exclude or I == Y or any(k in exclude for k in P2):
                    continue
                out.append({"ci": int(ci), "I": int(I), "Y": int(Y), "P2": P2, "de": de})
    return out


def _preempt_options(chem, X, c_X, de_X, cx, exclude, same_units: bool) -> list:
    out = []
    for ci in range(len(chem.cands)):
        if ci == cx:
            continue
        reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
        nz = [int(k) for k in np.flatnonzero(reac)]
        if nz != [int(X)] or de < min(int(de_X), 0):
            continue
        if (int(reac[X]) != int(c_X)) if same_units else (int(reac[X]) > int(c_X)):
            continue
        P = [int(k) for k in np.flatnonzero(prod)]
        if any(k in exclude for k in P):
            continue
        out.append({"ci": int(ci), "Z": P, "de": de, "units": int(reac[X])})
    return out


def extension_options(chem, X, c_X, de_X, cx, products, exclude, same_units: bool) -> list:
    """Family F with pre-emption: every (law on the product, pre-empting law of X) pair; see ``preempting_law``."""
    out = []
    for ext in _mixing_options(chem, products, exclude):
        for dec in _preempt_options(chem, X, c_X, de_X, cx, {ext["I"], ext["Y"], *ext["P2"]}, same_units):
            out.append((ext, dec))
    return out


def mixing_on_product(chem, products, exclude, d: Draws):
    """Family F extension: a mixing law I + Y -> P2 (delta_e >= 0, activation 0) on one of ``products`` (I), with a
    co-reactant Y outside ``exclude`` whose products avoid ``exclude``; None if the seed has none."""
    out = []
    for ci in range(len(chem.cands)):
        reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
        nz = [int(k) for k in np.flatnonzero(reac)]
        if len(nz) != 2 or int(reac.sum()) != 2 or de < 0:
            continue
        for I in products:
            if I in nz:
                Y = [k for k in nz if k != I][0]
                P2 = [int(k) for k in np.flatnonzero(prod)]
                if Y in exclude or I == Y or any(k in exclude for k in P2):
                    continue
                out.append({"ci": int(ci), "I": int(I), "Y": int(Y), "P2": P2, "de": de})
    return out[d.below(len(out))] if out else None


def preempting_law(chem, X: int, c_X: int, de_X: int, cx: int, exclude, d: Draws):
    """Family F invention types (lead ruling (c), R1 round 2): a second law of X, ``X (c_X units) -> Z``, to be listed
    BEFORE the law it pre-empts, so that an agent's REACT on carried X always applies it (v1: the lowest applicable
    index, so any c <= c_X units of X pre-empt; v2 L14: the largest reactant total, ties by the lowest index, so
    exactly c_X units). delta_e >= min(de_X, 0), so whenever the pre-empted law is energetically applicable this one
    is too (always, if it is exothermic). Its products avoid
    ``exclude`` (the intermediate the invention must make, and the deeper law's species). Inert in cells (activation
    INERT_ACTIVATION). None if the seed has no such second decomposition of X."""
    out = _preempt_options(chem, X, c_X, de_X, cx, exclude, same_units=True)
    return out[d.below(len(out))] if out else None


def embodied_closed(cfg, params, state0, X: int, c_X: int, r_pre: int) -> dict:
    """Admission check of the pre-emption: an agent carrying n units of X (n = c_X .. 2 c_X + 1 and the carry cap,
    alone or together with one unit of every other species) at energy 1, its initial energy and the cap, that
    REACTs, never applies law ``r_pre`` (``rx_agent_count[r_pre] == 0``) on the reference simulator."""
    from ... import ref, schema
    K = cfg.chemistry.n_species
    cases, bad = 0, []
    react = schema.a_react(cfg)
    for n in sorted({c_X, c_X + 1, 2 * c_X, 2 * c_X + 1, cfg.carry_cap - K}):
        for extra in (False, True):
            for e in (1, cfg.agent_energy_init, cfg.agent_energy_cap):
                s = {k: np.array(v, copy=True) for k, v in state0.items()}
                s["agent_carry"][0] = 0
                s["agent_carry"][0, X] = n
                if extra:
                    for k in range(K):
                        if k != X:
                            s["agent_carry"][0, k] = 1
                s["agent_energy"][0] = e
                acts = np.full(cfg.n_agents, A_WAIT, np.int32)
                acts[0] = react
                _, ev = ref.step(cfg, params, s, acts)
                cases += 1
                if int(np.asarray(ev["rx_agent_count"])[r_pre]) > 0:
                    bad.append({"carry_x": int(n), "extra": extra, "energy": int(e)})
    return {"ok": not bad, "cases": cases, "violations": bad}


def build_hearth(cfg, seed, split="train", extend: bool = False, preempt: bool = False):
    """``extend`` (family F-hearth): a further law, I + Y -> P2 on the process product I (``mixing_on_product``), with
    deposits of Y; the plan then hands Y to the processed cell and the primary manifestation is that law.
    ``preempt`` (family F-hearth, lead ruling (c)): a pre-empting law of X (``preempting_law``) listed at index 1,
    before the process (index 2), so the process product is obtainable only in a cell (the hearth), never by REACT."""
    from .controllers import privileged
    ip = 2 if preempt else 1                              # index of the process law

    def opts(chem, cb, cx):
        B, X = _single(chem, cb), _single(chem, cx)
        Q = [int(k) for k in np.flatnonzero(chem.prod[cb])]
        P = [int(k) for k in np.flatnonzero(chem.prod[cx]) if k not in Q]
        return extension_options(chem, X, int(chem.reac[cx][X]), int(chem.delta_e[cx]), cx, P, {B, X, *Q},
                                 same_units=False)
    chem, m = design_hearth(cfg, seed, C.REGION_OF_SPLIT[split],
                            pair_ok=(lambda ch, cb, cx: bool(opts(ch, cb, cx))) if (preempt and extend) else None)
    ext = None
    if preempt and extend:
        o = opts(chem, m["cb"], m["cx"])
        ext, dec0 = o[Draws(seed, rng.STREAM_GEN, C.PH_F + 2).below(len(o))]
        m["distractors"] = [k for k in m["distractors"] if k not in (ext["Y"], ext["I"], *ext["P2"], *dec0["Z"])]
    if extend and ext is None:
        # I must come from the process only: a product of the bed fuel would open the next law without the hearth
        ext = mixing_on_product(chem, [k for k in m["P"] if k not in m["Q"]], {m["B"], m["X"], *m["Q"]},
                                Draws(seed, rng.STREAM_GEN, C.PH_F))
        if ext is None:
            raise C.GenerationReject("static: no law on the process product")
        m["distractors"] = [k for k in m["distractors"] if k not in (ext["Y"], ext["I"], *ext["P2"])]
    dec = None
    if preempt:
        if extend:
            dec = dec0
        else:
            dec = preempting_law(chem, m["X"], m["c_X"], m["de_X"], m["cx"], set(m["P"]),
                                 Draws(seed, rng.STREAM_GEN, C.PH_F + 1))
        if dec is None:
            raise C.GenerationReject("static: no pre-empting law of X")
        m["distractors"] = [k for k in m["distractors"] if k not in dec["Z"]]
    # law rows: 0 bed (activation T_B), [1 pre-empting law (inert in cells)], ip process (activation set after the
    # probes; inert meanwhile), [ip + 1 the law on the process product]
    picks, acts = [m["cb"]], [m["T_B"]]
    if dec:
        picks, acts = picks + [dec["ci"]], acts + [C.INERT_ACTIVATION]
    picks, acts = picks + [m["cx"]], acts + [C.INERT_ACTIVATION]
    if ext:
        picks, acts = picks + [ext["ci"]], acts + [0]
    rx = C.reaction_rows(chem, picks, acts, [-1] * len(picks), cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = _reach(cfg, state)
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    nX = d.between(2, 3)
    groups = [(m["B"], 3, max(4, m["c_B"]), 8, (), 0),
              (m["X"], nX, FIRINGS_MIN * m["c_X"], 8, (m["B"],), SEP_HEARTH)]
    if ext:
        groups.append((ext["Y"], 2, 2, 8, (), 0))
        nX += 2
    groups += filler_groups(m["distractors"], 3 + nX, d, extra=(m["X"], FIRINGS_MIN * m["c_X"], (m["B"],),
                                                                  SEP_HEARTH))
    deposits = plant_groups(cfg, state, seed, groups, reach, params["species_mass"])
    if sum(u for (_, _, u) in deposits[m["B"]]) < BED_UNITS:
        raise C.GenerationReject("deposits: too little bed fuel")
    state = C.ordered_state(cfg, C.strip_private(state))
    xcells = [(y, x) for (y, x, _) in deposits[m["X"]]]
    bed_cell = max(deposits[m["X"]], key=lambda v: (v[2], -v[0], -v[1]))[:2]
    # (P) the threshold window, from privileged probes with the process law inert
    q = _inert(params, ip)
    direct = [two_agent_direct_peak(cfg, q, state, c) for c in xcells]
    direct = [v for v in direct if v is not None]
    if not direct:
        raise C.GenerationReject("P: no X deposit can be faced")
    p_direct = max(direct)
    peaks = [hearth_bed_peak(cfg, params, state, m, bed_cell, j, ip) for j in range(cfg.n_agents)]
    p_bed = max((p for p, _ in peaks if p is not None), default=None)
    if p_bed is None:
        raise C.GenerationReject("P: the bed cannot be built")
    lo, hi = max(p_direct + T_MARGIN, m["T_B"] + 1, -m["de_X"]), p_bed - T_MARGIN
    if lo > hi:
        raise C.GenerationReject("P: empty threshold window")
    T_X = Draws(seed, rng.STREAM_GEN, C.PH_D + 16).between(lo, hi)
    params["rx_activation"][ip] = T_X
    plan = hearth_plan(m, bed_cell)
    i_built = 2                                         # plan stage index of the last construction stage
    if ext:
        plan = [("grasp", ext["Y"], 1)] + plan[:-1] + [("wait_until", [ext["I"]], WAIT_USE), ("release", ext["Y"], 1),
                                                       ("wait", 8)]
        i_built = 3
    B, X = m["B"], m["X"]
    laws = [{"reaction": 0, "reactants": C.species_dict(chem.reac[m["cb"]]), "products": C.species_dict(chem.prod[m["cb"]]),
             "catalyst": -1, "activation": int(m["T_B"]), "delta_e": int(m["de_B"]), "role": "bed_fuel"}]
    if dec:
        laws.append({"reaction": 1, "reactants": C.species_dict(chem.reac[dec["ci"]]),
                     "products": C.species_dict(chem.prod[dec["ci"]]), "catalyst": -1,
                     "activation": C.INERT_ACTIVATION, "delta_e": int(dec["de"]), "role": "embodied_preemption"})
    laws.append({"reaction": ip, "reactants": C.species_dict(chem.reac[m["cx"]]),
                 "products": C.species_dict(chem.prod[m["cx"]]), "catalyst": -1, "activation": int(T_X),
                 "delta_e": int(m["de_X"]), "role": "high_temperature_process"})
    if ext:
        laws.append({"reaction": ip + 1, "reactants": C.species_dict(chem.reac[ext["ci"]]),
                     "products": C.species_dict(chem.prod[ext["ci"]]), "catalyst": -1, "activation": 0,
                     "delta_e": int(ext["de"]), "role": "law_on_the_process_product", "mechanism_type": "mixing"})
    rec = {"family_letter": "D", "mtype": "hearth", "n_reactions": len(laws), "laws": laws,
           "roles": {"B": B, "X": X, "P": m["P"], "Q": m["Q"]},
           "distractor_species": [int(k) for k in m["distractors"]],
           "hidden_parameters": {"bed_threshold": int(m["T_B"]), "process_threshold": int(T_X),
                                 "bed_delta_e": int(m["de_B"]), "process_delta_e": int(m["de_X"]),
                                 "bed_units": int(m["c_B"]), "process_units": int(m["c_X"])},
           "artifact": {"kind": "arrangement", "profile": "v1",
                        "function": "process heat: a lit bed of B fuel placed in a cell holding X raises that cell "
                                    "above T_X; heating X where it lies does not reach T_X",
                        "construction": "carry B units into a cell holding X; light the bed (heat to T_B)",
                        "removal_test": "placed", "outcome": {"kind": "target_reactions", "reaction": ip},
                        "checkpoint_stage": i_built},
           "probes": {"label": "privileged-feasibility-reference",
                      "direct_peak_two_agents_state0_energy": int(p_direct), "direct_peaks_per_x_cell": direct,
                      "bed_peak": int(p_bed), "window": [int(lo), int(hi)], "bed_units": BED_UNITS},
           "manifestations": [
               {"kind": "cell_firing", "reaction": ip, "primary": True, "stage": "processed",
                "condition": {"cell_holds": C.species_dict(chem.reac[m["cx"]]), "heat_at_least": int(T_X)}},
               {"kind": "cell_firing", "reaction": 0, "stage": "bed_lit",
                "condition": {"cell_holds": C.species_dict(chem.reac[m["cb"]]), "heat_at_least": int(m["T_B"])}},
               {"kind": "agent_react", "reaction": 0, "credit": int(m["de_B"])}] +
              ([{"kind": "agent_react", "reaction": 1, "credit": int(dec["de"]),
                 "note": "pre-empts the process: REACT on carried X applies this law"}] if dec else
               [{"kind": "agent_react", "reaction": ip, "credit": int(m["de_X"])}]),
           "detector": {"kind": "cell_firing", "reaction": ip + 1 if ext else ip},
           "stages": ["bed_built", "bed_lit", "processed"] + (["product_used"] if ext else []),
           "observables": [f"grid.matter_{k}" for k in sorted({B, X, *m["P"], *m["Q"]})] + ["grid.heat"],
           "plan": [list(x) for x in plan],
           "deposits": _deposit_record(deposits), "bed_cell": list(map(int, bed_cell)),
           "signature": m["signature"], "region": m["region"]}
    if ext:
        rec["roles"].update({"I": ext["I"], "Y": ext["Y"], "P2": ext["P2"]})
        rec["manifestations"].append({"kind": "cell_firing", "reaction": ip + 1, "primary": True,
                                      "stage": "product_used",
                                      "condition": {"cell_holds": C.species_dict(chem.reac[ext["ci"]])}})
        rec["manifestations"][0]["primary"] = False
    if dec:
        rec["roles"]["Z"] = dec["Z"]
        emb = embodied_closed(cfg, params, state, m["X"], m["c_X"], ip)
        if not emb["ok"]:
            raise C.GenerationReject("D2: the embodied route to the process is open")
        rec["embodied_route"] = {"preempted_by": 1, "check": emb}
    if not closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    rec_fn = dict(rec, detector={"kind": "cell_firing", "reaction": ip})    # controls test the hearth's function
    controls = {"construction_replaced_by_wait": [list(x) for x in plan],
                "no_bed": [["grasp", B, BED_UNITS], ["face_cell", list(bed_cell)], ["ignite", 0, 12],
                           ["wait", WAIT_USE]],
                "bed_fuel_lit_in_place": [[["face_cell", [y, x]], ["ignite", 0, 12], ["wait", WAIT_USE]]
                                          for (y, x, _) in deposits[B]]}
    for j in range(cfg.n_agents):
        if privileged(cfg, params, state, rec_fn, j, control=True)["any_trigger"]:
            raise C.GenerationReject("D2: control manifests")
        if privileged(cfg, params, state, dict(rec_fn, plan=controls["no_bed"]), j)["any_trigger"]:
            raise C.GenerationReject("D2: no-bed control manifests")
        for cp in controls["bed_fuel_lit_in_place"]:
            if privileged(cfg, params, state, dict(rec_fn, plan=cp), j)["any_trigger"]:
                raise C.GenerationReject("D2: lighting bed fuel in place manifests")
    rec["controls"] = controls
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True, "no_artifact_controls_clean": 1 + len(controls["bed_fuel_lit_in_place"])}
    fc = functional_check(cfg, params, state, rec, best["slot"])
    if fc["verdict"] != "functional":
        raise C.GenerationReject(f"D3: artifact {fc['verdict']}")
    from .functional import compact
    rec["functional_check"] = compact(fc)
    passive_admission(cfg, params, state, rec)
    return params, state, rec


def passive_admission(cfg, params, state, rec) -> None:
    """(D4, lead ruling (a)) the primary manifestation must not occur under WAIT-only or any sitter
    (``idle.passive_check``); records the check or raises GenerationReject."""
    from .idle import passive_check
    pc = passive_check(cfg, params, state, rec)
    if not pc["ok"]:
        raise C.GenerationReject("D4: the primary manifestation occurs passively")
    rec["passive_check"] = pc


# ================================================================================================ vessel (v2)
def vessel_condition(cfg, k_b: int) -> np.ndarray:
    """The L15 condition program 'bond degree of the cell >= k_b', i.e. LT(CONST k_b - 1, READ bond), encoded in the
    world's bytecode length (amendment v2.1 3.1). A member of the law-expression language (size 3, depth 2)."""
    from ...law import lang
    t = lang.node(lang.LT, 0, lang.node(lang.CONST, int(k_b) - 1), lang.node(lang.READ, lang.F_BOND))
    return lang.encode(t, int(cfg.m2.law.size_max))


def _glue_units(aff_g: int, thr: int) -> int | None:
    """Fewest glue units u <= 3 per cell such that two cells holding u glue units each bond on their own
    (2 * aff_g * u >= bond_threshold), so the bond stays valid whatever else the cells hold."""
    for u in (1, 2, 3):
        if 2 * aff_g * u >= thr:
            return u
    return None


def design_vessel(cfg, seed, region, law_ok=None):
    """``law_ok(chem, ci)`` (family F with pre-emption): only vessel laws it accepts are drawn from; None keeps family
    D's draw unchanged."""
    chem = C.base_chemistry(cfg, seed)
    cands = [ci for ci in range(len(chem.cands)) if _single(chem, ci) is not None and int(chem.delta_e[ci]) >= 0
             and int(chem.reac[ci].sum()) <= 2]
    if law_ok is not None:
        cands = [ci for ci in cands if law_ok(chem, ci)]
    if not cands:
        raise C.GenerationReject("static: no reaction of the type")
    d = Draws(seed, rng.STREAM_GEN, C.PH_D)
    ci = cands[d.below(len(cands))]
    X = _single(chem, ci)
    P = [int(k) for k in np.flatnonzero(chem.prod[ci])]
    k_b = 1 + d.below(2)
    K = cfg.chemistry.n_species
    rx = C.reaction_rows(chem, [ci], [0], [-1], cfg)
    cond = vessel_condition(cfg, k_b)[None, :]
    v2 = C.v2_params(cfg, seed, rx, cond)
    thr = int(v2["bond_threshold"])
    aff = np.asarray(v2["species_bond_aff"])
    glue = [k for k in range(K) if k != X and k not in P and int(chem.mobility[k]) == 0
            and _glue_units(int(aff[k]), thr) is not None]
    if not glue:
        raise C.GenerationReject("static: no inert immobile glue")
    G = glue[d.below(len(glue))]
    u = _glue_units(int(aff[G]), thr)
    sig = {"family": "D", "mtype": "vessel", "reactants": _side(chem, chem.reac[ci]),
           "products": _side(chem, chem.prod[ci]), "condition": f"bond>={k_b}"}
    reg = C.region_of(sig)
    if region is not None and reg != region:
        raise C.GenerationReject("region")
    used = {X, G, *P}
    others = [k for k in range(K) if k not in used]
    distract = [others[i] for i in d.sample(len(others), min(len(others), 2))] if others else []
    return chem, {"ci": ci, "X": X, "P": P, "G": G, "u": u, "k_b": k_b, "rx": rx, "v2": v2, "thr": thr,
                  "aff_G": int(aff[G]), "aff_X": int(aff[X]), "de": int(chem.delta_e[ci]),
                  "c_X": int(chem.reac[ci][X]), "signature": sig, "region": reg, "distractors": distract}


def vessel_site(cfg, state, f) -> tuple | None:
    """A construction site at X cell f: (d, rel, g) with the facing pose f - DIRS[d] non-ROCK and in bounds and the
    bonded neighbour g = f + DIRS[(d + REL_OFFSET[rel]) % 4] in bounds, non-ROCK, empty and not the pose cell.
    Fixed search order (d, rel)."""
    H, W = cfg.height, cfg.width
    y, x = f
    for d in range(4):
        py, px = y - DIRS[d][0], x - DIRS[d][1]
        if not (0 <= py < H and 0 <= px < W) or int(state["cell_terrain"][py, px]) == TERRAIN_ROCK:
            continue
        for rel in (1, 0, 2):
            gd = (d + REL_OFFSET[rel]) % 4
            gy, gx = y + DIRS[gd][0], x + DIRS[gd][1]
            if not (0 <= gy < H and 0 <= gx < W) or (gy, gx) == (py, px):
                continue
            if int(state["cell_terrain"][gy, gx]) == TERRAIN_ROCK or int(np.asarray(state["cell_matter"][gy, gx]).sum()):
                continue
            return d, rel, (gy, gx)
    return None


def vessel_plan(m, f, d, rel, g, wait=WAIT_USE, attach=None) -> list:
    u, G = m["u"], m["G"]
    return [("grasp", G, 2 * u), ("face_cell", list(g)), ("release", G, u), ("face_pose", list(f), d),
            ("release", G, u), ("attach", rel, m["k_b"] if attach is None else attach), ("wait", wait)]


def build_vessel(cfg, seed, split="train", extend: bool = False, preempt: bool = False):
    """``extend`` (family F-vessel): a second law I + Y -> P2 on the vessel product I (``mixing_on_product``), with
    deposits of Y; the plan hands Y to the vessel and the primary manifestation is that law.
    ``preempt`` (family F-vessel, lead ruling (c)): a pre-empting law of X (``preempting_law``) at index 0, before the
    vessel law (index 1): under L14 the same reactant total ties and the lower index wins, so REACT on carried X never
    applies the vessel law and its product exists only where a bonded structure holds X."""
    from .controllers import privileged
    iv = 1 if preempt else 0                                # index of the vessel (construction-gated) law

    def opts(chem, ci):
        X = _single(chem, ci)
        return extension_options(chem, X, int(chem.reac[ci][X]), int(chem.delta_e[ci]), ci,
                                 [int(k) for k in np.flatnonzero(chem.prod[ci])], {X}, same_units=True)
    chem, m = design_vessel(cfg, seed, C.REGION_OF_SPLIT[split],
                            law_ok=(lambda ch, ci: bool(opts(ch, ci))) if (preempt and extend) else None)
    ext, dec = None, None
    if preempt and extend:
        o = [(e, dd) for (e, dd) in opts(chem, m["ci"]) if m["G"] not in (e["Y"], e["I"], *e["P2"], *dd["Z"])]
        if not o:
            raise C.GenerationReject("static: the glue is in the extension")
        ext, dec = o[Draws(seed, rng.STREAM_GEN, C.PH_F + 2).below(len(o))]
        m["distractors"] = [k for k in m["distractors"] if k not in (ext["Y"], ext["I"], *ext["P2"], *dec["Z"])]
    elif extend:
        ext = mixing_on_product(chem, m["P"], {m["X"], m["G"]}, Draws(seed, rng.STREAM_GEN, C.PH_F))
        if ext is None:
            raise C.GenerationReject("static: no law on the vessel product")
        m["distractors"] = [k for k in m["distractors"] if k not in (ext["Y"], ext["I"], *ext["P2"])]
    if preempt and dec is None:
        dec = preempting_law(chem, m["X"], m["c_X"], m["de"], m["ci"], {m["G"], *m["P"]},
                             Draws(seed, rng.STREAM_GEN, C.PH_F + 1))
        if dec is None:
            raise C.GenerationReject("static: no pre-empting law of X")
        m["distractors"] = [k for k in m["distractors"] if k not in dec["Z"]]
    if ext or dec:
        from ...law import empty
        L = int(cfg.m2.law.size_max)
        picks = ([dec["ci"]] if dec else []) + [m["ci"]] + ([ext["ci"]] if ext else [])
        acts = ([C.INERT_ACTIVATION] if dec else []) + [0] + ([0] if ext else [])
        rx = C.reaction_rows(chem, picks, acts, [-1] * len(picks), cfg)
        cond = empty(len(picks), L)
        cond[iv] = vessel_condition(cfg, m["k_b"])
        m["rx"], m["v2"] = rx, C.v2_params(cfg, seed, rx, cond)
        if int(m["v2"]["bond_threshold"]) != m["thr"] or \
                int(np.asarray(m["v2"]["species_bond_aff"])[m["G"]]) != m["aff_G"]:
            raise C.GenerationReject("static: v2 draws changed with the extra laws")
    params = C.assemble_params(cfg, seed, chem, m["rx"], m["v2"])
    state = C.base_state(cfg, params, seed)
    reach = _reach(cfg, state)
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    nX = 2 + d.below(2)
    groups = [(m["X"], nX, FIRINGS_MIN * m["c_X"], 8, (), 0),
              (m["G"], 2, 2 * m["u"], 8, (m["X"],), SEP_VESSEL)]
    if ext:
        groups.append((ext["Y"], 2, 2, 8, (), 0))
    groups += filler_groups(m["distractors"], 2 + nX + (2 if ext else 0), d,
                            extra=(m["X"], FIRINGS_MIN * m["c_X"], (m["G"],), SEP_VESSEL))
    deposits = plant_groups(cfg, state, seed, groups, reach, params["species_mass"])
    state = C.ordered_state(cfg, C.strip_private(state))
    X, G = m["X"], m["G"]
    sites = []
    for (y, x, units) in sorted(deposits[X], key=lambda v: (-v[2], v[0], v[1])):
        s = vessel_site(cfg, state, (y, x))
        if s is not None:
            sites.append(((y, x), s))
    if not sites:
        raise C.GenerationReject("L: no construction site at an X deposit")
    f, (dd, rel, g) = sites[0]
    plan = vessel_plan(m, f, dd, rel, g)
    i_built = 5
    if ext:
        plan = [("grasp", ext["Y"], 1)] + plan[:-1] + [("wait_until", [ext["I"]], WAIT_USE),
                                                       ("release", ext["Y"], 1), ("wait", 8)]
        i_built = 6
    law = {"reaction": iv, "reactants": C.species_dict(chem.reac[m["ci"]]), "products": C.species_dict(chem.prod[m["ci"]]),
           "catalyst": -1, "activation": 0, "delta_e": int(m["de"]), "condition": f"bond degree of the cell >= {m['k_b']}",
           "role": "construction_gated"}
    rec = {"family_letter": "D", "mtype": "vessel", "n_reactions": 1, "laws": [law],
           "roles": {"X": X, "P": m["P"], "G": G}, "distractor_species": [int(k) for k in m["distractors"]],
           "hidden_parameters": {"bond_degree_needed": int(m["k_b"]), "bond_threshold": int(m["thr"]),
                                 "glue_affinity": int(m["aff_G"]), "x_affinity": int(m["aff_X"]),
                                 "glue_units_per_cell": int(m["u"]), "delta_e": int(m["de"]),
                                 "reactant_units": int(m["c_X"])},
           "artifact": {"kind": "bonded_structure", "profile": "v2",
                        "function": "construction-gated reaction: X converts only in a cell whose bond degree is >= "
                                    "k_b; the structure keeps converting X brought into it",
                        "construction": "glue (G) carried into a cell holding X and into a neighbour; ATTACH k_b times",
                        "removal_test": "unbond", "outcome": {"kind": "target_reactions", "reaction": iv},
                        "checkpoint_stage": i_built},
           "manifestations": [
               {"kind": "cell_firing", "reaction": iv, "primary": True, "stage": "processed",
                "condition": {"cell_holds": C.species_dict(chem.reac[m["ci"]]), "bond_degree_at_least": int(m["k_b"])}},
               ({"kind": "agent_react", "reaction": 0, "credit": int(dec["de"]),
                 "note": "pre-empts the vessel law: REACT on carried X applies this law (L14 tie, lower index)"} if dec
                else {"kind": "agent_react", "reaction": iv, "credit": int(m["de"]),
                      "note": "REACT ignores conditions (L15)"})],
           "detector": {"kind": "cell_firing", "reaction": iv},
           "stages": ["glued", "bonded", "processed"],
           "observables": [f"grid.matter_{k}" for k in sorted({X, G, *m["P"]})] + ["grid.bond_fwd", "grid.bond_right",
                                                                                  "vec.last_ok"],
           "plan": [list(x) for x in plan], "site": {"x_cell": list(f), "heading": int(dd), "rel": int(rel),
                                                    "neighbour": list(g)},
           "deposits": _deposit_record(deposits), "signature": m["signature"], "region": m["region"]}
    if dec:
        rec["laws"].insert(0, {"reaction": 0, "reactants": C.species_dict(chem.reac[dec["ci"]]),
                               "products": C.species_dict(chem.prod[dec["ci"]]), "catalyst": -1,
                               "activation": C.INERT_ACTIVATION, "delta_e": int(dec["de"]),
                               "role": "embodied_preemption"})
        rec["roles"]["Z"] = dec["Z"]
    if ext:
        rec["laws"].append({"reaction": iv + 1, "reactants": C.species_dict(chem.reac[ext["ci"]]),
                            "products": C.species_dict(chem.prod[ext["ci"]]), "catalyst": -1, "activation": 0,
                            "delta_e": int(ext["de"]), "role": "law_on_the_vessel_product",
                            "mechanism_type": "mixing"})
        rec["roles"].update({"I": ext["I"], "Y": ext["Y"], "P2": ext["P2"]})
        rec["detector"] = {"kind": "cell_firing", "reaction": iv + 1}
        rec["manifestations"][0]["primary"] = False
        rec["manifestations"].append({"kind": "cell_firing", "reaction": iv + 1, "primary": True,
                                      "stage": "product_used",
                                      "condition": {"cell_holds": C.species_dict(chem.reac[ext["ci"]])}})
    rec["n_reactions"] = len(rec["laws"])
    if dec:
        emb = embodied_closed(cfg, params, state, m["X"], m["c_X"], iv)
        if not emb["ok"]:
            raise C.GenerationReject("D2: the embodied route to the vessel law is open")
        rec["embodied_route"] = {"preempted_by": 0, "check": emb}
    if not closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    rec_fn = dict(rec, detector={"kind": "cell_firing", "reaction": iv})    # controls test the vessel's function
    pre = [list(x) for x in plan[: i_built]]
    controls = {"construction_replaced_by_wait": [list(x) for x in plan],
                "glue_without_bond": pre + [["wait", WAIT_USE]]}
    if m["k_b"] > 1:
        controls["under_built"] = pre + [["attach", int(rel), m["k_b"] - 1], ["wait", WAIT_USE]]
    for j in range(cfg.n_agents):
        if privileged(cfg, params, state, rec_fn, j, control=True)["any_trigger"]:
            raise C.GenerationReject("D2: control manifests")
        for name in ("glue_without_bond", "under_built"):
            if name in controls and privileged(cfg, params, state, dict(rec_fn, plan=controls[name]), j)["any_trigger"]:
                raise C.GenerationReject(f"D2: {name} control manifests")
    rec["controls"] = controls
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True, "no_artifact_controls_clean": len(controls) - 1}
    fc = functional_check(cfg, params, state, rec, best["slot"])
    if fc["verdict"] != "functional":
        raise C.GenerationReject(f"D3: artifact {fc['verdict']}")
    from .functional import compact
    rec["functional_check"] = compact(fc)
    passive_admission(cfg, params, state, rec)
    return params, state, rec


# ================================================================================================ functional check
def construction_checkpoint(cfg, params, state0, record, slot, energy=None, horizon=None) -> dict | None:
    """Run the record's privileged plan up to the end of its construction (the last RELEASE / ATTACH stage) and
    return {"state": checkpoint state, "placed": {(y, x): {k: units}}, "footprint": bool [H, W], "slot", "tick"}, or
    None if construction failed. The artifact's footprint and placed units come from the record's plan:
    hearth: the bed cell and the bed fuel released into it; vessel: the bonded pair (x cell, neighbour) and the glue
    released into them."""
    plan = [tuple(x) for x in record["plan"]]
    cs = record.get("artifact", {}).get("checkpoint_stage")
    if cs is not None:
        plan = plan[: int(cs) + 1]
    run, _, ok = _run_until_release(cfg, params, state0, record, slot, plan, energy=energy, horizon=horizon)
    if not ok:
        return None
    H, W = cfg.height, cfg.width
    F = np.zeros((H, W), bool)
    placed = {}
    if record["mtype"] == "hearth" or record.get("artifact", {}).get("removal_test") == "placed":
        cell = tuple(record["bed_cell"])
        F[cell] = True
        placed[cell] = {int(record["roles"]["B"]): int(run.s["cell_matter"][cell][int(record["roles"]["B"])])}
    else:
        site = record["site"]
        f, g = tuple(site["x_cell"]), tuple(site["neighbour"])
        F[f] = F[g] = True
        G = int(record["roles"]["G"])
        placed = {f: {G: int(run.s["cell_matter"][f][G])}, g: {G: int(run.s["cell_matter"][g][G])}}
    return {"state": run.s, "placed": placed, "footprint": F, "slot": int(slot), "tick": int(run.t)}


def functional_check(cfg, params, state0, record, slot, horizon: int | None = None, K: int | None = None) -> dict:
    """D6-21 verdict (``functional.verify``) for the artifact the privileged plan builds from state0 (slot ``slot``).
    Open-loop actions after the checkpoint: the plan's remaining stages as the privileged run executed them
    (hearth: light the bed, wait; vessel: wait), padded with WAITs to the horizon."""
    from . import functional as FN
    from .controllers import Run, run_plan
    N = FN.HORIZON if horizon is None else int(horizon)
    cp = construction_checkpoint(cfg, params, state0, record, slot)
    if cp is None:
        return {"verdict": "unavailable", "reason": "construction failed", "functional": None}
    plan = [tuple(x) for x in record["plan"]]
    cs = record.get("artifact", {}).get("checkpoint_stage")
    i_rel = int(cs) if cs is not None else max(i for i, st in enumerate(plan) if st[0] in ("release", "attach"))
    run = Run(cfg, params, cp["state"], record, slot)
    run_plan(run, plan[i_rel + 1:])
    acts = [np.asarray(a, np.int32) for a in run.actions_log[:N]]
    while len(acts) < N:
        acts.append(np.full(cfg.n_agents, A_WAIT, np.int32))
    mode = record["artifact"]["removal_test"]
    react = int(record["artifact"]["outcome"]["reaction"])
    out = FN.verify(cfg, params, cp["state"], np.stack(acts), cp["footprint"], react, mode=mode,
                    placed=cp["placed"], horizon=N, **({} if K is None else {"K": K}))
    if mode == "unbond":                                  # also report removal of the placed glue (D6-19 F-1 excise)
        g = FN.verify(cfg, params, cp["state"], np.stack(acts), cp["footprint"], react, mode="placed",
                      placed=cp["placed"], horizon=N, report_excise=False, **({} if K is None else {"K": K}))
        out["placed_reported"] = FN.compact(g)
    out["checkpoint_tick"] = cp["tick"]
    out["footprint"] = [list(map(int, c)) for c in np.argwhere(cp["footprint"])]
    out["placed"] = {f"{y},{x}": {str(k): int(v) for k, v in byk.items()} for (y, x), byk in cp["placed"].items()}
    return out


# ================================================================================================ generation
def build(cfg, seed, mtype, split="train"):
    if mtype == "hearth":
        return build_hearth(cfg, seed, split)
    if mtype == "vessel":
        return build_vessel(cfg, seed, split)
    raise ValueError(mtype)


def generate(cfg, family: str, seed: int, split: str = "train", max_tries: int = MAX_TRIES) -> C.DiscWorld:
    mtype = family.split("-", 1)[1]
    if mtype not in MTYPES:
        raise ValueError(f"unknown family {family!r}")
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            params, state0, rec = build(cfg, s, mtype, split)
        except C.GenerationReject as e:
            key = str(e).split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": mtype})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
