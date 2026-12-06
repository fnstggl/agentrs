"""Track D privileged machine design: choose materials for a wire + reaction-chamber machine from the hidden laws.

The designer reads the hidden params (Track D is allowed to) and **tests candidate arrangements by simulation in
scratch copies of the world state** (direct state edits on throwaway copies, never on the run being evidenced).
Using the simulator as the oracle keeps the designer correct under whatever transition semantics the backend
implements (contract v2 + rulings L1 contact conduction, L5 firing cost, L6 per-cell thresholds, L15 conditions),
instead of re-deriving the physics here.

A design is: wire cell composition, chamber cell composition (wire material + reactants of an excitation-sensitive
reaction), inert pile composition (bondable, not excitable, not a reactant) and the bond strength that carries a
pulse. The construction itself (trackd.machine) then uses elementary actions only.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

from ..spec import DIRS


@dataclass
class MachineLayout:
    row: int = 5
    x0: int = 3
    wire_len: int = 7
    pile_origin: tuple = (14, 20)

    @property
    def wire(self) -> list:
        return [(self.row, self.x0 + k) for k in range(self.wire_len)]

    @property
    def chamber(self) -> list:
        return [(self.row, self.x0 + self.wire_len), (self.row, self.x0 + self.wire_len + 1)]

    @property
    def pile(self) -> list:
        y, x = self.pile_origin
        return [(y, x), (y, x + 1), (y + 1, x), (y + 1, x + 1)]

    @property
    def placebo_strip(self) -> list:
        """E5/v2 matched inert placebo site: one cell directly south of every composite cell (wire + chamber), so the
        placebo has exactly the composite's cell count and lies inside the machine's activity (4-adjacent to it,
        never bonded to it)."""
        return [(self.row + 1, c[1]) for c in self.wire + self.chamber]

    @property
    def inert_region_rows(self) -> list:
        """E5/v3 matched-placebo field: two bonded inert rows directly south of the machine (rows row+1, row+2),
        each spanning 2 cells beyond both ends of the composite. Translates of the composite (9 cells) and of the
        chamber (2 cells) inside it, within Chebyshev distance 2, give exactly 10 matched placebo positions each."""
        xs = range(self.x0 - 2, self.x0 + self.wire_len + 4)
        return [[(self.row + 1, x) for x in xs], [(self.row + 2, x) for x in xs]]

    @property
    def inert_region(self) -> list:
        return [c for r in self.inert_region_rows for c in r]

    @property
    def pad_stand(self) -> tuple:                  # west of the pad, facing east
        return (self.row, self.x0 - 1)

    @property
    def chamber_stand(self) -> tuple:              # north of C1, facing south
        return (self.row - 1, self.x0 + self.wire_len)

    @property
    def harvest_stand(self) -> tuple:              # north of C2, facing south
        return (self.row - 1, self.x0 + self.wire_len + 1)

    def box(self, margin: int = 1) -> tuple:
        cells = self.wire + self.chamber + [self.pad_stand, self.chamber_stand, self.harvest_stand]
        ys = [c[0] for c in cells]
        xs = [c[1] for c in cells]
        return min(ys) - margin, min(xs) - margin, max(ys) + margin, max(xs) + margin

    def to_json(self) -> dict:
        return {**asdict(self), "wire": self.wire, "chamber": self.chamber, "pile": self.pile,
                "placebo_strip": self.placebo_strip, "inert_region_rows": self.inert_region_rows,
                "pad_stand": self.pad_stand, "chamber_stand": self.chamber_stand,
                "harvest_stand": self.harvest_stand}


@dataclass
class MachineDesign:
    wire_units: dict
    chamber_units: dict
    inert_units: dict | None
    bond_strength: int
    reaction: int
    product: int
    period: int = 4
    scratch: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("wire_units", "chamber_units", "inert_units"):
            d[k] = None if d[k] is None else {str(a): int(b) for a, b in d[k].items()}
        return d


# ---------------------------------------------------------------------------------------------- law helpers
def _vec(units: dict, K: int) -> np.ndarray:
    v = np.zeros(K, np.int64)
    for k, u in units.items():
        v[int(k)] += int(u)
    return v


def aff(params, units: dict) -> int:
    K = len(params["species_bond_aff"])
    return int(np.minimum(_vec(units, K), 3) @ np.asarray(params["species_bond_aff"], np.int64))


def bondable(params, ua: dict, ub: dict) -> bool:
    return aff(params, ua) + aff(params, ub) >= int(params["bond_threshold"])


# ---------------------------------------------------------------------------------------------- scratch worlds
def _scratch(backend, state, layout: MachineLayout, agent: int, stand, d: int) -> dict:
    """A throwaway copy with the layout box cleared, every other agent removed (alive 0) and ``agent`` placed at
    ``stand`` facing ``d``. Never used as evidence."""
    s = {k: np.array(v, copy=True) for k, v in state.items()}
    y0, x0, y1, x1 = layout.box(1)
    sl = (slice(max(0, y0), y1 + 1), slice(max(0, x0), x1 + 1))
    s["cell_matter"][sl] = 0
    s["cell_bond"][sl] = 0
    s["cell_excite"][sl] = 0
    s["cell_mark"][sl] = 0
    s["cell_terrain"][sl] = 0
    for j in range(backend.spec.A):
        if j != agent:
            s["agent_alive"][j] = 0
    s["agent_alive"][agent] = 1
    s["agent_pos"][agent] = stand
    s["agent_dir"][agent] = d
    s["agent_energy"][agent] = max(int(s["agent_energy"][agent]), 1000)
    return s


def _put(s, cells, units: dict, K: int):
    for c in cells:
        s["cell_matter"][c] = _vec(units, K).astype(s["cell_matter"].dtype)


def _bond(s, a, b, strength: int):
    from .primitives import bond_slot
    oy, ox, ch = bond_slot(a, b)
    s["cell_bond"][oy, ox, ch] = strength


def wire_test(backend, state, layout: MachineLayout, units: dict, strength: int, extra_ticks: int = 4) -> dict:
    """Scratch: a bonded wire of `units` cells; one ACTIVATE on the pad; did every cell fire?"""
    sp = backend.spec
    s = _scratch(backend, state, layout, 0, layout.pad_stand, 1)
    _put(s, layout.wire, units, sp.K)
    for a, b in zip(layout.wire, layout.wire[1:]):
        _bond(s, a, b, strength)
    fired = np.zeros(len(layout.wire), bool)
    acts = np.zeros(sp.A, np.int32)
    for t in range(len(layout.wire) + extra_ticks):
        acts[0] = sp.a_activate if t == 0 else 0
        s, _ = backend.step(s, acts)
        fired |= np.array([int(s["cell_excite"][c]) == 1 for c in layout.wire])
    return {"all_fired": bool(fired.all()), "fired": fired.astype(int).tolist()}


def chamber_test(backend, state, layout: MachineLayout, wire_units: dict, chamber_units: dict, strength: int,
                 reaction: int, n_act: int = 10, period: int = 4, horizon: int = 48) -> dict:
    """Scratch: wire + chamber, bonded; reactions of `reaction` with periodic ACTIVATE on the pad vs idle."""
    sp = backend.spec
    out = {}
    for mode in ("activated", "idle"):
        s = _scratch(backend, state, layout, 0, layout.pad_stand, 1)
        _put(s, layout.wire, wire_units, sp.K)
        _put(s, layout.chamber, chamber_units, sp.K)
        cells = layout.wire + layout.chamber
        for a, b in zip(cells, cells[1:]):
            _bond(s, a, b, strength)
        acts = np.zeros(sp.A, np.int32)
        n_rx = 0
        for t in range(horizon):
            acts[0] = sp.a_activate if (mode == "activated" and t % period == 0 and t // period < n_act) else 0
            s, ev = backend.step(s, acts)
            n_rx += int(np.asarray(ev["rx_cell_count"])[reaction])
        intact = all(int(s["cell_bond"][a[0], a[1], 0]) >= 1 for a in cells[:-1])
        out[mode] = {"reactions": n_rx, "bonds_intact": bool(intact)}
    return out


def inert_test(backend, state, layout: MachineLayout, units: dict) -> dict:
    """Scratch: a bonded 2x2 pile of `units`; ACTIVATE one cell repeatedly: no firing, no reaction."""
    sp = backend.spec
    pile = layout.pile
    stand = (pile[0][0], pile[0][1] - 1)
    s = _scratch(backend, state, layout, 0, stand, 1)
    for c in pile:
        s["cell_matter"][c] = _vec(units, sp.K)
        s["cell_bond"][c] = 0
        s["cell_terrain"][c] = 0
    for a, b in ((pile[0], pile[1]), (pile[2], pile[3]), (pile[0], pile[2]), (pile[1], pile[3])):
        _bond(s, a, b, 1)
    acts = np.zeros(sp.A, np.int32)
    fired = rx = 0
    for t in range(24):
        acts[0] = sp.a_activate if t % 4 == 0 else 0
        s, ev = backend.step(s, acts)
        fired += int(sum(int(s["cell_excite"][c]) == 1 for c in pile))
        rx += int(np.asarray(ev["rx_cell_count"]).sum())
    return {"fired": fired, "reactions": rx}


# ---------------------------------------------------------------------------------------------- search
def _compositions(K: int, max_species: int = 2, max_units: int = 3):
    for n in range(1, max_species + 1):
        for ks in itertools.combinations(range(K), n):
            for us in itertools.product(range(1, max_units + 1), repeat=n):
                yield dict(zip(ks, us))


def find_design(backend, state, layout: MachineLayout, n_sets: int = 6, period: int = 4, n_act: int = 10,
                max_candidates: int = 400, idle_max: int | None = 0, min_gain: int = 4,
                require_inert: bool = True, exclude_mobile: bool = False) -> MachineDesign:
    """Search wire materials (fewest units first), then excitation-sensitive reactions and chamber recipes, then an
    inert pile material, testing each by scratch simulation. A chamber qualifies when activation adds at least
    ``min_gain`` reactions over the idle run and (unless ``idle_max`` is None) the idle run has at most
    ``idle_max``. Without an inert material the design has ``inert_units = None`` (the scenario then uses only the
    loose-matter placebo) unless ``require_inert``. ``exclude_mobile`` (E5/v4): wire, chamber and inert materials
    may not contain a mobile species (mobile units leak from unbonded cells before the agent can ATTACH them).
    Raises LookupError if no machine is found."""
    P = backend.params
    sp = backend.spec
    K = sp.K
    bond_max = int(sp.bond_max)
    tried = {"wire": 0, "chamber": 0, "inert": 0}
    wires = sorted(_compositions(K), key=lambda u: (sum(u.values()), len(u), sorted(u.items())))
    R = int(np.asarray(P["rx_reactants"]).shape[0])
    ex_drop = np.asarray(P["rx_ex_drop"], np.int64)
    reac = np.asarray(P["rx_reactants"], np.int64)
    prod = np.asarray(P["rx_products"], np.int64)
    cat = np.asarray(P["rx_catalyst"], np.int64)
    reactants_any = set(int(k) for k in np.flatnonzero(reac.sum(0)))
    cap = int(backend.cfg.carry_cap)
    mobile = {int(k) for k in np.flatnonzero(np.asarray(P["species_mobility"]) > 0)} if exclude_mobile else set()
    for wu in wires:
        if set(wu) & mobile:
            continue
        if tried["wire"] >= max_candidates:
            break
        if not bondable(P, wu, wu):
            continue
        strength = None
        for s_ in range(1, bond_max + 1):
            tried["wire"] += 1
            wt = wire_test(backend, state, layout, wu, s_)
            if wt["all_fired"]:
                strength = s_
                break
        if strength is None:
            continue
        for r in range(R):
            if ex_drop[r] <= 0:
                continue
            for sets in (n_sets, max(1, n_sets // 2)):
                cu = dict(wu)
                for k in np.flatnonzero(reac[r]):
                    cu[int(k)] = cu.get(int(k), 0) + sets * int(reac[r, k])
                if cat[r] >= 0:
                    cu[int(cat[r])] = cu.get(int(cat[r]), 0) + 1
                if sum(cu.values()) > cap or not (bondable(P, cu, cu) and bondable(P, wu, cu)) or set(cu) & mobile:
                    continue
                ok = False
                for s2 in range(strength, bond_max + 1):   # the chamber's own threshold may need stronger bonds
                    tried["chamber"] += 1
                    ct = chamber_test(backend, state, layout, wu, cu, s2, r, n_act, period)
                    gain = ct["activated"]["reactions"] - ct["idle"]["reactions"]
                    if gain >= min_gain and (idle_max is None or ct["idle"]["reactions"] <= idle_max):
                        ok, s_used = True, s2
                        break
                if ok:
                    product = int(np.argmax(prod[r] - reac[r]))
                    for iu in sorted(_compositions(K, 1), key=lambda u: (sum(u.values()), sorted(u.items()))):
                        k = next(iter(iu))
                        if k in reactants_any or k in wu or k in mobile or not bondable(P, iu, iu):
                            continue
                        tried["inert"] += 1
                        it = inert_test(backend, state, layout, iu)
                        if it["fired"] == 0 and it["reactions"] == 0:
                            return MachineDesign(wire_units=wu, chamber_units=cu, inert_units=iu,
                                                 bond_strength=s_used, reaction=r, product=product, period=period,
                                                 scratch={"wire": wt, "chamber": ct, "inert": it, "tried": tried})
                    if not require_inert:
                        return MachineDesign(wire_units=wu, chamber_units=cu, inert_units=None,
                                             bond_strength=s_used, reaction=r, product=product, period=period,
                                             scratch={"wire": wt, "chamber": ct, "inert": None, "tried": tried})
    raise LookupError(f"no wire + chamber machine found (tried {tried})")


def neighbours(c):
    return [(c[0] + dy, c[1] + dx) for dy, dx in DIRS]


# ====================================================================== find_design v5 (designer search only)
DESIGNER_V5 = "find_design/v5.1"   # v5.1: inert test counts only the inert species' own units


def law_props(params, units: dict) -> dict:
    """Saturated composition sums of a cell content and its L6 firing threshold (privileged law reading; mirrors the
    reference transition's definitions)."""
    def tot(name):
        v = params.get(name)
        if v is None:
            return 0
        return sum(int(np.asarray(v)[int(k)]) * min(int(n), 3) for k, n in units.items())
    base = int(np.asarray(params.get("ex_threshold_base", params.get("ex_threshold", 2))))
    p = {"aff": tot("species_bond_aff"), "exv": tot("species_excit"), "ihv": tot("species_inhib"),
         "xab": tot("species_excitability")}
    p["th"] = max(1, base - p["xab"])
    return p


def conducts_law(params, units: dict, bond_max: int) -> bool:
    """excitable, not inhibitory, and a bond can reach its firing threshold."""
    p = law_props(params, units)
    return p["exv"] >= int(np.asarray(params["ex_min"])) and p["ihv"] < int(np.asarray(params["ih_min"])) and \
        p["th"] <= int(bond_max)


def inert_test_local(backend, state, layout: MachineLayout, units: dict) -> dict:
    """Scratch: a bonded 2x2 pile of ``units``; ACTIVATE one cell repeatedly; count firing IN THE PILE and reactions
    IN THE PILE (any change of a pile cell's matter) -- not reactions anywhere in the world (the v4 test's world-wide
    rx count rejected every inert material whenever ambient chemistry ran elsewhere; CD E5g finding (1))."""
    sp = backend.spec
    pile = layout.pile
    stand = (pile[0][0], pile[0][1] - 1)
    s = _scratch(backend, state, layout, 0, stand, 1)
    for c in pile:
        s["cell_matter"][c] = _vec(units, sp.K)
        s["cell_bond"][c] = 0
        s["cell_terrain"][c] = 0
    for a, b in ((pile[0], pile[1]), (pile[2], pile[3]), (pile[0], pile[2]), (pile[1], pile[3])):
        _bond(s, a, b, 1)
    acts = np.zeros(sp.A, np.int32)
    fired = rx = 0
    ks = [int(k) for k in units]
    for t in range(24):
        before = [int(s["cell_matter"][c][ks].sum()) for c in pile]
        acts[0] = sp.a_activate if t % 4 == 0 else 0
        s, _ = backend.step(s, acts)
        fired += int(sum(int(s["cell_excite"][c]) == 1 for c in pile))
        # v5.1: only changes of the INERT species' own units count (a reaction consuming or producing it); other
        # matter entering a pile cell (e.g. a source emission) is not a reaction of the inert material
        rx += int(sum(b != int(s["cell_matter"][c][ks].sum()) for b, c in zip(before, pile)))
    return {"fired": fired, "reactions_in_pile": rx}


def find_design_v5(backend, state, layout: MachineLayout, n_sets: int = 6, period: int = 4, n_act: int = 10,
                   max_candidates: int = 200, idle_max: int | None = None, min_gain: int = 4,
                   require_inert: bool = True, exclude_mobile: bool = True) -> MachineDesign:
    """Designer v5: the same scratch-simulation search as find_design (v4, frozen for the E5/v4 evidence paths), with
    three SEARCH fixes from CD's E5g sweep (they change how the scripted Track D designer searches, never the world,
    the probe or the evaluation):
      (1) the inert-material test counts firing and reactions inside the scratch pile only (``inert_test_local``);
      (2) wire candidates are filtered at law level before any scratch test (immobile when ``exclude_mobile``,
          bondable to themselves, excitable, not inhibitory, threshold reachable by a bond), and bond strengths start
          at the composition's firing threshold, so the test budget is not spent on non-conducting compositions;
      (3) chamber compositions that are inhibitory, not excitable, or whose threshold no bond reaches are rejected
          before testing (an inhibitory first chamber cell blocks the second), and chamber bond strengths start at
          max(wire strength, chamber threshold)."""
    P = backend.params
    sp = backend.spec
    K = sp.K
    bond_max = int(sp.bond_max)
    tried = {"wire": 0, "chamber": 0, "inert": 0, "designer": DESIGNER_V5}
    mobile = {int(k) for k in np.flatnonzero(np.asarray(P["species_mobility"]) > 0)} if exclude_mobile else set()
    wires = [wu for wu in _compositions(K) if not (set(wu) & mobile) and bondable(P, wu, wu)
             and conducts_law(P, wu, bond_max)]
    wires.sort(key=lambda u: (sum(u.values()), len(u), sorted(u.items())))
    R = int(np.asarray(P["rx_reactants"]).shape[0])
    ex_drop = np.asarray(P["rx_ex_drop"], np.int64)
    reac = np.asarray(P["rx_reactants"], np.int64)
    prod = np.asarray(P["rx_products"], np.int64)
    cat = np.asarray(P["rx_catalyst"], np.int64)
    reactants_any = set(int(k) for k in np.flatnonzero(reac.sum(0))) | {int(c) for c in cat if c >= 0}
    cap = int(backend.cfg.carry_cap)
    inert_cache: dict = {}

    def find_inert(wu):
        for iu in sorted(_compositions(K, 1), key=lambda u: (sum(u.values()), sorted(u.items()))):
            k = next(iter(iu))
            if k in reactants_any or k in wu or k in mobile or not bondable(P, iu, iu):
                continue
            key = tuple(sorted(iu.items()))
            if key not in inert_cache:
                tried["inert"] += 1
                inert_cache[key] = inert_test_local(backend, state, layout, iu)
            it = inert_cache[key]
            if it["fired"] == 0 and it["reactions_in_pile"] == 0:
                return iu, it
        return None, None
    for wu in wires:
        if tried["wire"] >= max_candidates:
            break
        strength = None
        for s_ in range(max(1, law_props(P, wu)["th"]), bond_max + 1):
            tried["wire"] += 1
            wt = wire_test(backend, state, layout, wu, s_)
            if wt["all_fired"]:
                strength = s_
                break
        if strength is None:
            continue
        for r in range(R):
            if ex_drop[r] <= 0:
                continue
            rk = {int(k) for k in np.flatnonzero(reac[r])} | ({int(cat[r])} if cat[r] >= 0 else set())
            if rk & mobile:
                continue
            for sets in (n_sets, max(1, n_sets // 2)):
                cu = dict(wu)
                for k in np.flatnonzero(reac[r]):
                    cu[int(k)] = cu.get(int(k), 0) + sets * int(reac[r, k])
                if cat[r] >= 0:
                    cu[int(cat[r])] = cu.get(int(cat[r]), 0) + 1
                if sum(cu.values()) > cap or set(cu) & mobile or not (bondable(P, cu, cu) and bondable(P, wu, cu)):
                    continue
                if not conducts_law(P, cu, bond_max):
                    continue
                ok = False
                for s2 in range(max(strength, law_props(P, cu)["th"]), bond_max + 1):
                    tried["chamber"] += 1
                    ct = chamber_test(backend, state, layout, wu, cu, s2, r, n_act, period)
                    gain = ct["activated"]["reactions"] - ct["idle"]["reactions"]
                    if gain >= min_gain and (idle_max is None or ct["idle"]["reactions"] <= idle_max):
                        ok, s_used = True, s2
                        break
                if not ok:
                    continue
                product = int(np.argmax(prod[r] - reac[r]))
                iu, it = find_inert(wu)
                if iu is not None:
                    return MachineDesign(wire_units=wu, chamber_units=cu, inert_units=iu, bond_strength=s_used,
                                         reaction=r, product=product, period=period,
                                         scratch={"wire": wt, "chamber": ct, "inert": it, "tried": tried})
                if not require_inert:
                    return MachineDesign(wire_units=wu, chamber_units=cu, inert_units=None, bond_strength=s_used,
                                         reaction=r, product=product, period=period,
                                         scratch={"wire": wt, "chamber": ct, "inert": None, "tried": tried})
    raise LookupError(f"no wire + chamber machine found (tried {tried})")


DESIGNER_V6 = "find_design/v6"


def find_design_v6(backend, state, layout: MachineLayout, n_sets: int = 6, period: int = 4, n_act: int = 10,
                   max_candidates: int = 200, idle_max: int | None = None, min_gain: int = 4,
                   require_inert: bool = True, exclude_mobile: bool = True) -> MachineDesign:
    """Designer v6 = v5 with the law-level checks used to ORDER candidates instead of EXCLUDING them: ambient chemistry
    can transform a placed material within a tick, so a statically 'inhibitory' or 'non-conducting' composition can
    still work at a hot build site (E5g seed 23, laws on: v4 found it, v5 excluded it). Law-plausible wires and
    chambers are tested first, the rest after, within the same test budget; fix (1) (pile-local inert test) kept.
    v5 docstring follows for the shared parts.
    Designer v5: the same scratch-simulation search as find_design (v4, frozen for the E5/v4 evidence paths), with
    three SEARCH fixes from CD's E5g sweep (they change how the scripted Track D designer searches, never the world,
    the probe or the evaluation):
      (1) the inert-material test counts firing and reactions inside the scratch pile only (``inert_test_local``);
      (2) wire candidates are filtered at law level before any scratch test (immobile when ``exclude_mobile``,
          bondable to themselves, excitable, not inhibitory, threshold reachable by a bond), and bond strengths start
          at the composition's firing threshold, so the test budget is not spent on non-conducting compositions;
      (3) chamber compositions that are inhibitory, not excitable, or whose threshold no bond reaches are rejected
          before testing (an inhibitory first chamber cell blocks the second), and chamber bond strengths start at
          max(wire strength, chamber threshold)."""
    P = backend.params
    sp = backend.spec
    K = sp.K
    bond_max = int(sp.bond_max)
    tried = {"wire": 0, "chamber": 0, "inert": 0, "designer": DESIGNER_V6}
    mobile = {int(k) for k in np.flatnonzero(np.asarray(P["species_mobility"]) > 0)} if exclude_mobile else set()
    wires = [wu for wu in _compositions(K) if not (set(wu) & mobile) and bondable(P, wu, wu)]
    wires.sort(key=lambda u: (not conducts_law(P, u, bond_max), sum(u.values()), len(u), sorted(u.items())))
    R = int(np.asarray(P["rx_reactants"]).shape[0])
    ex_drop = np.asarray(P["rx_ex_drop"], np.int64)
    reac = np.asarray(P["rx_reactants"], np.int64)
    prod = np.asarray(P["rx_products"], np.int64)
    cat = np.asarray(P["rx_catalyst"], np.int64)
    reactants_any = set(int(k) for k in np.flatnonzero(reac.sum(0))) | {int(c) for c in cat if c >= 0}
    cap = int(backend.cfg.carry_cap)
    inert_cache: dict = {}

    def find_inert(wu):
        for iu in sorted(_compositions(K, 1), key=lambda u: (sum(u.values()), sorted(u.items()))):
            k = next(iter(iu))
            if k in reactants_any or k in wu or k in mobile or not bondable(P, iu, iu):
                continue
            key = tuple(sorted(iu.items()))
            if key not in inert_cache:
                tried["inert"] += 1
                inert_cache[key] = inert_test_local(backend, state, layout, iu)
            it = inert_cache[key]
            if it["fired"] == 0 and it["reactions_in_pile"] == 0:
                return iu, it
        return None, None
    for wu in wires:
        if tried["wire"] >= max_candidates:
            break
        strength = None
        s_lo = max(1, law_props(P, wu)["th"]) if conducts_law(P, wu, bond_max) else 1
        for s_ in range(min(s_lo, bond_max), bond_max + 1):
            tried["wire"] += 1
            wt = wire_test(backend, state, layout, wu, s_)
            if wt["all_fired"]:
                strength = s_
                break
        if strength is None:
            continue
        cands = []
        for r in range(R):
            if ex_drop[r] <= 0:
                continue
            rk = {int(k) for k in np.flatnonzero(reac[r])} | ({int(cat[r])} if cat[r] >= 0 else set())
            if rk & mobile:
                continue
            for sets in (n_sets, max(1, n_sets // 2)):
                cu = dict(wu)
                for k in np.flatnonzero(reac[r]):
                    cu[int(k)] = cu.get(int(k), 0) + sets * int(reac[r, k])
                if cat[r] >= 0:
                    cu[int(cat[r])] = cu.get(int(cat[r]), 0) + 1
                if sum(cu.values()) > cap or set(cu) & mobile or not (bondable(P, cu, cu) and bondable(P, wu, cu)):
                    continue
                cands.append((not conducts_law(P, cu, bond_max), r, sets, cu))
        cands.sort(key=lambda c: (c[0], c[1], -c[2]))          # law-plausible first, then reaction, more sets first
        for implausible, r, sets, cu in cands:
            ok = False
            s_lo = strength if implausible else max(strength, law_props(P, cu)["th"])
            for s2 in range(min(s_lo, bond_max), bond_max + 1):
                tried["chamber"] += 1
                ct = chamber_test(backend, state, layout, wu, cu, s2, r, n_act, period)
                gain = ct["activated"]["reactions"] - ct["idle"]["reactions"]
                if gain >= min_gain and (idle_max is None or ct["idle"]["reactions"] <= idle_max):
                    ok, s_used = True, s2
                    break
            if not ok:
                continue
            product = int(np.argmax(prod[r] - reac[r]))
            iu, it = find_inert(wu)
            if iu is not None:
                return MachineDesign(wire_units=wu, chamber_units=cu, inert_units=iu, bond_strength=s_used,
                                     reaction=r, product=product, period=period,
                                     scratch={"wire": wt, "chamber": ct, "inert": it, "tried": tried})
            if not require_inert:
                return MachineDesign(wire_units=wu, chamber_units=cu, inert_units=None, bond_strength=s_used,
                                     reaction=r, product=product, period=period,
                                     scratch={"wire": wt, "chamber": ct, "inert": None, "tried": tried})
    raise LookupError(f"no wire + chamber machine found (tried {tried})")
