"""Mechanism chains over Family A mechanism types (families E and F; WS-FAM). GENERATOR / EVALUATOR SIDE ONLY.

A chain is a list of steps; each step is one law of a Family A mechanism type acting on the previous step's PRODUCT
(an intermediate species that no deposit holds), so a later law becomes accessible only after an earlier one has
manifested. Step types (v1 primitives; the same structural rules as ``family_a.eligible``):

  thermal    R -> products, -12 <= delta_e <= 0, activation T in [16, 40]   (heat the cell holding R)
  catalysis  R -> products with catalyst C (a deposit species), delta_e >= 0  (bring C to R)
  mixing     R + Y -> products (Y a deposit species), delta_e >= 0            (bring Y to R)

Step 1's R is a deposit species X. Every reagent (C, Y) is a deposit species; every intermediate (the product a
step hands on) is held by no deposit and is a product of no other law. The laws are picked from the seed's own
atom-conserving candidate set (``gen.chemistry.enumerate_candidates``): a SELECTION, the simulators are unchanged.

Also here: the privileged chain plan (gather every reagent, face X, run the steps in that cell) and the evaluator-side
OPPORTUNITY GRAPH of a world (nodes: hidden laws and, for family F, inventions = functional arrangements; edges:
"enables"), with ``trace_opportunities`` which reads a trajectory and reports, per node, when it first became
ACCESSIBLE (its preconditions physically present) and when it first MANIFESTED / was CREATED.
"""
from __future__ import annotations

import numpy as np

from ... import rng
from ..draws import Draws
from . import common as C

STEP_TYPES = ("thermal", "catalysis", "mixing")
T_RANGE = (16, 40)
DE_ENDO_MAX = 12


def _nz(v):
    return [int(k) for k in np.flatnonzero(v)]


def step_candidates(chem, stype: str, R: int | None) -> list:
    """Candidate indices of a step of type ``stype`` whose reactant set contains R (None: any first reactant)."""
    out = []
    K = chem.reac.shape[1]
    for ci in range(len(chem.cands)):
        reac, prod, de = chem.reac[ci], chem.prod[ci], int(chem.delta_e[ci])
        nz = _nz(reac)
        if R is not None and R not in nz:
            continue
        if stype == "thermal":
            ok = len(nz) == 1 and -DE_ENDO_MAX <= de <= 0
        elif stype == "catalysis":
            ok = len(nz) == 1 and de >= 0 and any(reac[k] == 0 and prod[k] == 0 for k in range(K))
        elif stype == "mixing":
            ok = len(nz) == 2 and int(reac.sum()) == 2 and de >= 0
        else:
            raise ValueError(stype)
        if ok:
            out.append(ci)
    return out


def _valid(steps, deposited, inter) -> bool:
    """Intermediates: held by no deposit, consumed by no step other than the next, made by no other step; reagents
    (C, Y) of a step are made by no other step."""
    for i, I in enumerate(inter):
        if I in deposited:
            return False
        for j, st in enumerate(steps):
            if j != i + 1 and (str(I) in st["units"] or st.get("C") == I):
                return False
            if j != i and I in st["P"]:
                return False
    for j, st in enumerate(steps):
        for k in (st.get("C"), st.get("Y")):
            if k is not None and any(q != j and k in other["P"] for q, other in enumerate(steps)):
                return False
    return True


def enumerate_chains(chem, types, max_chains: int = 4096) -> list:
    """Every chain of len(types) steps (types[i] in STEP_TYPES, or None = any type) over the seed's candidates, in a
    fixed order (exhaustive: the candidate sets are small). Each chain is (steps, deposited, intermediates); a step
    is {"ci", "type", "de", "units", "R", "P", "I" (handed on, not on the last step), "C" | "Y" (reagent)}. Thermal
    thresholds are drawn later (``draw_thresholds``)."""
    K = chem.reac.shape[1]
    out = []

    def rec(i, R, steps, deposited, inter):
        if len(out) >= max_chains:
            return
        if i == len(types):
            if _valid(steps, deposited, inter):
                out.append(([dict(st) for st in steps], sorted(deposited), list(inter)))
            return
        for t in ([types[i]] if types[i] is not None else STEP_TYPES):
            for ci in step_candidates(chem, t, R):
                reac, prod = chem.reac[ci], chem.prod[ci]
                nz = _nz(reac)
                base = {"ci": int(ci), "type": t, "de": int(chem.delta_e[ci]), "units": {str(k): int(reac[k]) for k in nz},
                        "P": _nz(prod)}
                firsts = ([nz[0], nz[1]] if t == "mixing" else [nz[0]]) if R is None else [R]
                for r0 in firsts:
                    st = dict(base, R=int(r0))
                    dep = set(deposited) | ({int(r0)} if R is None else set())
                    if t == "mixing":
                        st["Y"] = int([k for k in nz if k != r0][0])
                        dep.add(st["Y"])
                    cats = [k for k in range(K) if reac[k] == 0 and prod[k] == 0] if t == "catalysis" else [None]
                    for c in cats:
                        st2 = dict(st)
                        dep2 = set(dep)
                        if c is not None:
                            st2["C"] = int(c)
                            dep2.add(int(c))
                        if i + 1 < len(types):
                            for I in st2["P"]:
                                if I in dep2 or I in inter:
                                    continue
                                rec(i + 1, I, steps + [dict(st2, I=int(I))], dep2, inter + [int(I)])
                        else:
                            rec(i + 1, None, steps + [st2], dep2, inter)
    rec(0, None, [], set(), [])
    return out


def draw_thresholds(steps, d: Draws) -> list:
    for st in steps:
        if st["type"] == "thermal":
            st["T"] = d.between(max(T_RANGE[0], -st["de"]), T_RANGE[1])
    return steps


def find_chain(chem, types, d: Draws, tries: int = 0):
    """One chain of the given step types (None = any), drawn uniformly from ``enumerate_chains``, with its thermal
    thresholds drawn; None if there is none. (``tries`` is kept for call compatibility.)"""
    chains = enumerate_chains(chem, types)
    if not chains:
        return None
    steps, deposited, inter = chains[d.below(len(chains))]
    return draw_thresholds(steps, d), deposited, inter


def chain_rows(chem, steps, cfg) -> dict:
    """rx params of a chain, one law per step in step order: thermal -> activation T; catalysis -> catalyst C;
    mixing -> activation 0."""
    picks = [st["ci"] for st in steps]
    acts = [st.get("T", 0) if st["type"] == "thermal" else 0 for st in steps]
    cats = [st.get("C", -1) if st["type"] == "catalysis" else -1 for st in steps]
    return C.reaction_rows(chem, picks, acts, cats, cfg)


def law_entries(chem, steps, offset: int = 0) -> list:
    out = []
    for i, st in enumerate(steps):
        ci = st["ci"]
        out.append({"reaction": offset + i, "reactants": C.species_dict(chem.reac[ci]),
                    "products": C.species_dict(chem.prod[ci]),
                    "catalyst": int(st.get("C", -1)) if st["type"] == "catalysis" else -1,
                    "activation": int(st.get("T", 0)) if st["type"] == "thermal" else 0,
                    "delta_e": int(st["de"]), "mechanism_type": st["type"],
                    "hands_on": (int(st["I"]) if "I" in st else None)})
    return out


def step_plan(steps, offset: int = 0) -> list:
    """Privileged chain plan: gather every reagent (catalysts and co-reactants, one unit each), face a cell holding
    the first reactant (and none of the reagents), then run the steps there in order."""
    plan, need = [], {}
    for st in steps:                                  # total units per reagent species (steps may share one)
        if st["type"] == "catalysis":
            need[int(st["C"])] = need.get(int(st["C"]), 0) + 1
        elif st["type"] == "mixing":
            Y = int(st["Y"])
            need[Y] = need.get(Y, 0) + int(st["units"][str(Y)])
    for k, n in need.items():
        plan.append(("grasp", int(k), int(n)))
    plan.append(("face", int(steps[0]["R"]), sorted(need)))
    for i, st in enumerate(steps):
        want = [int(st["I"])] if "I" in st else [int(k) for k in st["P"]]
        if st["type"] == "thermal":
            plan.append(("heat_until", want, 32))
        else:
            plan.append(("release", int(st["C"] if st["type"] == "catalysis" else st["Y"]), 1))
            plan.append(("wait_until", want, 6))
    plan.append(("wait", 8))
    return plan


def skip_step(plan, k: int) -> list:
    """The plan with step k's intervention replaced by WAIT (its release or its heating), all else unchanged."""
    out, i = [], -1
    for st in plan:
        st = list(st)
        if st[0] in ("heat_until", "release"):
            i += 1
            if i == k:
                out.append(["wait", 6 if st[0] == "release" else int(st[2])])
                continue
        out.append(st)
    return out


# ------------------------------------------------------------------------------------------------ opportunity graph
def opportunity_graph(record: dict) -> dict:
    """The evaluator-side opportunity graph of a family E / F world: {"nodes": [{"id", "kind" ("law" | "invention"),
    "reaction" | "artifact", "accessible_at_start", "needs": {...}}], "edges": [[from, to, "via"]]}. Built from the
    record only (never shown to a learner)."""
    return record.get("opportunity_graph", {})


def trace_opportunities(cfg, params, record, states: list, events: list) -> dict:
    """Per node of the record's opportunity graph, from a trajectory (states[t], events[t] = the tick t -> t + 1):
    the first tick its preconditions were physically present ("accessible": every reactant / catalyst species of the
    law present somewhere in a cell or a carry; for an invention node, its precondition predicate) and the first tick
    it MANIFESTED (a law: its reaction fired in a cell or by an agent REACT) or was CREATED (an invention: its
    construction predicate held). Nodes that never became accessible stay None. Reports the number of nodes accessible
    at the start, at the end and at some tick ("ever_accessible"; "opened" = ever - at start: the expansion of the
    accessible set by the trajectory), and whether manifestations respect the graph's edges."""
    g = opportunity_graph(record)
    out = {"nodes": {}, "accessible_at_start": 0, "accessible_at_end": 0}
    if not g:
        return out
    for node in g["nodes"]:
        acc, man = None, None
        for t, (s, ev) in enumerate(zip(states[1:], events)):
            if acc is None and _accessible(params, node, states[t]):
                acc = t
            if man is None and _manifested(cfg, params, node, states[t], s, ev):
                man = t + 1
        out["nodes"][node["id"]] = {"kind": node["kind"], "accessible_first_tick": acc, "manifested_first_tick": man,
                                    "accessible_at_start": node.get("accessible_at_start")}
    out["accessible_at_start"] = sum(1 for n in g["nodes"] if _accessible(params, n, states[0]))
    out["accessible_at_end"] = sum(1 for n in g["nodes"] if _accessible(params, n, states[-1]))
    out["ever_accessible"] = sum(1 for v in out["nodes"].values() if v["accessible_first_tick"] is not None)
    out["opened"] = out["ever_accessible"] - out["accessible_at_start"]     # opportunities the trajectory opened
    out["manifested"] = sum(1 for v in out["nodes"].values() if v["manifested_first_tick"] is not None)
    out["order_respects_edges"] = all(
        out["nodes"][b]["manifested_first_tick"] is None or
        (out["nodes"][a]["manifested_first_tick"] is not None and
         out["nodes"][a]["manifested_first_tick"] <= out["nodes"][b]["manifested_first_tick"])
        for a, b, _ in g["edges"])
    return out


def _present(state, k) -> bool:
    return int(np.asarray(state["cell_matter"])[..., int(k)].sum()) + int(np.asarray(state["agent_carry"])[:, int(k)].sum()) > 0


def _accessible(params, node, state) -> bool:
    need = node.get("needs", {})
    if not all(_present(state, k) for k in need.get("species", [])):
        return False
    if need.get("colocated"):
        m = np.asarray(state["cell_matter"])
        ok = np.ones(m.shape[:2], bool)
        for k, u in need["colocated"].items():
            ok &= m[:, :, int(k)] >= int(u)
        if not ok.any():
            return False
    return True


def _manifested(cfg, params, node, s0, s1, ev) -> bool:
    if node["kind"] == "law":
        r = int(node["reaction"])
        if int(np.asarray(ev["rx_cell_count"])[r]) > 0 or int(np.asarray(ev["rx_agent_count"])[r]) > 0:
            return True
        return False
    pred = node.get("created_when", {})
    m = np.asarray(s1["cell_matter"])
    ok = np.ones(m.shape[:2], bool)
    for k, u in pred.get("colocated", {}).items():
        ok &= m[:, :, int(k)] >= int(u)
    if pred.get("fires") is not None:
        if int(np.asarray(ev["rx_cell_count"])[int(pred["fires"])]) == 0:
            return False
    if pred.get("bond_degree_at_least") is not None and "cell_bond" in s1:
        from ...law import bond_degree
        ok &= np.asarray(bond_degree(np, np.asarray(s1["cell_bond"]))) >= int(pred["bond_degree_at_least"])
    return bool(ok.any())
