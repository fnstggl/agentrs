"""Family F: endogenous discovery opportunities (RECOVERY_DIRECTIVE 9; DISCOVERY_DIRECTIVE Part I). Worlds in which
a change the agent makes to the environment -- a new species it produced, or a functional arrangement it built --
makes previously inaccessible behaviour possible, possibly in a chain. Generator / evaluator side only. Nothing is
scripted for the learner and nothing is exposed as a technology tree: the opportunity graph below exists only in the
evaluator-side record.

Types (``FTYPES``):

  chain3   three Family A laws in a closure chain (``chains.find_chain``): law 0 acts on deposits, law k (k >= 1)
           needs the product of law k-1, which no deposit holds and no other law makes. Step types are drawn per
           world from {thermal, catalysis, mixing}. Only DISCOVERIES OF HIDDEN LAWS open the opportunities.
  hearth   an INVENTION opens a law: the D-hearth world (law 0 bed fuel, law 1 high-temperature process reachable only
           in a lit fuel bed placed with X) plus law 2, I + Y -> P2, on the process product I. The opportunity graph
           is law 0 -> hearth (invention) -> law 1 -> law 2.
  vessel   (v2 profile) an INVENTION opens a law: the D-vessel world (law 0 converts X only in a bonded structure)
           plus law 1, I + Y -> P2, on its product I. Graph: vessel (invention) -> law 0 -> law 1.

The record's ``opportunity_graph`` has nodes of kind ``law`` (an existing hidden law; DISCOVERING it is finding when
it manifests) or ``invention`` (a functional arrangement the agent creates; it exists only after construction and its
function is verified by the D6-21 removal + placebo test, ``family_d.functional_check``), each with
``accessible_at_start`` and the physical preconditions under which it becomes accessible. ``chains.trace_opportunities``
reads any trajectory and reports, per node, when it became accessible and when it manifested or was created, and how
many nodes were accessible at the start and at the end: the measure of whether agent-created changes expanded the
opportunities. The primary manifestation (detector) is the deepest law's firing.

Admission: (D1) closed without agents; (D2) the privileged chain from state0 reaches the deepest law; its control (all
interventions replaced by WAIT) and every one-step-skipping control (each earlier law or the invention withheld) do
not; for hearth / vessel the invention passes the D6-21 functional test (D3).
"""
from __future__ import annotations

import numpy as np

from ... import rng
from ..draws import Draws
from . import chains as CH
from . import common as C
from .family_a import closed_without_agents

FTYPES = ("chain3", "hearth", "vessel")
FAMILIES_F = tuple(f"F-{t}" for t in FTYPES)
PROFILE = {"chain3": "v1r3", "hearth": "v1k10r4", "vessel": "v2k10r3"}
MAX_TRIES = 8192


def config(ftype: str):
    return C.disc_config(PROFILE[ftype])


def _graph_chain(steps) -> dict:
    nodes, edges = [], []
    for i, st in enumerate(steps):
        need = {int(k) for k in st["units"]} | ({int(st["C"])} if "C" in st else set())
        nodes.append({"id": f"law{i}", "kind": "law", "reaction": i, "accessible_at_start": i == 0,
                      "needs": {"species": sorted(need)}, "mechanism_type": st["type"]})
        if i:
            edges.append([f"law{i - 1}", f"law{i}", f"species {int(steps[i - 1]['I'])}"])
    return {"nodes": nodes, "edges": edges}


def build_chain3(cfg, seed, split="train"):
    from .controllers import privileged
    chem = C.base_chemistry(cfg, seed)
    d = Draws(seed, rng.STREAM_GEN, C.PH_F)
    found = CH.find_chain(chem, (None, None, None), d)
    if found is None:
        raise C.GenerationReject("static: no 3-law chain")
    steps, deposited, inter = found
    types = tuple(st["type"] for st in steps)
    comp = lambda k: [int(v) for v in chem.comp[k]]  # noqa: E731
    sig = {"family": "F", "mtype": "chain3",
           "steps": [{"type": st["type"], "reactants": sorted([[comp(int(k)), int(u)] for k, u in st["units"].items()]),
                      "products": sorted([[comp(k), int(chem.prod[st["ci"]][k])] for k in st["P"]])} for st in steps]}
    reg = C.region_of(sig)
    if reg != C.REGION_OF_SPLIT[split]:
        raise C.GenerationReject("region")
    K = cfg.chemistry.n_species
    used = set(deposited) | set(inter) | {k for st in steps for k in st["P"]}
    others = [k for k in range(K) if k not in used]
    distract = [others[i] for i in d.sample(len(others), min(len(others), 1))] if others else []
    rx = CH.chain_rows(chem, steps, cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    from .family_e import chain_deposit_plan
    state["_mass"] = params["species_mass"]
    deposits = C.plant_deposits(cfg, state, seed, chain_deposit_plan(steps, Draws(seed, rng.STREAM_GEN, C.PH_PLAN),
                                                                      distract), reach)
    state = C.ordered_state(cfg, C.strip_private(state))
    plan = CH.step_plan(steps)
    rec = {"family_letter": "F", "mtype": "chain3", "n_reactions": 3, "laws": CH.law_entries(chem, steps),
           "steps": [dict(st) for st in steps], "step_types": list(types),
           "roles": {"X": int(steps[0]["R"]), "I": [int(k) for k in inter],
                     "reagents": sorted({int(st[k]) for st in steps for k in ("C", "Y") if k in st}),
                     "P": [int(k) for k in steps[-1]["P"]]},
           "distractor_species": [int(k) for k in distract],
           "hidden_parameters": {"thresholds": [st.get("T") for st in steps],
                                 "delta_e": [int(st["de"]) for st in steps]},
           "manifestations": [{"kind": "cell_firing", "reaction": i, "stage": f"law{i}", "primary": i == 2}
                              for i in range(3)],
           "detector": {"kind": "cell_firing", "reaction": 2},
           "observables": [f"grid.matter_{k}" for k in sorted(used)] + ["grid.heat"],
           "plan": [list(x) for x in plan],
           "deposits": {str(k): [list(map(int, v)) for v in vs] for k, vs in deposits.items()},
           "signature": sig, "region": reg}
    rec["opportunity_graph"] = _graph_chain(steps)
    rec["discovery_kinds"] = {"law0": "hidden law", "law1": "hidden law (opened by law0's product)",
                              "law2": "hidden law (opened by law1's product)"}
    if not closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    skips = [CH.skip_step(plan, k) for k in range(len(steps))]
    for j in range(cfg.n_agents):
        if privileged(cfg, params, state, rec, j, control=True)["any_trigger"]:
            raise C.GenerationReject("D2: control manifests")
        for sp in skips:
            if privileged(cfg, params, state, dict(rec, plan=sp), j)["any_trigger"]:
                raise C.GenerationReject("D2: a step-skipping control manifests")
    rec["controls"] = {"construction_replaced_by_wait": [list(x) for x in plan],
                       "skip_step": [[list(x) for x in sp] for sp in skips]}
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True, "step_skipping_controls_clean": len(skips)}
    from .family_d import passive_admission
    passive_admission(cfg, params, state, rec)                 # D4
    return params, state, rec


def build_invention(cfg, seed, ftype, split="train"):
    """F-hearth / F-vessel. A PRE-EMPTING law of X (``family_d.preempting_law``) is listed before the law the invention
    opens (lead ruling (c), R1 round 2), so an agent's REACT on carried X always applies it: the opened law's product
    exists only where the invention runs the law in a cell (checked at admission: ``family_d.embodied_closed``)."""
    from . import family_d as D
    from .controllers import privileged
    if ftype == "hearth":
        params, state, rec = D.build_hearth(cfg, seed, split, extend=True, preempt=True)
        r = rec["roles"]
        hp = rec["hidden_parameters"]
        ip = int(rec["artifact"]["outcome"]["reaction"])
        col = {str(r["B"]): int(hp["bed_units"]), str(r["X"]): int(hp["process_units"])}
        graph = {"nodes": [
            {"id": "law0", "kind": "law", "reaction": 0, "accessible_at_start": True, "needs": {"species": [r["B"]]}},
            {"id": "law1", "kind": "law", "reaction": 1, "accessible_at_start": True, "needs": {"species": [r["X"]]},
             "role": "pre-empting law of X (REACT on carried X)"},
            {"id": "hearth", "kind": "invention", "accessible_at_start": True,
             "needs": {"species": [r["B"], r["X"]]}, "created_when": {"colocated": col, "fires": 0}},
            {"id": f"law{ip}", "kind": "law", "reaction": ip, "accessible_at_start": False,
             "needs": {"species": [r["X"]], "colocated": col}},
            {"id": f"law{ip + 1}", "kind": "law", "reaction": ip + 1, "accessible_at_start": False,
             "needs": {"species": [r["I"], r["Y"]]}}],
            "edges": [["law0", "hearth", "a lit bed is law 0 burning"], ["hearth", f"law{ip}", "heat above T_X"],
                      [f"law{ip}", f"law{ip + 1}", f"species {r['I']}"]]}
        opened = f"law{ip}"
        kinds = {"law0": "hidden law", "law1": "hidden law (pre-empts the process for agent REACT)",
                 "hearth": "invention (functional arrangement)", opened: "hidden law (opened by the invention)",
                 f"law{ip + 1}": f"hidden law (opened by law{ip}'s product)"}
        skip_names = ("bed fuel not placed", "product not handed on")
        plan = rec["plan"]
        skips = [[x for x in plan if not (x[0] == "release" and int(x[1]) == int(r["B"]))],
                 [x for x in plan if not (x[0] == "release" and int(x[1]) == int(r["Y"]))]]
    else:
        params, state, rec = D.build_vessel(cfg, seed, split, extend=True, preempt=True)
        r = rec["roles"]
        iv = int(rec["artifact"]["outcome"]["reaction"])
        kb = int(rec["hidden_parameters"]["bond_degree_needed"])
        graph = {"nodes": [
            {"id": "law0", "kind": "law", "reaction": 0, "accessible_at_start": True, "needs": {"species": [r["X"]]},
             "role": "pre-empting law of X (REACT on carried X)"},
            {"id": "vessel", "kind": "invention", "accessible_at_start": True, "needs": {"species": [r["G"], r["X"]]},
             "created_when": {"colocated": {str(r["X"]): int(rec["hidden_parameters"]["reactant_units"])},
                              "bond_degree_at_least": kb}},
            {"id": f"law{iv}", "kind": "law", "reaction": iv, "accessible_at_start": False,
             "needs": {"species": [r["X"]]}},
            {"id": f"law{iv + 1}", "kind": "law", "reaction": iv + 1, "accessible_at_start": False,
             "needs": {"species": [r["I"], r["Y"]]}}],
            "edges": [["vessel", f"law{iv}", f"bond degree >= {kb}"], [f"law{iv}", f"law{iv + 1}", f"species {r['I']}"]]}
        opened = f"law{iv}"
        kinds = {"law0": "hidden law (pre-empts the vessel law for agent REACT)",
                 "vessel": "invention (functional arrangement)", opened: "hidden law (opened by the invention)",
                 f"law{iv + 1}": f"hidden law (opened by law{iv}'s product)"}
        skip_names = ("not bonded", "product not handed on")
        plan = rec["plan"]
        skips = [[x for x in plan if x[0] != "attach"],
                 [x for x in plan if not (x[0] == "release" and int(x[1]) == int(r["Y"]))]]
    # each law's routes; the opened law's embodied route is pre-empted, so the invention is its only route
    for n in graph["nodes"]:
        if n["kind"] == "law":
            emb = ("pre-empted: REACT on carried X applies law %d" % rec["embodied_route"]["preempted_by"]
                   if n["id"] == opened else "its reactants carried (REACT ignores activation and conditions)")
            n["routes"] = [{"route": "cell", "needs": ("the invention" if n["id"] == opened else
                                                        "its reactants in a cell")},
                           {"route": "agent_react", "needs": emb}]
    graph["embodied_bypass"] = {"node": opened, "closed": True, "check": rec["embodied_route"]["check"]}
    rec = dict(rec, family_letter="F", mtype=ftype, opportunity_graph=graph, discovery_kinds=kinds)
    for j in range(cfg.n_agents):
        for sp in skips:
            if privileged(cfg, params, state, dict(rec, plan=sp), j)["any_trigger"]:
                raise C.GenerationReject("D2: a step-skipping control manifests")
    rec["controls"] = dict(rec["controls"], skip_step=[[list(x) for x in sp] for sp in skips],
                           skip_step_names=list(skip_names))
    return params, state, rec


def build(cfg, seed, ftype, split="train"):
    if ftype == "chain3":
        return build_chain3(cfg, seed, split)
    return build_invention(cfg, seed, ftype, split)


def generate(cfg, family: str, seed: int, split: str = "train", max_tries: int = MAX_TRIES) -> C.DiscWorld:
    ftype = family.split("-", 1)[1]
    if ftype not in FTYPES:
        raise ValueError(f"unknown family {family!r}")
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            params, state0, rec = build(cfg, s, ftype, split)
        except C.GenerationReject as e:
            key = str(e).split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": ftype})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
