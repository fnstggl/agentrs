"""Family E: compositional mechanisms (RECOVERY_DIRECTIVE 9; DISCOVERY_DIRECTIVE Part I). Two independently
learnable Family A mechanisms whose COMBINATION enables a capability neither gives alone. Generator / evaluator side
only; nothing here reaches a learner.

Composite types (``ETYPES``; chains of ``chains.py`` over the seed's own candidate reactions):

  catmix   law 0 catalysis  X -> I (+...) with catalyst C        law 1 mixing  I + Y -> P
  heatmix  law 0 thermal    X -> I (+...) at heat >= T            law 1 mixing  I + Y -> P
  ignheat  law 0 ignition   B -> ... (bed fuel, the D-hearth bed) law 1 thermal X -> P at T_X above what heating X
           where it lies reaches (the D-hearth world: the composite of A-ignition and A-thermal is the hearth)

The intermediate I is held by no deposit, so the composite outcome (law 1 fires: P made from law 0's product, or
for ignheat X processed in a lit bed) needs both mechanisms, in order.

MATCHED VARIANT WORLDS (same seed walk, so the same species, compositions, laws, terrain, agents and deposits),
named ``E-<type>/<variant>``:

  (composite)  E-<type>      both laws
  c1           E-<type>/c1   law 0 alone (its component mechanism, discoverable alone); = the ablation without law 1
  c2           E-<type>/c2   law 1 alone, made discoverable alone: catmix / heatmix: deposits of I are planted;
                             ignheat: law 1's threshold is lowered into the A-thermal range [16, 40] (the same
                             reaction, reachable by plain heating; the composite's threshold is the hearth window)
  a1           E-<type>/a1   ablation: law 1 alone WITHOUT what c2 adds (no I deposits / the hearth threshold): the
                             composite outcome is impossible (checked)
  a2           E-<type>/a2   ablation: law 0 alone (identical world to c1; listed so that both ablations are named)

Each component remains discoverable alone (c1, c2 privileged plans manifest) without providing the combined solution
(c1 has no law 1; c2 has no law 0: in c2 the composite route from X does not exist). The transfer protocol (Part III
18): learners trained on c1 and c2 pools (other seeds) against learners from scratch, at matched transitions; the
gain is measured in transitions to the composite outcome on composite pools. Ablation pools establish the causal
dependency of the composite on each law.
"""
from __future__ import annotations

import numpy as np

from ... import rng
from ..draws import Draws
from . import chains as CH
from . import common as C
from .family_a import closed_without_agents

ETYPES = ("catmix", "heatmix", "ignheat")
VARIANTS = ("", "c1", "c2", "a1", "a2")
FAMILIES_E = tuple(f"E-{t}" for t in ETYPES)
FAMILIES_E_ALL = tuple(f"E-{t}" + (f"/{v}" if v else "") for t in ETYPES for v in VARIANTS)
CHAIN_TYPES = {"catmix": ("catalysis", "mixing"), "heatmix": ("thermal", "mixing")}
MAX_TRIES = 2048


def config(etype: str):
    return C.disc_config("v1")


def parse(family: str) -> tuple:
    base, _, v = family.partition("/")
    t = base.split("-", 1)[1]
    if t not in ETYPES or v not in VARIANTS:
        raise ValueError(f"unknown family {family!r}")
    return t, v


# ------------------------------------------------------------------------------------------------ chain composites
def design_chain(cfg, seed, etype, region):
    chem = C.base_chemistry(cfg, seed)
    d = Draws(seed, rng.STREAM_GEN, C.PH_E)
    found = CH.find_chain(chem, CHAIN_TYPES[etype], d, tries=24)
    if found is None:
        raise C.GenerationReject("static: no chain of the type")
    steps, deposited, inter = found
    comp = lambda k: [int(v) for v in chem.comp[k]]  # noqa: E731
    sig = {"family": "E", "mtype": etype,
           "steps": [{"type": st["type"], "reactants": sorted([[comp(int(k)), int(u)] for k, u in st["units"].items()]),
                      "products": sorted([[comp(k), int(chem.prod[st["ci"]][k])] for k in st["P"]])} for st in steps]}
    reg = C.region_of(sig)
    if region is not None and reg != region:
        raise C.GenerationReject("region")
    K = cfg.chemistry.n_species
    used = set(deposited) | set(inter) | {k for st in steps for k in st["P"]}
    others = [k for k in range(K) if k not in used]
    distract = [others[i] for i in d.sample(len(others), min(len(others), 1 + d.below(2)))] if others else []
    return chem, {"steps": steps, "deposited": deposited, "inter": inter, "signature": sig, "region": reg,
                  "distractors": distract}


def chain_deposit_plan(steps, d: Draws, distractors) -> list:
    st0 = steps[0]
    X = int(st0["R"])
    plan = [(X, 2 + d.below(2), max(2, 2 * int(st0["units"][str(X)])), 8)]
    for st in steps:
        if st["type"] == "catalysis":
            plan.append((int(st["C"]), 2, 1, 6))
        if st["type"] == "mixing":
            Y = int(st["Y"])
            plan.append((Y, 2, max(2, int(st["units"][str(Y)])), 8))
    for k in distractors:
        plan.append((int(k), 1 + d.below(2), 1, 8))
    return plan


def _rows_subset(rows, idx):
    return {k: np.asarray(v)[idx].copy() for k, v in rows.items()}


def build_chain(cfg, seed, etype, split="train"):
    """Composite world of a chain type and the data needed for its variants."""
    from .controllers import privileged
    chem, m = design_chain(cfg, seed, etype, C.REGION_OF_SPLIT[split])
    steps = m["steps"]
    rx = CH.chain_rows(chem, steps, cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    state["_mass"] = params["species_mass"]
    deposits = C.plant_deposits(cfg, state, seed, chain_deposit_plan(steps, d, m["distractors"]), reach)
    state = C.ordered_state(cfg, C.strip_private(state))
    plan = CH.step_plan(steps)
    laws = CH.law_entries(chem, steps)
    I = int(m["inter"][0])
    rec = {"family_letter": "E", "mtype": etype, "variant": "composite", "n_reactions": 2, "laws": laws,
           "steps": [{k: v for k, v in st.items()} for st in steps],
           "roles": {"X": int(steps[0]["R"]), "I": I, "P": [int(k) for k in steps[1]["P"]],
                     **({"C": int(steps[0]["C"])} if "C" in steps[0] else {}), "Y": int(steps[1]["Y"])},
           "distractor_species": [int(k) for k in m["distractors"]],
           "hidden_parameters": {"threshold": steps[0].get("T"), "delta_e": [int(st["de"]) for st in steps]},
           "components": [{"law": 0, "mechanism_type": steps[0]["type"], "variant": "c1"},
                          {"law": 1, "mechanism_type": steps[1]["type"], "variant": "c2"}],
           "composite_outcome": {"kind": "cell_firing", "reaction": 1,
                                 "meaning": "law 1 fires on law 0's product (P made from X)"},
           "manifestations": [{"kind": "cell_firing", "reaction": 0, "stage": "component_0"},
                              {"kind": "cell_firing", "reaction": 1, "stage": "composite", "primary": True}],
           "detector": {"kind": "cell_firing", "reaction": 1},
           "observables": [f"grid.matter_{k}" for k in sorted({int(steps[0]["R"]), I, *steps[1]["P"]})] +
                          (["grid.heat"] if steps[0]["type"] == "thermal" else []),
           "plan": [list(x) for x in plan], "deposits": {str(k): [list(map(int, v)) for v in vs]
                                                         for k, vs in deposits.items()},
           "signature": m["signature"], "region": m["region"]}
    rec["opportunity_graph"] = chain_graph(rec)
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
    passive_admission(cfg, params, state, rec)                 # D4 (the composite outcome is never passive)
    return chem, params, state, rec, {"rx": rx, "steps": steps, "deposits": deposits, "m": m}


def chain_graph(rec) -> dict:
    """Opportunity graph of a 2-law chain: law 0 is accessible at the start; law 1 needs I (made only by law 0)."""
    st = rec["steps"]
    n0 = {"id": "law0", "kind": "law", "reaction": 0, "accessible_at_start": True,
          "needs": {"species": sorted({int(k) for k in st[0]["units"]} | ({int(st[0]["C"])} if "C" in st[0] else
                                                                           set()))}}
    n1 = {"id": "law1", "kind": "law", "reaction": 1, "accessible_at_start": False,
          "needs": {"species": sorted({int(k) for k in st[1]["units"]})}}
    return {"nodes": [n0, n1], "edges": [["law0", "law1", f"species {int(rec['roles']['I'])}"]]}


def variant_chain(cfg, seed, chem, params, state, rec, extra, v):
    """Derive a matched variant world (see the module docstring)."""
    from .controllers import privileged
    steps = extra["steps"]
    if v == "":
        return params, state, rec
    keep = [0] if v in ("c1", "a2") else [1]
    rx = _rows_subset(extra["rx"], keep)
    p2 = C.assemble_params(cfg, seed, chem, rx)
    s2 = {k: np.array(val, copy=True) for k, val in state.items()}
    I = int(rec["roles"]["I"])
    st = steps[keep[0]]
    if v == "c2":
        reach = np.zeros((cfg.height, cfg.width), bool)
        for j in range(cfg.n_agents):
            reach |= C.reachable_mask(s2["cell_terrain"], tuple(s2["agent_pos"][j]))
        reach &= np.asarray(s2["cell_matter"]).sum(-1) == 0
        s2 = dict(s2)
        s2["_mass"] = p2["species_mass"]
        need = int(st["units"][str(I)])
        dep = C.plant_deposits(cfg, s2, seed ^ 0x2E2E2E2E, [(I, 2, max(2, 2 * need), 8)], reach)
        s2 = C.ordered_state(cfg, C.strip_private(s2))
    laws = [dict(rec["laws"][keep[0]], reaction=0)]
    r2 = dict(rec, variant=v, n_reactions=1, laws=laws, steps=[st],
              detector={"kind": "cell_firing", "reaction": 0},
              manifestations=[{"kind": "cell_firing", "reaction": 0, "primary": True,
                               "stage": f"component_{keep[0]}"}])
    r2.pop("controls", None)
    r2.pop("feasibility", None)
    r2.pop("passive_check", None)                          # D4 is a property of the composite
    r2["matched_to"] = {"composite_seed_used": int(seed), "composite_record_fingerprint_basis": "signature"}
    if v in ("c1", "a2"):
        sub = CH.step_plan([st])
        r2["plan"] = [list(x) for x in sub]
        r2["opportunity_graph"] = {"nodes": [dict(rec["opportunity_graph"]["nodes"][0])], "edges": []}
    elif v == "c2":
        sub = CH.step_plan([dict(st, R=I)])
        r2["plan"] = [list(x) for x in sub]
        r2["deposits"] = dict(rec["deposits"], **{str(I): [list(map(int, x)) for x in dep[I]]})
        n1 = dict(rec["opportunity_graph"]["nodes"][1], reaction=0, accessible_at_start=True)
        r2["opportunity_graph"] = {"nodes": [n1], "edges": []}
    else:                                                   # a1: law 1 alone, nothing supplies I
        r2["plan"] = [list(x) for x in rec["plan"]]
        n1 = dict(rec["opportunity_graph"]["nodes"][1], reaction=0, accessible_at_start=False)
        r2["opportunity_graph"] = {"nodes": [n1], "edges": []}
    if not closed_without_agents(cfg, p2, s2, r2, cfg.horizon):
        raise C.GenerationReject(f"D1: variant {v} manifests without agents")
    runs = [privileged(cfg, p2, s2, r2, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if v == "a1":
        if any(r["any_trigger"] for r in runs):
            raise C.GenerationReject("D2: ablation a1 manifests")
        r2["feasibility"] = {"label": "privileged-feasibility-reference", "ablation": True,
                             "composite_plan_manifests": False}
        return p2, s2, r2
    if not ok:
        raise C.GenerationReject(f"D2: variant {v} plan fails")
    best = min(ok, key=lambda r: r["tick"])
    r2["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                         "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")}}
    return p2, s2, r2


# ------------------------------------------------------------------------------------------------ ignheat (hearth)
def build_ignheat(cfg, seed, split, v, base=None):
    """The D-hearth world is the ignheat composite (A-ignition x A-thermal at a hearth threshold). ``base``: the
    already built (params, state, record) of D.build_hearth for this seed."""
    from . import family_d as D
    from .controllers import privileged
    params, state, rec = base if base is not None else D.build_hearth(cfg, seed, split)
    rec = dict(rec, family_letter="E", mtype="ignheat", variant="composite",
               components=[{"law": 0, "mechanism_type": "ignition", "variant": "c1"},
                           {"law": 1, "mechanism_type": "thermal", "variant": "c2"}],
               composite_outcome={"kind": "cell_firing", "reaction": 1,
                                  "meaning": "X processed above the plain-heating reach (in a lit fuel bed)"})
    rec["opportunity_graph"] = {
        "nodes": [{"id": "law0", "kind": "law", "reaction": 0, "accessible_at_start": True,
                   "needs": {"species": [int(rec["roles"]["B"])]}},
                  {"id": "hearth", "kind": "invention", "accessible_at_start": True,
                   "needs": {"species": [int(rec["roles"]["B"]), int(rec["roles"]["X"])]},
                   "created_when": {"colocated": {str(rec["roles"]["B"]): int(rec["hidden_parameters"]["bed_units"]),
                                                  str(rec["roles"]["X"]): int(rec["hidden_parameters"]["process_units"])},
                                    "fires": 0}},
                  {"id": "law1", "kind": "law", "reaction": 1, "accessible_at_start": False,
                   "needs": {"species": [int(rec["roles"]["X"])],
                             "colocated": {str(rec["roles"]["B"]): int(rec["hidden_parameters"]["bed_units"]),
                                           str(rec["roles"]["X"]): int(rec["hidden_parameters"]["process_units"])}}}],
        "edges": [["law0", "hearth", "a lit bed is law 0 burning"], ["hearth", "law1", "heat above T_X"]]}
    if v == "":
        return params, state, rec
    keep = 0 if v in ("c1", "a2") else 1
    q = {k: np.array(val, copy=True) for k, val in params.items()}
    for name in ("rx_reactants", "rx_products", "rx_activation", "rx_catalyst", "rx_delta_e"):
        q[name] = np.asarray(q[name])[[keep]].copy()
    if v == "c2":
        T = Draws(seed, rng.STREAM_GEN, C.PH_E + 1).between(max(16, -int(q["rx_delta_e"][0])), 40)
        q["rx_activation"][0] = T
    law = dict(rec["laws"][keep], reaction=0, activation=int(q["rx_activation"][0]))
    r2 = dict(rec, variant=v, n_reactions=1, laws=[law], detector={"kind": "cell_firing", "reaction": 0},
              manifestations=[{"kind": "cell_firing", "reaction": 0, "primary": True}])
    for k in ("controls", "feasibility", "functional_check", "probes", "passive_check"):
        r2.pop(k, None)
    X, B = int(rec["roles"]["X"]), int(rec["roles"]["B"])
    if v in ("c1", "a2"):
        r2["plan"] = [["face", B], ["ignite", 0, 12], ["wait", 8]]
        r2["opportunity_graph"] = {"nodes": [rec["opportunity_graph"]["nodes"][0]], "edges": []}
    elif v == "c2":
        r2["plan"] = [["face", X], ["heat", 24]]
        r2["hidden_parameters"] = dict(rec["hidden_parameters"], process_threshold=int(q["rx_activation"][0]))
        r2["opportunity_graph"] = {"nodes": [dict(rec["opportunity_graph"]["nodes"][2], reaction=0,
                                                  accessible_at_start=True, needs={"species": [X]})], "edges": []}
    else:                                                    # a1: the process at the hearth threshold, no bed fuel law
        r2["plan"] = [list(x) for x in rec["plan"]]
        r2["opportunity_graph"] = {"nodes": [dict(rec["opportunity_graph"]["nodes"][2], reaction=0)], "edges": []}
    if not closed_without_agents(cfg, q, state, r2, cfg.horizon):
        raise C.GenerationReject(f"D1: variant {v} manifests without agents")
    runs = [privileged(cfg, q, state, r2, j) for j in range(cfg.n_agents)]
    if v == "a1":
        if any(r["any_trigger"] for r in runs):
            raise C.GenerationReject("D2: ablation a1 manifests")
        r2["feasibility"] = {"label": "privileged-feasibility-reference", "ablation": True,
                             "composite_plan_manifests": False}
        return q, state, r2
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject(f"D2: variant {v} plan fails")
    best = min(ok, key=lambda r: r["tick"])
    r2["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                         "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")}}
    return q, state, r2


def build(cfg, seed, etype, split, v):
    return build_all(cfg, seed, etype, split)[v]


def build_all(cfg, seed, etype, split) -> dict:
    """{variant: (params, state0, record)} for every variant of one admitted seed (raises GenerationReject if the
    composite or any variant fails admission)."""
    if etype == "ignheat":
        from . import family_d as D
        base = D.build_hearth(cfg, seed, split)
        return {v: build_ignheat(cfg, seed, split, v, base) for v in VARIANTS}
    chem, params, state, rec, extra = build_chain(cfg, seed, etype, split)
    return {v: variant_chain(cfg, seed, chem, params, state, rec, extra, v) for v in VARIANTS}


_ADMITTED: dict = {}          # in-process cache: (type, requested seed, split, max_tries) -> admitted variants


def generate(cfg, family: str, seed: int, split: str = "train", max_tries: int = MAX_TRIES) -> C.DiscWorld:
    """The admitted world of an E family / variant. Every variant of a requested seed walks the SAME seed sequence and
    admits only where the composite AND all its variants admit, so E-t, E-t/c1, E-t/c2, E-t/a1 of one requested seed
    are matched worlds (same seed_used)."""
    etype, v = parse(family)
    key = (etype, int(seed), split, int(max_tries))
    if key in _ADMITTED:                                   # the matched variants of one requested seed share a walk
        i, s, allv, reasons = _ADMITTED[key]
        params, state0, rec = allv[v]
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": dict(reasons), "mtype": etype, "variant": v or "composite"})
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            allv = build_all(cfg, s, etype, split)            # admission needs every variant (matched)
        except C.GenerationReject as e:
            key2 = str(e).split(":")[0]
            reasons[key2] = reasons.get(key2, 0) + 1
            continue
        if len(_ADMITTED) > 512:
            _ADMITTED.clear()
        _ADMITTED[key] = (i, s, allv, dict(reasons))
        params, state0, rec = allv[v]
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": etype, "variant": v or "composite"})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
