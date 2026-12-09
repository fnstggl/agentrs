"""Family A v2: elementary causality without the passive heat path (lead ruling, R1 round 3). A NEW, versioned family;
family A v1 (``family_a``: its generators, pools and seeds) is byte-unchanged (Phase 2 runs on it; tested).

Why: every action cost and the basal upkeep heat the agent's own cell, so an A v1 thermal / ignition law with a
threshold in [16, 40] manifests when an agent merely stands on or next to its deposit (a sitter: 15 / 16 worlds per
type; docs/LEARNABILITY.md 8.5, 9). A v2 draws each world's threshold inside a MEASURED window instead.

Types and family ids (``FAMILIES_A2``; seeds from ``common.dev_seeds`` with the family name in the hash input, so the
A v2 seed space is disjoint from A v1's: tested):

* ``A2-thermal``, ``A2-ignition``: the A v1 laws (same candidate selection, roles, deposits, plan shape), with the
  activation threshold T drawn per world, uniformly (phase ``PH_A2``), in the window
      [sitter peak + WINDOW_MARGIN, one-agent active peak - WINDOW_MARGIN]   (and T >= -delta_e)
  measured by privileged probes on the world's own X deposits with every law made inert (``idle.heat_peaks``):
      sitter peak       the highest heat any X deposit cell reaches while one agent walks there and WAITs on it or
                        facing it until the horizon (every slot, cell and mode);
      one-agent active  the highest heat one agent reaches by facing an X deposit and applying heat every tick until
                        its initial energy runs out (the other agent WAITs).
  A world whose window is empty is rejected (key "P"). Admission otherwise as A v1 (S, L, D1, D2) plus D4: the law
  does not manifest under WAIT-only or under any sitter (``idle.passive_check``). The privileged plan heats up to
  ``HEAT_MAX`` times (A v1: 24), since T now lies up to the one-agent peak; the observation-only reference's heat
  protocol gets the same budget (``record["protocol_params"]``; A v1 keeps heat_max = 12).
* ``A2-intake``, ``A2-mixing``, ``A2-catalysis``: the A v1 types RE-EXPORTED unchanged under the new family name (their
  laws have no heat threshold); ``A2-mixed`` draws the type per world (seed mod 5) over the five A v2 types.

Records carry ``family_version = "A2"`` and, for thermal / ignition, ``hidden_parameters["window"]`` with the measured
peaks, the bounds and the drawing rule.
"""
from __future__ import annotations

import numpy as np

from ... import rng
from ..draws import Draws
from . import common as C
from . import family_a as A

MTYPES = A.MTYPES
WINDOW_TYPES = ("thermal", "ignition")
FAMILIES_A2 = tuple(f"A2-{t}" for t in MTYPES) + ("A2-mixed",)
WINDOW_MARGIN = 4
HEAT_MAX = 40
MAX_TRIES = 512
PH_A2 = 53
WINDOW_RULE = ("T ~ uniform integer in [max(sitter_peak + 4, -delta_e), one_agent_active_peak - 4] (phase 53); "
               "peaks measured on the world's X deposit cells with every law inert; empty window -> rejected")


def _signature(chem, mtype, ci, cat) -> dict:
    """The A v2 structural signature: the A v1 signature without the threshold band (T is drawn after the layout)."""
    sig = A.signature(chem, mtype, ci, cat, None)
    sig["family"] = "A2"
    return sig


def build_window(cfg, seed: int, mtype: str, split: str = "train"):
    """One try of an A v2 thermal / ignition world: (params, state0, record body) or raise GenerationReject."""
    from .controllers import privileged
    from .idle import _W, heat_peaks, passive_check
    chem, m = A.design(cfg, seed, mtype, region=None)
    sig = _signature(chem, mtype, m["ci"], m["catalyst"])
    reg = C.region_of(sig)
    if reg != C.REGION_OF_SPLIT[split]:
        raise C.GenerationReject("region")
    rx = C.reaction_rows(chem, [m["ci"]], [C.INERT_ACTIVATION], [m["catalyst"]], cfg)
    params = C.assemble_params(cfg, seed, chem, rx)
    state = C.base_state(cfg, params, seed)
    reach = np.zeros((cfg.height, cfg.width), bool)
    for j in range(cfg.n_agents):
        reach |= C.reachable_mask(state["cell_terrain"], tuple(state["agent_pos"][j]))
    d = Draws(seed, rng.STREAM_GEN, C.PH_PLAN)
    plan = A.deposit_plan(mtype, m, d)
    state["_mass"] = params["species_mass"]
    deposits = C.plant_deposits(cfg, state, seed, plan, reach)
    state = C.ordered_state(cfg, C.strip_private(state))
    X = int(m["roles"]["X"])
    cells = [(int(y), int(x)) for (y, x, _) in deposits[X]]
    probe_rec = {"detector": {"kind": "cell_firing", "reaction": 0}, "laws": [{}], "family_letter": "A"}
    pk = heat_peaks(_W(cfg, params, state, probe_rec), cells)
    lo = max(pk["sitter"] + WINDOW_MARGIN, -int(m["delta_e"]), 1)
    hi = pk["active_one"] - WINDOW_MARGIN
    if lo > hi:
        raise C.GenerationReject("P: empty threshold window")
    T = Draws(seed, rng.STREAM_GEN, PH_A2).between(lo, hi)
    params["rx_activation"][0] = T
    m["T"], m["activation"] = T, T
    privileged_plan = [("face", X), ("heat", HEAT_MAX)]
    rec = {"family_letter": "A", "family_version": "A2", "mtype": mtype,
           "laws": [{"reaction": 0, "reactants": C.species_dict(m["reac"]), "products": C.species_dict(m["prod"]),
                     "catalyst": int(m["catalyst"]), "activation": int(T), "delta_e": int(m["delta_e"])}],
           "roles": {k: v for k, v in m["roles"].items()},
           "distractor_species": [int(k) for k in m["distractors"]],
           "hidden_parameters": {"threshold": int(T), "delta_e": int(m["delta_e"]),
                                 "reactant_units": int(max(m["reac"])),
                                 "window": {"sitter_peak": int(pk["sitter"]), "one_agent_active_peak": int(pk["active_one"]),
                                            "two_agent_active_peak": pk["active_two"], "lo": int(lo), "hi": int(hi),
                                            "width": int(hi - lo), "margin": WINDOW_MARGIN, "rule": WINDOW_RULE,
                                            "label": "privileged-feasibility-reference probes"}},
           "manifestations": A.manifestations(mtype, m),
           "detector": {"kind": "cell_firing", "reaction": 0, "credit_positive": False},
           "observables": A.observables(mtype, m),
           "plan": [list(x) for x in privileged_plan],
           "protocol_params": {"heat_max": HEAT_MAX},
           "deposits": {str(k): [list(map(int, v)) for v in vs] for k, vs in deposits.items()},
           "signature": sig, "region": reg}
    if not A.closed_without_agents(cfg, params, state, rec, cfg.horizon):
        raise C.GenerationReject("D1: manifests without agents")
    runs = [privileged(cfg, params, state, rec, j) for j in range(cfg.n_agents)]
    ok = [r for r in runs if r["success"]]
    if not ok:
        raise C.GenerationReject("D2: privileged plan fails from state0")
    ctrl = [privileged(cfg, params, state, rec, j, control=True) for j in range(cfg.n_agents)]
    if any(r["success"] or r["any_trigger"] for r in ctrl):
        raise C.GenerationReject("D2: control manifests")
    pc = passive_check(cfg, params, state, rec)
    if not pc["ok"]:
        raise C.GenerationReject("D4: the law manifests passively")
    best = min(ok, key=lambda r: r["tick"])
    rec["feasibility"] = {"label": "privileged-feasibility-reference", "slots_ok": [r["slot"] for r in ok],
                          "best": {k: best[k] for k in ("slot", "tick", "actions", "energy_spent", "observed")},
                          "control_clean": True}
    rec["passive_check"] = pc
    return params, state, rec


def generate(cfg, family: str, seed: int, split: str = "train", max_tries: int = MAX_TRIES) -> C.DiscWorld:
    if family == "A2-mixed":
        mtype = MTYPES[int(seed) % len(MTYPES)]
    else:
        mtype = family.split("-", 1)[1]
        if mtype not in MTYPES:
            raise ValueError(f"unknown family {family!r}")
    if mtype not in WINDOW_TYPES:                          # re-exported A v1 type under the A v2 family name
        w = A.generate(cfg, family if family != "A2-mixed" else f"A2-{mtype}", seed, split,
                       **({} if max_tries == MAX_TRIES else {"max_tries": max_tries}))
        w.family = family
        w.record["family"] = family
        w.record["family_version"] = "A2 (A v1 type re-exported unchanged)"
        return w
    reasons = {}
    for i in range(int(max_tries)):
        s = C.seed_walk(seed, i)
        try:
            params, state0, rec = build_window(cfg, s, mtype, split)
        except C.GenerationReject as e:
            key = str(e).split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            continue
        record = C.finish_record(rec, family, split, seed, s, cfg, params, state0)
        return C.DiscWorld(family, split, int(seed), int(s), cfg, params, state0, record,
                           {"tries": i + 1, "rejections": reasons, "mtype": mtype})
    raise RuntimeError(f"{family}: no admitted world in {max_tries} tries from seed {seed} ({reasons})")
