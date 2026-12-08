"""Canonical mechanism fingerprints (directive Part III section 8: "deduplicate discoveries by underlying mechanism and
function, not superficial appearance"; protocol section 5).

A fingerprint is a canonical JSON object with two nested keys:

* ``law`` (the DEDUPLICATION UNIT): kind, the simulator rule that produces the phenomenon, the cause signature (the
  agent action class and the condition it needs), the effect signature (the variable it changes and the sign), and,
  for a combination, the sorted law keys of its parts; for a hidden condition program (M4 families), its
  ``law.canonical(..., "shape")`` string (species by ROLE in the gated reaction, constants erased).
* ``instance``: the law plus the structural detail of the particular realisation: the species-level law form of the
  reaction (coefficient pattern and catalysis, evalx.structure.law_form) and its atom-level rewrite class
  (evalx.structure.reaction_class, canonical under atom-type permutations).

What a fingerprint NEVER contains: positions, world seeds or aliases, ticks, agent slots, species / atom / reaction
INDICES (only canonical forms that are invariant under relabelling), energy magnitudes, thresholds. So the same law
rediscovered in another location or another world, or a structure rearranged in space or relabelled, gives the same
law key (and, for the same reaction class, the same instance key); tests/test_discovery_fingerprint.py.

Granularity (declared, conservative): verified discoveries are deduplicated at the LAW level. A new reaction class
exploited through a rule already registered is an instance of that discovery, not a new one (novelty.py).
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

FINGERPRINT_VERSION = "crucible6/mechanism-fingerprint/v1"

KINDS = ("transformation", "action_effect", "resource_acquisition", "structure", "combination", "prediction",
         "communication", "artifact")

# elementary action CLASSES (never ids: ids depend on the configuration and species count)
ACTION_CLASSES = ("WAIT", "MOVE", "TURN", "GRASP", "RELEASE", "REACT", "APPLY_HEAT", "EMIT", "OTHER")


def action_class(cfg, a: int) -> str:
    """The class of elementary action id `a` in configuration `cfg` (v1 layout via crucible6.schema)."""
    from .. import schema
    a = int(a)
    K = cfg.chemistry.n_species
    if a == schema.A_WAIT:
        return "WAIT"
    if a == schema.A_MOVE:
        return "MOVE"
    if a in (schema.A_TURN_L, schema.A_TURN_R):
        return "TURN"
    if schema.a_grasp(cfg, 0) <= a < schema.a_grasp(cfg, 0) + K:
        return "GRASP"
    if schema.a_release(cfg, 0) <= a < schema.a_release(cfg, 0) + K:
        return "RELEASE"
    if a == schema.a_react(cfg):
        return "REACT"
    if a == schema.a_heat(cfg):
        return "APPLY_HEAT"
    try:
        if schema.a_emit(cfg, 0) <= a < schema.a_emit(cfg, 0) + cfg.n_symbols:
            return "EMIT"
    except Exception:                       # noqa: BLE001 - configurations without EMIT
        pass
    return "OTHER"


def _canon_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha(obj) -> str:
    return hashlib.sha256(_canon_json(obj).encode()).hexdigest()


def make(kind: str, rule: str, cause, effect, structure=None, parts=(), condition_shape: str | None = None) -> dict:
    """The canonical fingerprint object: {"version", "law": {...}, "instance": {...}, "law_key", "instance_key"}.
    `cause`, `effect`: sequences of strings (sorted here when order is not meaningful is the caller's choice: the
    cause of a sequence is ordered)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; declared kinds: {KINDS}")
    law = {"kind": kind, "rule": str(rule), "cause": [str(c) for c in cause], "effect": [str(e) for e in effect],
           "parts": sorted(str(p) for p in parts)}
    if condition_shape is not None:
        law["condition_shape"] = str(condition_shape)
    inst = dict(law, structure=structure if structure is not None else {})
    _forbid_locations(inst)
    return {"version": FINGERPRINT_VERSION, "law": law, "instance": inst, "law_key": _sha(law),
            "instance_key": _sha(inst)}


_FORBIDDEN = ("pos", "position", "x", "y", "seed", "world", "alias", "tick", "t", "slot", "agent", "index", "r",
              "species_index", "cell")


def _forbid_locations(obj) -> None:
    """A fingerprint must not carry location / identity fields (guard against accidental inclusion)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _FORBIDDEN:
                raise ValueError(f"fingerprint field {k!r} names a location or identity; not allowed")
            _forbid_locations(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _forbid_locations(v)


# ------------------------------------------------------------------------------------------- reaction structure
def reaction_structure(params: dict, r: int) -> dict:
    """Label-invariant structure of reaction r of a params-like dict: species-level law form, atom-level rewrite
    class (rendered), catalysis, energetic sign."""
    from ..evalx import structure as ST
    reac = np.asarray(params["rx_reactants"])[r]
    prod = np.asarray(params["rx_products"])[r]
    cat = int(np.asarray(params["rx_catalyst"])[r]) != -1
    form = ST.law_form(reac, prod, cat)
    cls = ST.reaction_class(np.asarray(params["species_comp"]), reac, prod, cat)
    de = int(np.asarray(params["rx_delta_e"])[r])
    return {"law_form": ST.render_form(form), "rewrite_class": ST.render(cls), "catalysed": bool(cat),
            "energetics": "exo" if de > 0 else ("endo" if de < 0 else "neutral")}


def condition_shape(cfg, params: dict, r: int) -> str | None:
    """law.canonical shape string of reaction r's hidden condition program (M4 families), else None."""
    if "rx_cond" not in params:
        return None
    from ..law.structure import canonical, roles_of
    K = cfg.chemistry.n_species
    return canonical(np.asarray(params["rx_cond"])[r], K, "shape", roles_of(params, r, K))


# ------------------------------------------------------------------------------------------- factories
def agent_reaction_intake(params: dict, r: int) -> dict:
    """An agent's own REACT applying reaction r and crediting its energy (directive: a resource-acquisition method).
    Law: rule agent_react, cause REACT with the reactant set (and catalyst) carried, effect agent energy +."""
    st = reaction_structure(params, r)
    return make("resource_acquisition", "agent_react", ["REACT", "carry>=reactants"], ["agent_energy:+"],
                structure=st)


def agent_transformation(params: dict, r: int) -> dict:
    """An agent's REACT applying reaction r, as a transformation of carried matter (any energetics)."""
    st = reaction_structure(params, r)
    return make("transformation", "agent_react", ["REACT", "carry>=reactants"], ["agent_carry:rewrite"], structure=st)


def cell_transformation(cfg, params: dict, r: int) -> dict:
    """A spontaneous (cell) reaction r: heat at or above its activation (and its hidden condition in M4 worlds)."""
    st = reaction_structure(params, r)
    return make("transformation", "cell_reaction", ["cell_heat>=activation"] + (["condition"] if "rx_cond" in params
                                                                                  else []),
                ["cell_matter:rewrite"], structure=st, condition_shape=condition_shape(cfg, params, r))


def action_effect(action_cls: str, effect: str) -> dict:
    """A repeatable relation between an elementary action class and an effect (e.g. GRASP -> agent_carry:+)."""
    if action_cls not in ACTION_CLASSES:
        raise ValueError(f"unknown action class {action_cls!r}")
    return make("action_effect", f"action:{action_cls}", [action_cls], [effect])


def functional_structure(kind: str, use: str) -> dict:
    """A persistent functional structure (e.g. kind 'matter_cache', use 'release_then_grasp')."""
    return make("structure", f"structure:{kind}", [use], ["reuse"])


def combination(parts: list[dict], effect: str) -> dict:
    """A combination of previously fingerprinted mechanisms (ordered cause: the parts' rules in sequence)."""
    keys = [p["law_key"] for p in parts]
    return make("combination", "sequence", [p["law"]["rule"] for p in parts], [effect], parts=keys)


def same_law(a: dict, b: dict) -> bool:
    return a["law_key"] == b["law_key"]


def same_instance(a: dict, b: dict) -> bool:
    return a["instance_key"] == b["instance_key"]


def short(fp: dict) -> str:
    """A short human-readable label (not a key)."""
    law = fp["law"]
    s = f"{law['kind']}:{law['rule']}:{'+'.join(law['cause'])}->{'+'.join(law['effect'])}"
    st = fp["instance"].get("structure") or {}
    if "law_form" in st:
        s += f" [{st['law_form']}; {st.get('energetics')}]"
    return s
