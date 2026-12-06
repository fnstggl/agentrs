"""Registered structural mechanism splits (INTERFACE_CONTRACTS_v4 4.2) by salted hash over the v2.1 canonical forms,
with rejection sampling inside the law generator's own draw stream.

A condition is in part "A" or "B" by ``sha256(salt || canonical_form_level(condition))[0] & 1`` (levels exact,
shape, ops, skeleton of ``law.canonical``, with the gated reaction's species roles at shape / exact); level
"network" hashes the world's ``law.network_fingerprint``. ``M4Config.mech_split`` lists the constraints a world must
meet; ``generate_conditions`` draws every condition exactly as ``law.generate`` does (same counter stream, phase 18)
but also rejects trees outside the required parts (reasons ``split_<level>``, recorded like the v2.1 degeneracy
reasons). Without constraints the output equals ``law.generate`` bit for bit. A network constraint redraws the
whole bank in a new epoch (draw ticks offset by ``epoch << 20``) until the fingerprint lands in its part.

Salts (D6-13): sealed salts are held by the evaluator and registered at generation time (``register_salt`` /
``load_salts``); the generator never stores them in params or configs (only ``salt_id``). Ids starting with
"public:" have a published derived salt (tests, unsealed experiments). ``split_pair`` builds the train / test
configurations of the registered split types SAME, NOVEL-PARAM, NOVEL-COMBO, NOVEL-SKELETON, OOD-SIZE.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter

import numpy as np

from .. import law
from ..law import lang
from ..law.generator import (PHASE_LAW, _bank_args, _Draws, _fallback, check_tree, feasible_sizes, probe_bank,
                             sample_tree)
from ..law.structure import roles_of
from . import schema4
from .schema4 import MechSplit

EPOCH_SHIFT = 20
MAX_EPOCHS = 256
SPLIT_TYPES = ("SAME", "NOVEL-PARAM", "NOVEL-COMBO", "NOVEL-SKELETON", "OOD-SIZE")
OOD_LAW = law.LawBudget(depth_max=6, size_max=16)        # the E6/v2 OOD-LAW budget (4.2 OOD-SIZE)

_SALTS: dict[str, bytes] = {}


# ---------------------------------------------------------------- salts
def register_salt(salt_id: str, salt: bytes) -> None:
    """Evaluator-side: make a sealed salt available to this process's generator."""
    if salt_id.startswith("public:"):
        raise ValueError("public: salts are derived, not registered")
    _SALTS[salt_id] = bytes(salt)


def load_salts(path: str) -> list[str]:
    """Register every salt of a JSON file {salt_id: hex} (the evaluator's sealed store); returns the ids."""
    with open(path) as f:
        d = json.load(f)
    for k, v in d.items():
        register_salt(k, bytes.fromhex(v))
    return sorted(d)


def salt_of(salt_id: str) -> bytes:
    if salt_id.startswith("public:"):
        return hashlib.sha256(b"crucible6/mechsplit/" + salt_id.encode()).digest()
    if salt_id not in _SALTS:
        raise KeyError(f"sealed salt {salt_id!r} is not registered (sealed splits are generated evaluator-side)")
    return _SALTS[salt_id]


def part_of(salt: bytes, text: str) -> str:
    return "A" if (hashlib.sha256(salt + text.encode()).digest()[0] & 1) == 0 else "B"


# ---------------------------------------------------------------- membership
def condition_forms(program_or_tree, K: int, roles) -> dict:
    """Canonical strings of one condition at every per-condition level."""
    return {lv: law.canonical(program_or_tree, K, lv, roles if lv in ("shape", "exact") else None)
            for lv in law.LEVELS}


def _cond_reason(splits, tree, K: int, roles) -> str | None:
    for s in splits:
        if part_of(salt_of(s.salt_id), law.canonical(tree, K, s.level, roles if s.level in ("shape", "exact")
                                                     else None)) != s.part:
            return f"split_{s.level}"
    return None


def violations(cfg, params: dict) -> list[str]:
    """Constraints of ``cfg.m4.mech_split`` that a world's conditions break (empty = the world is in its parts)."""
    m4 = schema4.m4_of(cfg)
    if m4 is None or not m4.mech_split:
        return []
    K = cfg.chemistry.n_species
    bc = np.asarray(params["rx_cond"])
    out = []
    for s in m4.mech_split:
        if s.level == "network":
            if part_of(salt_of(s.salt_id), law.network_fingerprint(bc, K, params)) != s.part:
                out.append(f"{s.salt_id}:{s.level}:network")
            continue
        for r in range(bc.shape[0]):
            t = lang.decode(bc[r], K)
            if t is None:
                continue
            if _cond_reason([s], t, K, roles_of(params, r, K)) is not None:
                out.append(f"{s.salt_id}:{s.level}:rx{r}")
    return out


# ---------------------------------------------------------------- generation
def _condition(seed: int, r: int, K: int, budget, bank64, splits, roles, epoch: int):
    """law.generator.generate_condition with an extra acceptance test (and, when constrained, the sizes above the
    drawn target as a second chance before the fallback)."""
    dr = _Draws(seed, 1 + int(r) + (int(epoch) << EPOCH_SHIFT), PHASE_LAW)
    sizes = feasible_sizes(budget)
    target = sizes[dr.below(len(sizes))]
    order = [s for s in sizes if s <= target][::-1] + ([s for s in sizes if s > target] if splits else [])
    reasons: Counter = Counter()
    attempts = 0
    for t in order:
        for _ in range(budget.max_tries):
            attempts += 1
            tree = sample_tree(dr, lang.BOOL, t, budget.depth_max, K, budget)
            why = check_tree(tree, bank64, budget)
            if why is None and splits:
                why = _cond_reason(splits, tree, K, roles)
            if why is None:
                return tree, {"target": target, "size": t, "depth": lang.depth(tree), "attempts": attempts,
                              "rejections": dict(reasons), "fallback": False}
            reasons[why] += 1
    tree = _fallback(K, bank64)
    return tree, {"target": target, "size": lang.size(tree), "depth": lang.depth(tree), "attempts": attempts,
                  "rejections": dict(reasons), "fallback": True,
                  "split_violation": bool(splits) and _cond_reason(splits, tree, K, roles) is not None}


def generate_conditions(cfg, seed: int, rx: dict, budget=None) -> tuple[np.ndarray, dict]:
    """(rx_cond int32[R, L], info) honouring ``cfg.m4.mech_split``; ``rx`` carries rx_reactants / rx_products /
    rx_catalyst (the roles of the shape / exact levels and the network fingerprint)."""
    budget = law.budget_of(cfg) if budget is None else budget
    K = int(cfg.chemistry.n_species)
    R = int(np.asarray(rx["rx_reactants"]).shape[0])
    m4 = schema4.m4_of(cfg)
    splits = tuple(m4.mech_split) if m4 is not None else ()
    cond_splits = tuple(s for s in splits if s.level != "network")
    net_splits = tuple(s for s in splits if s.level == "network")
    bank64 = probe_bank(K, *_bank_args(cfg)).astype(np.int64)
    L = budget.length
    epochs, net_reasons = (MAX_EPOCHS if net_splits else 1), Counter()
    for epoch in range(epochs):
        out = np.zeros((R, L), dtype=np.int32)
        infos = []
        for r in range(R):
            tree, info = _condition(seed, r, K, budget, bank64, cond_splits, roles_of(rx, r, K), epoch)
            out[r] = lang.encode(tree, L)
            infos.append(info)
        bad_net = [s for s in net_splits if part_of(salt_of(s.salt_id), law.network_fingerprint(out, K, rx)) != s.part]
        if not bad_net:
            break
        net_reasons["split_network"] += 1
    tot: Counter = Counter()
    for i in infos:
        tot.update(i["rejections"])
    tot.update(net_reasons)
    att = sum(i["attempts"] for i in infos)
    rej = sum(sum(i["rejections"].values()) for i in infos)
    return out, {"conditions": infos, "attempts": att, "rejected": rej, "rejection_rate": (rej / att) if att else 0.0,
                 "rejections": dict(tot), "fallbacks": sum(int(i["fallback"]) for i in infos), "epochs": epoch + 1,
                 "split_violations": sum(int(i.get("split_violation", False)) for i in infos) + len(bad_net)}


# ---------------------------------------------------------------- registered split types
def split_pair(cfg, split_type: str, salt_ids: tuple[str, ...] = ("public:s1", "public:s2")):
    """(train_cfg, test_cfg) of a registered split type for a family configuration ``cfg`` (a v4 world).
    SAME: both part A at level skeleton (test = new seeds of the same configuration). NOVEL-PARAM: shape part A in
    both; exact part A (train) / B (test) under a second salt. NOVEL-COMBO: shape part A in both; network part A /
    B under a second salt. NOVEL-SKELETON: skeleton part A / B. OOD-SIZE: the family's budget / OOD_LAW."""
    s1, s2 = salt_ids[0], salt_ids[-1]
    m4 = cfg.m4

    def with_splits(*splits):
        return dataclasses.replace(cfg, m4=dataclasses.replace(m4, mech_split=tuple(splits)))

    if split_type == "SAME":
        c = with_splits(MechSplit(s1, "A", "skeleton"))
        return c, c
    if split_type == "NOVEL-SKELETON":
        return with_splits(MechSplit(s1, "A", "skeleton")), with_splits(MechSplit(s1, "B", "skeleton"))
    if split_type == "NOVEL-PARAM":
        return (with_splits(MechSplit(s1, "A", "shape"), MechSplit(s2, "A", "exact")),
                with_splits(MechSplit(s1, "A", "shape"), MechSplit(s2, "B", "exact")))
    if split_type == "NOVEL-COMBO":
        return (with_splits(MechSplit(s1, "A", "shape"), MechSplit(s2, "A", "network")),
                with_splits(MechSplit(s1, "A", "shape"), MechSplit(s2, "B", "network")))
    if split_type == "OOD-SIZE":
        test = dataclasses.replace(cfg, m2=dataclasses.replace(cfg.m2, law=OOD_LAW))
        return cfg, test
    raise ValueError(f"split_type must be one of {SPLIT_TYPES}")
