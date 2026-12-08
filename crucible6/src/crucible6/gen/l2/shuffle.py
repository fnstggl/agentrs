"""Shuffled-mechanism support for L2 families (INTERFACE_CONTRACTS_v4 7.1 control; D6-72).

The control is trained on the same worlds with the target's condition program redrawn per episode among
skeleton-matched alternatives (gen.identify.alternatives), so that no stable mechanism exists to learn.

Mechanism (no simulator or environment change):
* ``shuffle_candidates``: the world's candidate programs. identify.alternatives(cfg, params, r, SHUFFLE_DRAW) draws
  skeleton-matched alternatives of the target r (operators swapped within their arity class, leaves redrawn), each
  non-degenerate, distinct at the ``exact`` level and pairwise distinct (and distinct from the truth) on the v2.1
  probe bank; the first four are the N13 gate's alternatives. Kept, in draw order: those that meet the
  configuration's mechanism split (``mechsplit.violations``: the control never trains on a held-out part) and keep the
  program-dependent part of the L2 property (D1 closed without acting, D2 openable with learner affordances; S1/S2
  do not depend on the program). The first SHUFFLE_K kept are the candidates; L2 admission requires SHUFFLE_K.
* ``shuffled_pool``: a WorldPool in which every base world appears exactly once with each of its M = 1 + SHUFFLE_K
  programs (its own and its SHUFFLE_K candidates). Entries of one base world share state0 bit for bit and differ only
  in ``params["rx_cond"][r]``, which is withheld from learners (schema.HIDDEN_PARAMS / env.public.WITHHELD).
* Served with ``VecEnv(..., pool=shuffled_pool, order="shuffle")``: world slots reset to the next entry of a
  permutation drawn from the reset key, so in an episode of base world w the program is one of w's M programs, each
  with frequency 1/M, chosen independently of anything the learner observes at the episode's start (the first
  observation is identical for all M entries).

Why no stable mechanism can be learned from it: a learner sees base world w with M different gate programs
(pairwise different functions on the probe bank, every one closed without acting and openable by heating), equally
often and in an order it cannot observe; nothing in w's observations before the gate is probed tells the programs
apart. Any mapping from what it has seen of w to "which heat opens the gate in w" is therefore right for one program
in M at best, while a learner on the training pool sees w with one program every time. What remains learnable in
the control is generic competence (moving, loading, heating, harvesting, reacting), the family-level prior over gate
programs (the mixture of the truths and their alternatives) and identification within an episode. It has the same
worlds, layouts, chemistry, opportunities and budget as the trained arm, so a trained-minus-control difference
measures what a stable mechanism adds; it does not remove family-level regularities shared by all candidates.
"""
from __future__ import annotations

import numpy as np

from .. import identify, mechsplit
from . import family as F


def as_splits(splits) -> tuple:
    """A tuple of MechSplit from MechSplit objects or their field dicts (picklable / JSON form)."""
    from ..schema4 import MechSplit
    return tuple(x if isinstance(x, MechSplit) else MechSplit(**x) for x in (splits or ()))


def program_parts(cfg, params, r: int, program, splits) -> dict:
    """{"<salt_id>/<level>": "A" | "B"}: the part of reaction r's condition ``program`` under each split (level
    "network": the world's network fingerprint with that program in place). Evaluator-side (needs the salts)."""
    from ... import law
    from ...law import lang
    from ...law.structure import roles_of
    K = cfg.chemistry.n_species
    roles = roles_of(params, r, K)
    tree = lang.decode(np.asarray(program, np.int32), K)
    out = {}
    for sp in as_splits(splits):
        if sp.level == "network":
            bc = np.array(params["rx_cond"], copy=True)
            bc[r] = program
            text = law.network_fingerprint(bc, K, params)
        else:
            text = law.canonical(tree, K, sp.level, roles if sp.level in ("shape", "exact") else None)
        out[f"{sp.salt_id}/{sp.level}"] = mechsplit.part_of(mechsplit.salt_of(sp.salt_id), text)
    return out


def in_region(parts: dict, splits) -> bool:
    """True if the parts meet every constraint of ``splits`` (the program lies in that split region)."""
    return all(parts[f"{sp.salt_id}/{sp.level}"] == sp.part for sp in as_splits(splits))


def shuffle_candidates(cfg, params, state0, r: int, gated: list, k: int = F.SHUFFLE_K,
                       draw: int = F.SHUFFLE_DRAW, held_out=None) -> tuple[list, dict]:
    """(programs, report): up to k alternative programs (int32[L]) of target r that keep the L2 property, in draw
    order, under one of two split rules:
    * ``held_out`` None (unsplit and "same" designs; unchanged since D6-72): a candidate must meet the
      configuration's mechanism split (``mechsplit.violations``);
    * ``held_out`` = the constraints of the held-out region (D6-78, design "novel-param": the NOVEL-PARAM TEST
      configuration's MechSplits): a candidate is rejected only if it LIES IN that region, so the shuffled arm never
      trains on a held-out mechanism; candidates outside the training parts but not held out are allowed. The
      report then records, per kept candidate, its part under every training and held-out constraint.
    Report: counts (and, with held_out, parts per kept candidate)."""
    alts = identify.alternatives(cfg, params, r, draw)
    rep = {"drawn": len(alts), "kept": 0, "split_rejected": 0, "open_without_acting": 0, "not_openable": 0,
           "examined": 0}
    held = as_splits(held_out) if held_out is not None else None
    if held is not None:
        rep.update(rule="held_out_only", held_out_rejected=0, candidates=[])
        every = tuple(cfg.m4.mech_split) + tuple(sp for sp in held if sp not in tuple(cfg.m4.mech_split))
    out = []
    for a in alts:
        if len(out) >= k:
            break
        rep["examined"] += 1
        p = identify.with_program(params, r, a)
        if held is None:
            if mechsplit.violations(cfg, p):
                rep["split_rejected"] += 1
                continue
        else:
            parts = program_parts(cfg, params, r, a, every)
            if in_region(parts, held):
                rep["held_out_rejected"] += 1
                continue
        pd = F.program_dependent(cfg, p, state0, r, gated)
        if not pd["ok"]:
            rep["open_without_acting" if not pd["d1_closed"] else "not_openable"] += 1
            continue
        out.append(np.asarray(a, np.int32))
        if held is not None:
            rep["candidates"].append({"parts": parts, "in_training_parts": in_region(parts, cfg.m4.mech_split),
                                      "in_held_out": False})
    rep["kept"] = len(out)
    return out, rep


def variants(params, r: int, programs) -> list[dict]:
    """[params with the world's own program] + [params with each candidate program] (M = 1 + len(programs))."""
    return [dict(params)] + [identify.with_program(params, r, a) for a in programs]


def shuffled_pool(pool, targets, programs):
    """A WorldPool for the shuffled-mechanism control: base world i appears once with each of its programs
    (variant 0 = its own, then programs[i]). ``targets[i]`` is world i's target reaction. Every entry of base world i
    shares its state0. Summaries record (base_index, variant) for evaluator-side analysis only."""
    from ...env.pool import WorldPool
    ps, ss, seeds, sums = [], [], [], []
    M = None
    for i, (p, s0) in enumerate(zip(pool.params, pool.states)):
        vs = variants(p, int(targets[i]), programs[i])
        if M is None:
            M = len(vs)
        if len(vs) != M:
            raise ValueError(f"base world {i} has {len(vs)} programs, expected {M}")
        for j, pv in enumerate(vs):
            ps.append(pv)
            ss.append({k: np.array(v, copy=True) for k, v in s0.items()})
            seeds.append(int(pool.seeds[i]))
            base = pool.summaries[i] if i < len(pool.summaries) else {}
            sums.append({"seed_requested": int(base.get("seed_requested", pool.seeds[i])),
                         "seed_used": int(base.get("seed_used", pool.seeds[i])), "base_index": i, "variant": j})
    return WorldPool(pool.cfg, seeds, ps, ss, sums)
