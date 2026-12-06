"""E6 procedure: hidden-law structures can be generated outside the training structural distribution.

Three sets of ADMITTED worlds (gen.generate_admitted: stable, nondegenerate, with an intervention opportunity):
the training distribution (default ChemistryBudget, the L1 training config), a held-out set from the same
distribution (disjoint seeds; calibrates how often an in-distribution world looks "novel"), and an
out-of-distribution set generated with a larger structural budget (5 atom types, molecules of up to 5 atoms,
10 species; everything else default). The GATING fingerprint is the law form (``evalx.structure.law_form``: the
species-level coefficient pattern of each side plus catalysis; agents observe species, never atoms). Every
fraction of OOD worlds with a structure absent from the training set is reported next to the same fraction for
fresh same-budget worlds (the baseline). Secondary, non-gating: the atom-level rewrite class (hidden rearrangement
pattern), molecule-size motifs, WL topology; and whether novel structures are functional (fire spontaneously in
the admission run, or are an obtainable exothermic reaction). Under contract v1 the law-form vocabulary is the
same 14 forms for every budget, so this procedure is expected to FAIL for M1 (review R-E6-1, defect C6-E6-1).
Criteria: crucible6/evidence/PROCEDURES.md (E6).
"""
from __future__ import annotations

import time
from collections import Counter

import numpy as np

from ..config import ChemistryBudget
from ..gen import fingerprint as gfp
from . import stats
from . import structure as S
from . import worlds as W
from .common import Context, _safe_call, criterion, jsonl_write

VERSION = "E6/v1"
FULL = {"train": 1000, "heldout": 200, "ood": 200}
PILOT = {"train": 300, "heldout": 100, "ood": 100}
QUICK = {"train": 20, "heldout": 10, "ood": 10}
PLANS = {"full": FULL, "pilot": PILOT, "quick": QUICK}
HELDOUT_OFFSET = 50_000
THRESHOLDS = {                       # preregistered in PROCEDURES.md (E6), fixed after the documented pilot
    "ood_novel_wilson_lo": 0.50,
    "id_novel_wilson_hi": 0.10,
    "diff_ci_lo": 0.40,
    "ood_outside_support_wilson_lo": 0.50,
    "functional_wilson_lo": 0.50,
}


def world_task(task: dict) -> dict:
    w = W.generate(task["config"], task["seed"])
    p, info = w["params"], w["info"]
    cls = S.world_classes(p)
    R = len(cls)
    return {"set": task["set"], "config": task["config"], "seed": task["seed"], "seed_used": info["seed_used"],
            "tries": info["tries"], "rejection_reasons": info["rejection_reasons"], "n_reactions": R,
            "classes": [S.render(c) for c in cls],
            "law_forms": [S.render_form(f) for f in S.world_law_forms(p)],
            "max_molecule_size": [S.molecule_size_max(c) for c in cls],
            "atom_types_involved": [S.atom_types_involved(c) for c in cls],
            "motifs": [repr(gfp.reaction_motif(p, r)) for r in range(R)],
            "topology": gfp.topology_hash(p),
            "spontaneous_firings": info["spontaneous_firings"],
            "exothermic_obtainable": info["exothermic_obtainable_reactions"],
            "params_hash": info["params_hash"]}


def _novel(rows, key: str, vocab: set, support: set | None = None) -> list:
    """Per world: indices of reactions whose fingerprint ``key`` is absent from ``vocab`` (novel), outside
    ``support``, and the novel ones that are functional (fired spontaneously in the admission run, or an obtainable
    exothermic reaction)."""
    out = []
    for r in rows:
        nov = [i for i, c in enumerate(r[key]) if c not in vocab]
        out.append({"seed_used": r["seed_used"], "novel_idx": nov,
                    "outside_support_idx": [] if support is None else [i for i, c in enumerate(r[key])
                                                                        if c not in support],
                    "functional_novel_idx": [i for i in nov if r["spontaneous_firings"][i] > 0 or
                                             i in r["exothermic_obtainable"]],
                    "novel_fired_idx": [i for i in nov if r["spontaneous_firings"][i] > 0],
                    "novel_exploitable_idx": [i for i in nov if i in r["exothermic_obtainable"]]})
    return out


def _summary(nh: list, no: list) -> dict:
    k_id = sum(1 for x in nh if x["novel_idx"])
    k_ood = sum(1 for x in no if x["novel_idx"])
    nov = [x for x in no if x["novel_idx"]]
    diff = stats.unpaired_bootstrap([1.0 if x["novel_idx"] else 0.0 for x in no],
                                    [1.0 if x["novel_idx"] else 0.0 for x in nh], seed=6) if nh and no else None
    return {"same_budget_baseline": stats.proportion_ci(k_id, len(nh)), "ood": stats.proportion_ci(k_ood, len(no)),
            "ood_minus_baseline": diff,
            "ood_outside_support": stats.proportion_ci(sum(1 for x in no if x["outside_support_idx"]), len(no)),
            "baseline_outside_support": sum(1 for x in nh if x["outside_support_idx"]),
            "functional_among_novel_ood": stats.proportion_ci(sum(1 for x in nov if x["functional_novel_idx"]),
                                                              len(nov)),
            "novel_fired_spontaneously": sum(1 for x in nov if x["novel_fired_idx"]),
            "novel_exploitable": sum(1 for x in nov if x["novel_exploitable_idx"])}


def run(ctx: Context) -> dict:
    plan = PLANS[ctx.scale]
    b_def = W.seed_base("E6", "default", ctx.pilot)
    b_ood = W.seed_base("E6", "ood_e6", ctx.pilot)
    tasks = ([{"set": "train", "config": "default", "seed": b_def + i} for i in range(plan["train"])] +
             [{"set": "heldout", "config": "default", "seed": b_def + HELDOUT_OFFSET + i}
              for i in range(plan["heldout"])] +
             [{"set": "ood", "config": "ood_e6", "seed": b_ood + i} for i in range(plan["ood"])])
    ctx.log(f"E6: generating {len(tasks)} admitted worlds ({plan}) on {ctx.procs} procs")
    t0 = time.time()
    res = W.pool_map(_safe_call, [(world_task, t) for t in tasks], ctx.procs)
    ctx.log(f"E6: generation done in {time.time() - t0:.0f} s")
    failures = [r for r in res if "error" in r]
    rows = [r for r in res if "error" not in r]
    jsonl_write(ctx.path("worlds.jsonl"), rows)
    jsonl_write(ctx.path("failures.jsonl"), failures)
    train = [r for r in rows if r["set"] == "train"]
    train_seeds = {r["seed_used"] for r in train}
    held_all = [r for r in rows if r["set"] == "heldout"]
    held = [r for r in held_all if r["seed_used"] not in train_seeds]
    ood = [r for r in rows if r["set"] == "ood"]
    sup_cls = S.support_classes(ChemistryBudget())
    support = {S.render(c) for c in sup_cls}
    form_support = {S.render_form(S.class_law_form(c)) for c in sup_cls}
    form_universe = {S.render_form(f) for f in S.law_form_universe()}
    vocab_f = Counter(f for r in train for f in set(r["law_forms"]))
    vocab = Counter(c for r in train for c in set(r["classes"]))
    vocab_m = {m for r in train for m in r["motifs"]}
    vocab_t = {r["topology"] for r in train}
    for rows_ in (held, ood):
        for r in rows_:
            r["topology_l"] = [r["topology"]]
    # primary: law forms (species level); secondary: atom-level rewrite classes, size motifs, WL topology
    fh, fo = _novel(held, "law_forms", vocab_f, form_support), _novel(ood, "law_forms", vocab_f, form_support)
    nh, no = _novel(held, "classes", vocab, support), _novel(ood, "classes", vocab, support)
    mh, mo = _novel(held, "motifs", vocab_m), _novel(ood, "motifs", vocab_m)
    th_, to_ = _novel(held, "topology_l", vocab_t), _novel(ood, "topology_l", vocab_t)
    prim = _summary(fh, fo)
    sec = {"rewrite_class": _summary(nh, no), "size_motif": _summary(mh, mo),
           "wl_topology": {k: v for k, v in _summary(th_, to_).items()
                           if k in ("same_budget_baseline", "ood", "ood_minus_baseline")}}
    train_outside_f = sum(1 for r in train if any(f not in form_support for f in r["law_forms"]))
    train_outside_c = sum(1 for r in train if any(c not in support for c in r["classes"]))
    novel_cls = Counter(ood[i]["classes"][j] for i, x in enumerate(no) for j in x["novel_idx"])
    novel_forms = Counter(ood[i]["law_forms"][j] for i, x in enumerate(fo) for j in x["novel_idx"])
    th = THRESHOLDS
    full = ctx.scale == "full"
    need = plan
    counts_ok = len(train) >= need["train"] and len(held) >= need["heldout"] and len(ood) >= need["ood"]
    p_ood, p_id, p_diff, p_fun = prim["ood"], prim["same_budget_baseline"], prim["ood_minus_baseline"], \
        prim["functional_among_novel_ood"]
    criteria = [
        criterion("E6.C1", "the generator produced the requested ADMITTED worlds for every set (training "
                           f"{need['train']}, same-budget held-out {need['heldout']}, OOD {need['ood']}); no failure",
                  need, {"train": len(train), "heldout": len(held), "heldout_dropped_duplicates": len(held_all) -
                         len(held), "ood": len(ood), "failed_units": len(failures)}, counts_ok and not failures),
        criterion("E6.C2", "OOD worlds containing a LAW FORM absent from the training set: Wilson 95% lower bound >= "
                           f"{th['ood_novel_wilson_lo']}", th["ood_novel_wilson_lo"], p_ood,
                  p_ood["lo"] is not None and p_ood["lo"] >= th["ood_novel_wilson_lo"]),
        criterion("E6.C3", "same-budget baseline: held-out default-budget worlds containing a law form absent from the "
                           f"training set: Wilson 95% upper bound <= {th['id_novel_wilson_hi']}",
                  th["id_novel_wilson_hi"], p_id, p_id["hi"] is not None and p_id["hi"] <= th["id_novel_wilson_hi"]),
        criterion("E6.C4", "OOD minus same-budget baseline (law forms): bootstrap 95% CI lower bound >= "
                           f"{th['diff_ci_lo']}", th["diff_ci_lo"], p_diff,
                  p_diff is not None and p_diff["ci"][0] >= th["diff_ci_lo"]),
        criterion("E6.C5", "functional novelty: among OOD worlds with a novel law form, those where a novel-form "
                           "reaction fires spontaneously in the admission run or is an obtainable exothermic reaction: "
                           f"Wilson 95% lower bound >= {th['functional_wilson_lo']} (fails if there is none)",
                  th["functional_wilson_lo"], p_fun, p_fun["lo"] is not None and p_fun["lo"] >= th["functional_wilson_lo"]),
    ]
    if not full:
        for c in criteria[1:]:
            c["note"] = "non-full scale: thresholds evaluated for information only"
    ood_rej = Counter(reason for r in ood for rr in r["rejection_reasons"] for reason in rr)
    metrics = {
        "n": {"train": len(train), "heldout": len(held), "ood": len(ood)},
        "primary_fingerprint": "law form: species-level coefficient pattern of each side + catalysis "
                               "(evalx.structure.law_form; the review's 'rewrite shape')",
        "law_forms": dict(prim, training_vocabulary=sorted(vocab_f), default_support=sorted(form_support),
                          universe_v1=len(form_universe), impossible_v1=sorted(form_universe - form_support),
                          train_outside_default_support=train_outside_f, novel_forms_in_ood=dict(novel_forms)),
        "secondary": dict(sec, note=(
            "rewrite_class = atom-level rearrangement pattern (hidden from agents); its OOD novelty comes from "
            "molecules of 4-5 atoms and 4-5 interacting atom types, i.e. extrapolation along the composition-size axis "
            "of the SAME law form; size_motif counts molecule sizes only; wl_topology is too fine (same-budget worlds "
            "look novel too)")),
        "rewrite_class_detail": {"support_size_default": len(support), "training_vocabulary": len(vocab),
                                 "support_coverage_by_training": round(len(vocab) / len(support), 4),
                                 "train_outside_default_support": train_outside_c,
                                 "distinct_novel_classes_in_ood": len(novel_cls),
                                 "top_novel_classes": novel_cls.most_common(15),
                                 "ood_max_molecule_size_of_novel": dict(Counter(
                                     ood[i]["max_molecule_size"][j] for i, x in enumerate(no) for j in x["novel_idx"])),
                                 "ood_atom_types_of_novel": dict(Counter(
                                     ood[i]["atom_types_involved"][j] for i, x in enumerate(no)
                                     for j in x["novel_idx"]))},
        "admission": {"train_mean_tries": float(np.mean([r["tries"] for r in train])) if train else None,
                      "ood_mean_tries": float(np.mean([r["tries"] for r in ood])) if ood else None,
                      "ood_rejection_reasons": dict(ood_rej),
                      "ood_reactions_per_world": dict(Counter(r["n_reactions"] for r in ood)),
                      "train_reactions_per_world": dict(Counter(r["n_reactions"] for r in train))},
    }
    ctx.path("vocabulary.json").write_text(__import__("json").dumps(
        {"law_form_training_vocabulary": dict(vocab_f.most_common()), "law_form_default_support": sorted(form_support),
         "rewrite_class_support": sorted(support), "rewrite_class_training_vocabulary": dict(vocab.most_common()),
         "ood_novel_rewrite_classes": dict(novel_cls.most_common())}, indent=1) + "\n")
    jsonl_write(ctx.path("novelty_heldout.jsonl"), [dict(law_form=f, rewrite_class=c) for f, c in zip(fh, nh)])
    jsonl_write(ctx.path("novelty_ood.jsonl"), [dict(law_form=f, rewrite_class=c) for f, c in zip(fo, no)])
    return {"version": VERSION, "plan": plan,
            "config": {"default": W.CONFIGS["default"].to_json(), "ood_e6": W.CONFIGS["ood_e6"].to_json()},
            "seeds": {"train": f"{b_def} + i, i < {plan['train']}",
                      "heldout": f"{b_def + HELDOUT_OFFSET} + i, i < {plan['heldout']}",
                      "ood": f"{b_ood} + i, i < {plan['ood']}",
                      "seeds_used": {s: [r["seed_used"] for r in rows if r["set"] == s]
                                     for s in ("train", "heldout", "ood")}},
            "metrics": metrics, "criteria": criteria,
            "failures": [{"unit": f.get("arg"), "error": f["error"][-2000:]} for f in failures]}
