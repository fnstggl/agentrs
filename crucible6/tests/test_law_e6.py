"""E6 structural-novelty evidence for generated conditions, with the in-distribution control demanded by M1_REVIEW
R-E6-1 (contract v2.1 section 7.3; sets, seeds, statistics and the proposed criterion were registered in the
contract before this test was run).

REF 1,000 default worlds -> vocabulary per fingerprint level. SAME 500 fresh default worlds (in-distribution
control), OOD-LAW 200 worlds with LawBudget(depth_max=6, size_max=16), OOD-CHEM 200 worlds with the M1 review's OOD
chemistry and the default law budget (parametric control). Reported per level: fraction of conditions / worlds not
in REF's vocabulary; network fingerprints; the split of OOD-LAW conditions within / beyond the default limits.
Set LAW_E6_OUT=<path> to also write the report as JSON.
"""
import dataclasses
import json
import os

import numpy as np
import pytest

from crucible6 import law
from crucible6.config import ChemistryBudget, WorldConfig
from crucible6.gen import fingerprint as gen_fp
from crucible6.gen.chemistry import generate_chemistry
from crucible6.law import lang

DEFAULT = WorldConfig()
OOD_CHEM = WorldConfig(chemistry=dataclasses.replace(ChemistryBudget(), n_atoms=5, max_atoms_per_species=5,
                                                     n_species=10))
OOD_LAW = law.LawBudget(depth_max=6, size_max=16)
SETS = {  # contract v2.1 section 7.3
    "REF": (DEFAULT, law.LawBudget(), range(0, 1000)),
    "SAME": (DEFAULT, law.LawBudget(), range(1_000_000, 1_000_500)),
    "OOD-LAW": (DEFAULT, OOD_LAW, range(2_000_000, 2_000_200)),
    "OOD-CHEM": (OOD_CHEM, law.LawBudget(), range(3_000_000, 3_000_200)),
}
LIMITS = (law.LawBudget().size_max, law.LawBudget().depth_max)


def world_record(cfg, budget, seed):
    ch = generate_chemistry(cfg, seed)
    R = ch["rx_reactants"].shape[0]
    K = cfg.chemistry.n_species
    bc, info = law.generate_with_info(cfg, seed, R, budget)
    trees = [lang.decode(row, K) for row in bc]
    return {
        "fp": {lv: law.fingerprint(bc, K, lv, ch) for lv in law.LEVELS},
        "net": law.network_fingerprint(bc, K, ch),
        "m1_simple": gen_fp.simple_fingerprint(ch),
        "size": [lang.size(t) for t in trees], "depth": [lang.depth(t) for t in trees],
        "attempts": info["attempts"], "rejected": info["rejected"], "fallbacks": info["fallbacks"],
    }


@pytest.fixture(scope="module")
def records():
    return {name: [world_record(cfg, b, s) for s in seeds] for name, (cfg, b, seeds) in SETS.items()}


def e6_report(records):
    ref = records["REF"]
    vocab = {lv: {f for w in ref for f in w["fp"][lv]} for lv in law.LEVELS}
    ref_net = {w["net"] for w in ref}
    ref_m1 = {w["m1_simple"] for w in ref}
    out = {"vocabulary_size_REF": {lv: len(v) for lv, v in vocab.items()}, "sets": {}}
    for name, ws in records.items():
        conds = sum(len(w["size"]) for w in ws)
        row = {"worlds": len(ws), "conditions": conds,
               "mean_size": float(np.mean([s for w in ws for s in w["size"]])),
               "mean_depth": float(np.mean([d for w in ws for d in w["depth"]])),
               "rejection_rate": sum(w["rejected"] for w in ws) / sum(w["attempts"] for w in ws),
               "fallbacks": sum(w["fallbacks"] for w in ws),
               "distinct": {lv: len({f for w in ws for f in w["fp"][lv]}) for lv in law.LEVELS}}
        if name != "REF":
            row["mech_unseen"] = {lv: float(np.mean([f not in vocab[lv] for w in ws for f in w["fp"][lv]]))
                                  for lv in law.LEVELS}
            row["world_unseen"] = {lv: float(np.mean([any(f not in vocab[lv] for f in w["fp"][lv]) for w in ws]))
                                   for lv in law.LEVELS}
            row["net_unseen"] = float(np.mean([w["net"] not in ref_net for w in ws]))
            row["m1_simple_fingerprint_unseen"] = float(np.mean([w["m1_simple"] not in ref_m1 for w in ws]))
            within = [(f, s, d) for w in ws for f, s, d in zip(w["fp"]["skeleton"], w["size"], w["depth"])
                      if s <= LIMITS[0] and d <= LIMITS[1]]
            beyond = [(f, s, d) for w in ws for f, s, d in zip(w["fp"]["skeleton"], w["size"], w["depth"])
                      if not (s <= LIMITS[0] and d <= LIMITS[1])]
            row["skeleton_within_default_limits"] = {
                "conditions": len(within),
                "unseen": float(np.mean([f not in vocab["skeleton"] for f, _, _ in within])) if within else None}
            row["skeleton_beyond_default_limits"] = {
                "conditions": len(beyond),
                "unseen": float(np.mean([f not in vocab["skeleton"] for f, _, _ in beyond])) if beyond else None,
                "distinct": len({f for f, _, _ in beyond})}
        out["sets"][name] = row
    return out


def test_e6_structural_novelty_with_in_distribution_and_parametric_controls(records):
    rep = e6_report(records)
    print("\nE6 report:", json.dumps(rep, indent=1, sort_keys=True))
    if os.environ.get("LAW_E6_OUT"):
        with open(os.environ["LAW_E6_OUT"], "w") as fh:
            json.dump(rep, fh, indent=1, sort_keys=True)
    s = rep["sets"]
    assert s["REF"]["worlds"] == 1000 and s["SAME"]["worlds"] == 500
    assert s["OOD-LAW"]["worlds"] >= 200 and s["OOD-CHEM"]["worlds"] >= 200
    # registered (proposed) criterion on the primary statistic, world_unseen at the skeleton level
    assert s["SAME"]["world_unseen"]["skeleton"] <= 0.05
    assert s["OOD-CHEM"]["world_unseen"]["skeleton"] <= 0.05
    assert s["OOD-LAW"]["world_unseen"]["skeleton"] >= 0.5
    # the novelty comes from compositions the default budget cannot produce, not from the fingerprint
    assert s["OOD-LAW"]["skeleton_within_default_limits"]["unseen"] <= 0.05
    assert all(r["fallbacks"] == 0 for r in s.values())


def test_identity_level_fingerprints_are_not_novelty_evidence(records):
    """The finer levels call most fresh same-budget worlds 'unseen' (they are near-identity hashes at this
    budget): exactly the R-E6-1 failure mode, which is why they are reported but never used as E6 evidence."""
    rep = e6_report(records)["sets"]
    assert rep["SAME"]["world_unseen"]["exact"] >= 0.5
    assert rep["SAME"]["net_unseen"] >= 0.5
    # nesting: a finer level can only call more things unseen
    for name in ("SAME", "OOD-LAW", "OOD-CHEM"):
        u = rep[name]["mech_unseen"]
        assert u["skeleton"] <= u["ops"] <= u["shape"] <= u["exact"]
