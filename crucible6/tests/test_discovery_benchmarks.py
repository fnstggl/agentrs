"""WS-DX: discovery-efficiency statistics (directive Part III section 12, Part IV 26.7; protocol section 9) and the
dependency graph (section 20)."""
import math

import numpy as np
import pytest

from crucible6.benchmarks import discovery_efficiency as DE
from crucible6.benchmarks import statistical_analysis as SA
from crucible6.discovery.dependency_graph import DependencyError, DependencyGraph


# ------------------------------------------------------------------------------------------------ basics
def test_binomial_and_exact_intervals():
    assert SA.binom_sf(0, 10, 0.3) == 1.0 and SA.binom_sf(11, 10, 0.3) == 0.0
    assert abs(SA.binom_sf(3, 10, 0.5) - (1 - sum(math.comb(10, k) for k in range(3)) / 1024)) < 1e-12
    lo, hi = SA.clopper_pearson(0, 10)
    assert lo == 0.0 and abs(hi - 0.30849) < 1e-4
    lo, hi = SA.clopper_pearson(10, 10)
    assert abs(lo - 0.69151) < 1e-4 and hi == 1.0
    lo, hi = SA.clopper_pearson(5, 20)
    assert abs(lo - 0.08657) < 1e-4 and abs(hi - 0.49105) < 1e-4


def test_kaplan_meier_counts_censored_units():
    # 4 units: events at 1e3, 1e4; censored at 1e4 and 1e5
    km = SA.kaplan_meier([1e3, 1e4, 1e4, 1e5], [1, 1, 0, 0])
    assert [r["t"] for r in km["rows"]] == [1e3, 1e4]
    assert abs(SA.km_at(km, 1e3) - 0.25) < 1e-12                 # 1 of 4 at risk
    assert abs(SA.km_at(km, 1e4) - (1 - 0.75 * (2 / 3))) < 1e-12  # 1 of 3 at risk next
    naive = 2 / 2                                                  # averaging only the successes would say "always"
    assert SA.km_at(km, 1e5) < naive and km["n_censored"] == 2


def test_change_points_find_a_rate_increase():
    c = [0, 1, 0, 1, 0, 12, 11, 13, 12]
    assert SA.poisson_change_points(c, [10] * len(c), min_seg=1) == [5]
    assert SA.poisson_change_points([3] * 9, [10] * 9, min_seg=1) == []


def test_intervals_need_independent_learner_seeds():
    with pytest.raises(SA.InsufficientUnits):
        SA.require_units(1)
    idx = SA.two_level_indices("t", 5, [2, 3, 1])
    assert len(idx) == 5 and all(0 <= s < 3 for d in idx for s, _ in d)


# ------------------------------------------------------------------------------------------------ efficiency
def unit(seed, events, budget=1e7, completed=True, cpu=3600.0, ws="w0"):
    grid = [1_000, 10_000, 100_000, 1_000_000, 10_000_000]
    cps = []
    for t in grid:
        ver = {lv: sorted(k for (lv2, k, t2) in events if lv2 == lv and t2 <= t) for lv in DE.LEVELS}
        cps.append({"id": f"c{t}", "transitions": t, "cpu_s": cpu * t / grid[-1], "verified": ver})
    return {"learner": "L", "seed": seed, "world_set": ws, "budget": budget, "completed": completed,
            "checkpoints": cps}


def test_first_verified_is_an_interval_and_failures_are_censored():
    u = unit(0, [("D3", "lawA", 100_000)])
    f = DE.first_verified(u, "D3")
    assert f == {"event": 1, "time": 100_000, "interval": [10_000, 100_000], "checkpoint": "c100000"}
    g = DE.first_verified(u, "D1")
    assert g["event"] == 0 and g["time"] == 10_000_000 and g["censored_reason"] == "budget exhausted"


def test_dedup_across_levels_rates_and_auc():
    u = unit(0, [("D1", "lawA", 10_000), ("D3", "lawA", 100_000), ("D3", "lawB", 1_000_000)])
    assert DE.cumulative_curve(u)[-1] == (10_000_000, 2)           # lawA counted once over D1 and D3
    assert DE.per_million(u) == pytest.approx(2 / 10)
    assert DE.per_compute_hour(u) == pytest.approx(2.0)
    # step curve over log10 [1e3, 1e7]: 0 on [3, 4), 1 on [4, 6), 2 on [6, 7]
    assert DE.auc_log(u, 1e3, 1e7) == pytest.approx((0 * 1 + 1 * 2 + 2 * 1) / 4)
    assert DE.auc_log(unit(1, []), 1e3, 1e7) == 0.0


def test_summary_with_censoring_and_seed_level_intervals():
    units = [unit(0, [("D3", "a", 100_000)]), unit(1, [("D3", "a", 1_000_000)]), unit(2, []),
             unit(3, [], completed=False)]
    s = DE.summarise(units, budgets=(1e5, 1e6, 1e7), n_boot=200)
    d3 = s["levels"]["D3"]
    assert d3["n_events"] == 2 and d3["n_censored"] == 2
    assert d3["p_within_budget"]["100000"]["p"] == pytest.approx(0.25)
    assert d3["p_within_budget"]["1000000"]["p"] == pytest.approx(0.5)
    assert d3["p_within_budget"]["1000000"]["ci95"] is not None
    assert s["levels"]["D1"]["n_events"] == 0 and s["levels"]["D1"]["median"] is None
    assert s["n_seeds"] == 4


def test_thousands_of_events_from_one_learner_give_no_interval():
    u = unit(0, [("D3", f"law{i}", 100_000) for i in range(1000)])
    s = DE.summarise([u], n_boot=50)
    assert "interval_note" in s and s["rates"]["per_million"]["ci95"] is None
    assert s["levels"]["D3"]["p_within_budget"]["1000000"]["ci95"] is None


def test_not_measured_is_explicit():
    assert DE.summarise([])["status"] == DE.NOT_MEASURED
    u = unit(0, [])
    for c in u["checkpoints"]:
        c["cpu_s"] = None
    assert DE.summarise([u, unit(1, [])], n_boot=20)["rates"]["per_compute_hour"] == DE.NOT_MEASURED


# ------------------------------------------------------------------------------------------------ dependency graph
def node(i, level="D3", t=1000):
    return {"discovery_id": i, "discovery_level": level, "mechanism_fingerprint": f"law-{i}", "learner_id": "L",
            "verification_status": "verified", "verification_interval": [0, t]}


def ev(kind="ablation"):
    return {"kind": kind, "status": "PASS", "control_status": "FAIL"}


def test_edges_need_intervention_or_ablation_evidence_never_chronology():
    g = DependencyGraph()
    g.add_node(node("a", t=1000), "chemistry")
    g.add_node(node("b", t=5000), "chemistry")
    for bad in ({"kind": "chronology", "status": "PASS", "control_status": "FAIL"}, None,
                {"kind": "ablation", "status": "FAIL", "control_status": "FAIL"},
                {"kind": "ablation", "status": "PASS", "control_status": "PASS"},
                {"kind": "ablation", "status": "PASS"}):
        with pytest.raises(DependencyError):
            g.add_edge("a", "b", bad)
    g.add_edge("a", "b", ev())
    with pytest.raises(DependencyError):
        g.add_edge("b", "a", ev())                                   # cycle
    with pytest.raises(DependencyError):
        g.add_node(dict(node("c"), verification_status="pending"))


def test_graph_metrics():
    g = DependencyGraph()
    for i, (d, t) in enumerate([("chem", 1e3), ("move", 1e3), ("chem", 1e4), ("chem", 1e5), ("energy", 1e6)]):
        g.add_node(node(f"n{i}", "D4" if i in (2, 4) else "D3", t), d)
    g.add_edge("n0", "n2", ev())
    g.add_edge("n1", "n2", ev("intervention"))
    g.add_edge("n0", "n3", ev("matched_comparison"))
    g.add_edge("n2", "n4", ev("artifact_removal"))
    m = g.metrics()
    assert m["nodes"] == 5 and m["edges"] == 4 and m["depth"] == 3
    assert m["reused_nodes"] == 1 and m["cross_domain_compositions"] == 1 and m["cross_domain_edges"] == 2
    assert m["branching_factor_parents"] == pytest.approx(4 / 3)
    assert m["compositional_discoveries"] == 2
    assert g.depth_curve() == [(1000, 1), (10000, 2), (100000, 2), (1000000, 3)]


def test_graph_from_registry_takes_edges_from_d4_composition_evidence(tmp_path):
    from crucible6.discovery import mechanism_fingerprint as MF
    from crucible6.discovery import verifier as VF
    from crucible6.discovery.registry import Registry, discovery_id, make_record
    reg = Registry(tmp_path / "reg")
    ids = []
    for fp in (MF.action_effect("GRASP", "agent_carry:+"), MF.action_effect("MOVE", "position")):
        ids.append(reg.append_verified(make_record(
            discovery_id=discovery_id("disc", "L", fp["law_key"], "D3"), learner_id="L", architecture_commit="x",
            discovery_level="D3", fingerprint=fp, checkpoint_hash="h", evaluation_seed_commitment="c",
            record_type="verified", verification={"verdict": "VERIFIED", "checks": {"x": "PASS"}},
            verification_status="verified"))["discovery_id"])
    child = {"claim": {"fingerprint": MF.combination([MF.action_effect("GRASP", "success"),
                                                      MF.action_effect("MOVE", "position")], "agent_energy:+")},
             "checks": {c: {"status": "PASS"} for c in ("novelty", "reproducibility", "intervention", "generalization",
                                                       "attribution", "utility", "retention", "composition")},
             "verdict": "VERIFIED", "level": "D3"}
    ev = [{"parent_id": p, "ablated": {"status": "PASS"}, "control": {"status": "FAIL"}} for p in ids]
    res = VF.verify_composition(child, ids, reg, ev)
    assert res["verdict"] == "VERIFIED"
    fp = res["claim"]["fingerprint"]
    reg.append_verified(make_record(
        discovery_id=discovery_id("disc", "L", fp["law_key"], "D4"), learner_id="L", architecture_commit="x",
        discovery_level="D4", fingerprint=fp, checkpoint_hash="h", evaluation_seed_commitment="c",
        record_type="verified", verification={"verdict": "VERIFIED", "checks": res["checks"]},
        verification_status="verified", parent_discovery_ids=ids))
    g = DependencyGraph.from_registry(reg)
    m = g.metrics()
    assert m["nodes"] == 3 and m["edges"] == 2 and m["depth"] == 2 and m["compositional_discoveries"] == 1
