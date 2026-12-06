"""E8/v2 runner (crucible6.evalx.proc_e8): constants, prerequisite gate, batteries, checker power, and an end-to-end
quick run through the accept CLI (development seeds only; needs the pinned external verifiers)."""
from __future__ import annotations

import json

import pytest

from crucible6.evalx import accept, proc_e8 as P
from crucible6.formal import e8cases, kernel, mmdiff

TOOLS = all(mmdiff.tools_available().values())
QUICK = P.COUNTS["quick"]


def test_constants_and_seed_disjointness():
    assert accept._module("E8").VERSION == "E8/v2" and "E8" in accept.REQUIREMENTS
    ev, dev = P.SEEDS["eval"], P.SEEDS["pilot"]
    assert ev == {"T1": 8_310_000, "T6": 8_410_000, "T9": 8_440_000, "F0": 8_480_000}
    assert min(dev.values()) >= 9_900_000
    n = P.COUNTS["full"]
    assert (n["t1"], n["t6"], n["t9"]) == (200, 100, 300) and P.COUNTS["pilot"] == n
    used = set()
    for mode in ("eval", "pilot"):
        for key, count in (("T1", n["t1"]), ("T6", n["t6"]), ("T9", n["t9"])):
            r = set(range(P.SEEDS[mode][key], P.SEEDS[mode][key] + count))
            assert not used & r
            used |= r
    v1 = set(range(8_300_000, 8_300_200)) | set(range(8_400_000, 8_400_100))       # E8/v1 (never run)
    assert not used & v1 and 20_261_206 not in (ev["F0"], dev["F0"])
    assert P.T7_RUNS == (("0", None), ("1", None), ("12345", None), ("0", "640"))


def test_gate():
    pre = P.prerequisites()
    good = dict(pre, f0_review_records=["docs/reviews/x.md"], head_detached=True)
    for k, pin in (("mmverify", "mmverify_sha256"), ("knife", "knife_sha256"), ("r2_weird_diff",
                                                                                "r2_weird_diff_sha256")):
        good[k] = dict(pre[k], sha256=P.PINS[pin])
    assert P.gate(good, pilot=False) is None
    assert "review" in P.gate(dict(good, f0_review_records=[]), pilot=False)
    assert P.gate(dict(good, f0_review_records=[], head_detached=False), pilot=True) is None
    assert "detached" in P.gate(dict(good, head_detached=False), pilot=False)
    assert "r2_weird_diff" in P.gate(dict(good, r2_weird_diff={"path": "x", "sha256": None}), pilot=True)
    assert "kernel.py" in P.gate(dict(good, kernel_lines=501), pilot=True)
    assert pre["kernel_lines"] <= 500 and pre["f0_sha256"] == P.PINS["f0_sha256"]
    assert pre["r2_weird_diff"]["sha256"] == P.PINS["r2_weird_diff_sha256"] == e8cases.R2_WEIRD_SHA256


def test_t8_scans(tmp_path, monkeypatch):
    scan = P.kernel_isolation_scan()
    assert scan["pass"] and scan["imports"] == ["__future__", "dataclasses", "hashlib"]
    from crucible6.evalx import provenance
    monkeypatch.setattr(provenance, "EVIDENCE_DIR", tmp_path)
    assert not P.e11_formal_record()["pass"]
    rec = {"procedure": {"version": "E11/v4.2"}, "verdict": "PASS", "code": {"commit": "abc"},
           "criteria": [{"id": "E11.C16", "description": "formal kernel only via FormalEnv", "pass": True}]}
    (tmp_path / "E11.json").write_text(json.dumps(rec))
    assert P.e11_formal_record()["pass"]


def _f0_unit():
    return P.f0_t1_unit((P.SEEDS["pilot"]["F0"], None, False, QUICK))


def test_f0_unit_clean_and_deterministic():
    a, b = _f0_unit(), _f0_unit()
    assert a["fail"] == {} and a["stream_sha256"] == b["stream_sha256"] and a["n_stream"] > 300
    assert a["count"]["T3b_scenarios"] == 1 and a["count"]["T11_object"] > 10 and a["count"]["T11_text"] > 20
    assert a["count"]["f0_theorems"] > 0


@pytest.mark.parametrize("fault", ["accept_final_stack", "ignore_dv", "self_citation", "budget_accept",
                                   "accept_malformed"])
def test_checker_power(fault, monkeypatch):
    """A kernel defect injected into the process is reported by the unit checks."""
    real = kernel.verify

    def broken(fd, registry, thm, budget=kernel.Budget()):
        v = real(fd, registry, thm, budget)
        if fault == "accept_final_stack" and v.reason == "final_stack":
            return kernel.Verdict("ACCEPT", "", "", v.steps)
        if fault == "self_citation" and v.reason == "forward_or_self_reference":
            return kernel.Verdict("REJECT", "unknown_label", v.detail)
        if fault == "budget_accept" and v.status == "UNKNOWN":
            return kernel.Verdict("ACCEPT", "", "", v.steps)
        if fault == "accept_malformed" and v.reason == "malformed":
            return kernel.Verdict("ACCEPT", "", "", 0)
        return v
    monkeypatch.setattr(kernel, "verify", broken)
    if fault == "ignore_dv":
        real_step = kernel.step

        def step(fd, st, stack, dvset, budget, steps, pos=0):
            return real_step(fd, st, stack, e8cases.DvRecorder(), budget, steps, pos)
        monkeypatch.setattr(kernel, "step", step)
        r = P.t1_unit((P.SEEDS["pilot"]["T1"], None, False, False, QUICK))      # has $d theorems
        assert r["fail"].get("T2a", 0) > 0, r["fail"]
        return
    r = _f0_unit()
    want = {"accept_final_stack": "T2a", "self_citation": "T3a", "budget_accept": "T5a", "accept_malformed": "T11"}
    assert r["fail"].get(want[fault], 0) > 0, r["fail"]


def test_tamper_battery_refused_and_semantic_oracles():
    from crucible6.formal import f0
    items, reg = f0.corpus()
    fd = f0.load_f0()
    for name, data in e8cases.tamper_battery(fd, reg):
        assert e8cases.loads_refused(fd, data, reg.anchor()) == (True, "RegistryError"), name
    assert not f0.f0_rule_holds(("|-", "x", "=", "y")) and f0.f0_rule_holds(("|-", "y", "=", "x"),
                                                                             (("|-", "x", "=", "y"),))
    assert len(f0.f0_models_strong()) == 167


@pytest.mark.skipif(not TOOLS, reason="pinned external verifiers missing")
def test_quick_run_end_to_end(tmp_path):
    ev = tmp_path / "evidence"
    rc = accept.main(["E8", "--scale", "quick", "--procs", "8", "--out", str(tmp_path / "raw"),
                      "--evidence-dir", str(ev)])
    runs = list((tmp_path / "raw" / "E8").iterdir())
    assert len(runs) == 1 and runs[0].name.startswith("pilot-quick-")
    rec = json.loads((runs[0] / "evidence.pilot.json").read_text())
    assert not (ev / "E8.json").exists()
    crit = {c["id"]: c for c in rec["criteria"]}
    for cid in ("E8.T1", "E8.T2", "E8.T3", "E8.T4", "E8.T5", "E8.T6", "E8.T7", "E8.T9", "E8.T10", "E8.T11",
                "E8.T12"):
        assert crit[cid]["pass"], (cid, crit[cid]["value"])
    assert crit["E8.T8"]["value"]["a"]["pass"] and "E8.units" not in crit
    assert rc == (0 if crit["E8.T8"]["pass"] else 1)
    assert min(rec["seeds"]["T1"] + rec["seeds"]["T9"]) >= 9_900_000 and rec["seeds"]["F0"] >= 9_900_000
    assert (runs[0] / "SHA256SUMS").exists() and not (runs[0] / "rows").exists()
    assert len({(s["stream_sha256"], s["foundations_sha256"]) for s in crit["E8.T7"]["value"]["subprocesses"]}) == 1
    assert rec["scope"] == P.SCOPE
