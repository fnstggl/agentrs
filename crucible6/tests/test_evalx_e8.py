"""E8/v1 runner (crucible6.evalx.proc_e8): registered constants, prerequisite gate, checker power, and an
end-to-end quick run through the accept CLI (development seeds only; needs the pinned external verifiers)."""
from __future__ import annotations

import json

import pytest

from crucible6.evalx import accept, proc_e8 as P
from crucible6.formal import kernel, mmdiff

TOOLS = all(mmdiff.tools_available().values())


def test_registered_constants():
    assert accept._module("E8").VERSION == "E8/v1" and "E8" in accept.REQUIREMENTS
    assert P.SEED_T1["eval"] == 8_300_000 and P.SEED_T6["eval"] == 8_400_000 and P.SEED_F0["eval"] == 20_261_206
    assert P.COUNTS["full"][:2] == (200, 100) and P.COUNTS["pilot"][:2] == (200, 100)
    for mode in ("pilot",):                                   # development seeds only
        assert min(P.SEED_T1[mode], P.SEED_T6[mode], P.SEED_F0[mode]) >= 9_900_000
        n1, n6, _l = P.COUNTS["full"]
        dev = set(range(P.SEED_T1[mode], P.SEED_T1[mode] + n1)) | set(range(P.SEED_T6[mode], P.SEED_T6[mode] + n6))
        ev = set(range(8_300_000, 8_300_200)) | set(range(8_400_000, 8_400_100))
        assert not dev & ev
    assert P.MINIMA["T6"] == {"compared": 10_000, "accept": 1200, "per_reason": 20}
    assert P.MINIMA["T1"] == {"fg_reference": 1200, "citing": 300, "citing_foundations": 150, "dv_theorems": 150}
    assert P.MINIMA["T2"]["wrong_f_typecode"] == 800 and P.MINIMA["T2"]["dv_drop"] == 300
    assert P.BETA_FG == 200 and P.BETA_F0 == 400 and P.N_T4 == 20 and P.T7_SEEDS == ("0", "1", "12345")
    from crucible6.evalx.provenance import PROCEDURES_MD
    assert "`E8/v1`" in PROCEDURES_MD.read_text()


def test_gate():
    pre = P.prerequisites()
    good = dict(pre, f0_review_records=["docs/reviews/x.md"], head_detached=True)
    good["mmverify"] = dict(pre["mmverify"], sha256=P.PINS["mmverify_sha256"])
    good["knife"] = dict(pre["knife"], sha256=P.PINS["knife_sha256"])
    assert P.gate(good, pilot=False) is None
    assert "review" in P.gate(dict(good, f0_review_records=[]), pilot=False)
    assert P.gate(dict(good, f0_review_records=[]), pilot=True) is None
    assert "detached" in P.gate(dict(good, head_detached=False), pilot=False)
    assert P.gate(dict(good, head_detached=False), pilot=True) is None
    assert "knife" in P.gate(dict(good, knife={"path": "x", "sha256": None}), pilot=True)
    assert "mmverify" in P.gate(dict(good, mmverify={"path": "x", "sha256": "0" * 64}), pilot=True)
    assert "kernel.py" in P.gate(dict(good, kernel_lines=501), pilot=True)
    assert "f0_sha256" in P.gate(dict(good, f0_sha256="0" * 64), pilot=True)
    assert pre["kernel_lines"] <= 500 and pre["f0_sha256"] == P.PINS["f0_sha256"]
    assert pre["corpus_sha256"] == P.PINS["corpus_sha256"]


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
    rec["criteria"][0]["pass"] = False
    (tmp_path / "E11.json").write_text(json.dumps(rec))
    assert not P.e11_formal_record()["pass"]


def _f0_unit():
    return P.f0_t1_unit((9_970_000, 6, None, False))


def test_f0_unit_clean_and_deterministic():
    a, b = _f0_unit(), _f0_unit()
    assert a["fail"] == {} and a["stream_sha256"] == b["stream_sha256"] and a["n_stream"] > 300
    assert a["count"]["T3b_scenarios"] == 1 and a["count"]["T3a"] == 6 * 3 and "T4a" not in a["count"]   # T4 needs tools


@pytest.mark.parametrize("fault", ["accept_final_stack", "ignore_dv", "self_citation", "budget_accept"])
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
        return v
    monkeypatch.setattr(kernel, "verify", broken)
    if fault == "ignore_dv":
        real_step = kernel.step

        def step(fd, st, stack, dvset, budget, steps, pos=0):
            class All:
                def __contains__(self, _p):
                    return True
            return real_step(fd, st, stack, All(), budget, steps, pos)
        monkeypatch.setattr(kernel, "step", step)
        r = P.t1_unit((9_950_001, None, False, False))       # a development foundation with $d theorems
        assert r["fail"].get("T2a", 0) > 0
        return
    r = _f0_unit()
    want = {"accept_final_stack": "T2a", "self_citation": "T3a", "budget_accept": "T5a"}[fault]
    assert r["fail"].get(want, 0) > 0, r["fail"]


@pytest.mark.skipif(not TOOLS, reason="pinned external verifiers missing")
def test_quick_run_end_to_end(tmp_path):
    ev = tmp_path / "evidence"
    rc = accept.main(["E8", "--scale", "quick", "--procs", "8", "--out", str(tmp_path / "raw"),
                      "--evidence-dir", str(ev)])
    runs = list((tmp_path / "raw" / "E8").iterdir())
    assert len(runs) == 1 and runs[0].name.startswith("pilot-quick-")
    rec = json.loads((runs[0] / "evidence.pilot.json").read_text())
    assert not (ev / "E8.json").exists()                     # pilots never write the evidence record
    crit = {c["id"]: c for c in rec["criteria"]}
    for cid in ("E8.T1", "E8.T2", "E8.T3", "E8.T4", "E8.T5", "E8.T6", "E8.T7"):
        assert crit[cid]["pass"], (cid, crit[cid]["value"])
    assert crit["E8.T8"]["value"]["a"]["pass"]
    assert rc == (0 if crit["E8.T8"]["pass"] else 1)
    assert rec["seeds"]["T1"][0] >= 9_900_000 and rec["seeds"]["F0"] >= 9_900_000
    assert (runs[0] / "SHA256SUMS").exists() and not (runs[0] / "rows").exists()
    rows = [json.loads(x) for x in (runs[0] / "cases.jsonl").read_text().splitlines()]
    n_mm = len(list((runs[0] / "mm").rglob("*.mm")))
    assert n_mm == rec["metrics"]["mm_files"] and n_mm >= len([r for r in rows if r["t"] in ("T1", "T2", "T3a", "T6")])
    assert {r["t"] for r in rows} >= {"T1", "T1b", "T2", "T3a", "T6"}
    assert len({(s["stream_sha256"], s["foundations_sha256"]) for s in crit["E8.T7"]["value"]["subprocesses"]}) == 1
