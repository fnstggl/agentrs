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
    review = {"record": {"doc": "crucible6/docs/reviews/F0_REVIEW.json", "f0_sha256": P.PINS["f0_sha256"],
                         "verdict": "ACCEPT"}, "doc_exists": True, "doc_path": "x", "doc_consistent": True}
    good = dict(pre, f0_review=review, head_detached=True, python=P.PINS["python"])
    for k, pin in (("mmverify", "mmverify_sha256"), ("knife", "knife_sha256"), ("adversarial", "adversarial_sha256")):
        good[k] = dict(pre[k], sha256=P.PINS[pin])
    assert P.gate(good, pilot=False) is None
    for bad in ({"record": None, "doc_exists": False}, dict(review, doc_exists=False),
                dict(review, doc_consistent=False),
                dict(review, record=dict(review["record"], f0_sha256="0" * 64)),
                dict(review, record=dict(review["record"], verdict="REJECT"))):
        assert "f0_review" in P.gate(dict(good, f0_review=bad), pilot=False)
        assert P.gate(dict(good, f0_review=bad), pilot=True) is None
    assert "detached" in P.gate(dict(good, head_detached=False), pilot=False)
    assert "Python" in P.gate(dict(good, python="3.12.15"), pilot=True)
    assert "adversarial" in P.gate(dict(good, adversarial=dict(pre["adversarial"], sha256=None)), pilot=True)
    assert "body" in P.gate(dict(good, adversarial=dict(good["adversarial"], body_sha256="0")), pilot=True)
    assert "kernel.py" in P.gate(dict(good, kernel_lines=501), pilot=True)
    assert pre["kernel_lines"] <= 500 and pre["f0_sha256"] == P.PINS["f0_sha256"]
    assert pre["adversarial"]["sha256"] == P.PINS["adversarial_sha256"] == e8cases.ADVERSARIAL_SHA256
    assert pre["adversarial"]["body_sha256"] == P.PINS["adversarial_body_sha256"] == e8cases.R2_ORIGINAL_SHA256


def _fake_head(monkeypatch, files: dict):
    monkeypatch.setattr(P, "_head_text", lambda path: files.get(path))
    monkeypatch.setattr(P, "_head_files", lambda prefix: [k for k in files if k.startswith(prefix)])


def test_f0_review_read_from_head(monkeypatch):
    rec = {"doc": "F0_REVIEW.json", "f0_sha256": P.PINS["f0_sha256"], "verdict": "ACCEPT"}
    man = json.dumps({"requirements": [{"id": "E8", "f0_review": rec}]})
    _fake_head(monkeypatch, {"crucible6/docs/ACCEPTANCE_MANIFEST.json": man})
    got = P.f0_review_record()
    assert got["record"]["verdict"] == "ACCEPT" and not got["doc_exists"]
    doc = json.dumps({"f0_sha256": P.PINS["f0_sha256"], "verdict": "ACCEPT"})
    _fake_head(monkeypatch, {"crucible6/docs/ACCEPTANCE_MANIFEST.json": man, "crucible6/docs/reviews/F0_REVIEW.json": doc})
    got = P.f0_review_record()
    assert got["doc_exists"] and got["doc_consistent"] is True and got["doc_path"].endswith("F0_REVIEW.json")
    _fake_head(monkeypatch, {"crucible6/docs/ACCEPTANCE_MANIFEST.json": man,
                             "crucible6/docs/reviews/F0_REVIEW.json": doc.replace("ACCEPT", "REJECT")})
    assert P.f0_review_record()["doc_consistent"] is False


def test_t8_scans(monkeypatch):
    scan = P.kernel_isolation_scan()
    assert scan["pass"] and scan["imports"] == ["__future__", "dataclasses", "hashlib"]

    def rec(version, cid, ok, pilot=False, desc="formal verifier isolation"):
        return json.dumps({"procedure": {"version": version}, "verdict": "FAIL", "pilot": pilot,
                           "code": {"commit": "abc"}, "criteria": [{"id": cid, "description": desc, "pass": ok}]})
    path = "crucible6/evidence/E11.json"
    for files, want in (({}, False),
                        ({path: rec("E11/v5", "E11.C16", True)}, True),
                        ({path: rec("E11/v5", "E11.C16", False)}, False),
                        ({path: rec("E11/v5", "E11.C16", True, pilot=True)}, False),
                        ({path: rec("E11/v5.1", "E11.C16", True)}, False),
                        ({path: rec("E11/v4", "E11.C9", True, desc="VERIFY charged and fails: formal_bridge")}, False),
                        ({path: rec("E11/v5", "E11.C16x", True)}, False)):
        _fake_head(monkeypatch, files)
        assert P.e11_formal_record()["pass"] is want, files


def test_t7_eval_mode_is_gated(tmp_path):
    assert "parent-run" in P.eval_t7_refusal(None)
    (tmp_path / "run.log").write_text("[00:00:00] E8 E8/v2 commit deadbeef dirty=False pilot=False -> x\n")
    assert "not this commit" in P.eval_t7_refusal(str(tmp_path))
    assert P._main(["--t7", "--scale", "quick", "--mode", "eval", "--out", str(tmp_path / "o.json")]) == 2
    assert not (tmp_path / "o.json").exists()


def test_vendored_generator_is_r2s_and_behaves_identically():
    """formal/adversarial.py = R2's weird_diff.py plus a comment header; same cases for the same seeds."""
    import hashlib
    import importlib.util
    from crucible6.evalx.provenance import C6_DIR
    orig = C6_DIR / "docs" / "reviews" / "m4_formal_evidence" / "weird_diff.py"
    if orig.exists():
        assert hashlib.sha256(orig.read_bytes()).hexdigest() == e8cases.R2_ORIGINAL_SHA256
        spec = importlib.util.spec_from_file_location("r2_weird_diff_original", orig)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ven = e8cases.r2_generator()
        for seed in (P.SEEDS["pilot"]["T9"], P.SEEDS["pilot"]["T9"] + 1):
            a, b = mod.cases_for(seed, 8), ven.cases_for(seed, 8)
            assert a[0].hash == b[0].hash
            assert [(k, len(e), kernel.format_theorem(t)) for k, e, t in a[1]] == \
                [(k, len(e), kernel.format_theorem(t)) for k, e, t in b[1]]


def _f0_unit():
    return P.f0_t1_unit((P.SEEDS["pilot"]["F0"], None, False, QUICK))


def test_f0_unit_clean_and_deterministic():
    a, b = _f0_unit(), _f0_unit()
    assert a["fail"] == {} and a["stream_sha256"] == b["stream_sha256"] and a["n_stream"] > 300
    assert a["count"]["T3b_scenarios"] == 1 and a["count"]["T11_object"] > 10 and a["count"]["T11_text"] > 20
    assert a["count"]["T11_units"] == 1 and a["count"]["f0_theorems"] > 0
    assert a["count"]["f0_meaningful_conditional"] > 0 and a["count"]["f0_cuts"] > 0


def test_hyp_theorems_depend_on_their_hypotheses():
    from crucible6.formal import f0
    from crucible6.formal.rand import Draws
    from crucible6.formal.registry import RegistryView
    fd, models = f0.load_f0(), f0.f0_models_strong()
    d, meaningful = Draws(5, 10), 0
    for _ in range(60):
        t = e8cases.hyp_theorem(fd, d)
        if t is None:
            continue
        assert any(x.startswith("h.") for x in t.proof)
        assert kernel.verify(fd, RegistryView(fd.hash, ()), t).accepted
        assert f0.f0_rule_holds(t.stmt, t.ehyps, models)
        meaningful += not f0.f0_rule_holds(t.stmt, (), models)
    assert meaningful >= 5


def _faithful_step_without_e_unification(monkeypatch):
    import inspect
    src = inspect.getsource(kernel.step)
    check = ("            if sum(len(sub[s]) if s in sub else 1 for s in h) != len(entry) or _subst(h, sub) != entry:\n"
             "                return _reject(\"unification\", f\"{fr.label}@{pos} ehyp {j}\", steps)\n")
    assert check in src
    ns = dict(kernel.__dict__)
    exec(src.replace(check, "            pass\n"), ns)
    monkeypatch.setattr(kernel, "step", ns["step"])


def test_t10_power_against_e_unification_defect(monkeypatch):
    """R2 N10: a faithful copy of kernel.step without the $e unification check makes T10 fail."""
    from crucible6.formal import f0
    from crucible6.formal.logic import Grammar
    from crucible6.formal.rand import Draws
    _faithful_step_without_e_unification(monkeypatch)
    fd, models = f0.load_f0(), f0.f0_models_strong()
    u = P._Unit("T1", "F0", None, False)
    P._t10(u, fd, (), Draws(1, 10), 400,
           lambda t: P._oracle_len_ok(t) and f0.f0_rule_holds(t.stmt, t.ehyps, models), Grammar(fd), "f0")
    assert u.fail.get("T10", 0) > 0


@pytest.mark.skipif(not TOOLS, reason="pinned external verifiers missing")
def test_t9_power_against_flipped_verdicts(monkeypatch):
    """R2 N10: a kernel whose ACCEPTs are flipped to REJECT is caught by T9's differential."""
    real = kernel.verify

    def flipped(fd, registry, thm, budget=kernel.Budget()):
        v = real(fd, registry, thm, budget)
        return kernel.Verdict("REJECT", "final_stack", "flipped", v.steps) if v.accepted else v
    monkeypatch.setattr(kernel, "verify", flipped)
    r = P.t9_unit((P.SEEDS["pilot"]["T9"], None, dict(P.COUNTS["quick"], per_adv=6)))
    assert r["fail"].get("T9", 0) > 0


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


def test_oracle_handles_terms_deeper_than_the_default_recursion_limit():
    """A statement within the kernel's default expr_len can nest > 1,000 deep; the oracle (via _deep) evaluates it
    and restores the recursion limit."""
    import sys
    from crucible6.formal import f0
    t = ("x",)
    for _ in range(1300):
        t = ("(", "f") + t + (")",)
    st = ("|-",) + t + ("=", "0")                # within expr_len, as hypothesis and as statement
    assert len(st) <= kernel.Budget().expr_len
    lim = sys.getrecursionlimit()
    assert P._deep(f0.f0_rule_holds, st, (st,), f0.f0_models_strong()[:4]) is True
    assert P._deep(f0.f0_rule_holds, st, (), f0.f0_models_strong()) is False
    assert P._deep(f0.parse_f0, "wff", st[1:]) is not None
    assert sys.getrecursionlimit() == lim
