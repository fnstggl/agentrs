"""SWM3 audit round 2 (SK-02): negative tests of experiments/swm3/accept_skills.py -- a forged root, an emptied
contract, a vacuous contract, a stale rollback, a use that was never recorded. Every one must FAIL (exit 1); the
positive control passes on the same base. MECHANICS ONLY (fake model, toy environment, backend interp)."""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from swm2.skills import anchor, lifecycle
from swm2.skills import predicates as P
from swm2.skills import skill_contract as sc
from swm2.skills.plugin import SkillsPlugin
from swm2.skills.record import EvidenceItem, RegressionCase

from swm3_flow_toy import PUBLISH_WEAK, UNITS, Ctx, FlowEnv, World, answer

SCRIPT = Path(__file__).resolve().parents[3] / "experiments" / "swm3" / "accept_skills.py"
SRC = Path(__file__).resolve().parents[3] / "src"
PUB = {"record_id": "rec_p7", "channel": "press"}
RID = "s-publish-record-v1"


def run(root: Path, *extra: str) -> tuple[int, dict]:
    e = {**os.environ, "PYTHONPATH": str(SRC)}
    e.pop("SWM2_SKILL_BACKEND", None)
    p = subprocess.run([sys.executable, str(SCRIPT), "--root", str(root), "--repo", str(root / "lib"), "--data",
                        str(root), "--allow-fake", "--backend", "interp", *extra], capture_output=True, text=True,
                       env=e, timeout=300)
    try:
        return p.returncode, json.loads(p.stdout)
    except ValueError:
        raise AssertionError(p.stdout[-800:] + p.stderr[-1500:]) from None


def use_once(root: Path, name: str = "publish_record") -> None:
    w = World(root, "interp")
    pl = SkillsPlugin(w.lib, w.ad, run_id="accept", backend="interp")
    assert pl.invoke(Ctx(FlowEnv("flow.p")), name, PUB).ok
    assert pl.settle(episode_ok=True)[0].uses_ok == 1


def hand_edit(lib, rec) -> None:
    with lib.repo.transaction("hand edit", author="someone") as tx:
        tx.put(lib._entry(rec))


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """One skill admitted through the ladder, its traces on disk, one settled execute-route use."""
    root = tmp_path_factory.mktemp("swm3_repairs_accept_base")
    w = World(root, "interp")
    w.traces.save(root / "traces.jsonl")
    w.learn_all(("publish_record",))
    use_once(root)
    return root


@pytest.fixture()
def root(base, tmp_path):
    shutil.copytree(base, tmp_path / "s")
    return tmp_path / "s"


def test_positive_control_and_what_the_report_shows(root):
    code, rep = run(root)
    assert code == 0 and rep["verdict"] == "PASS" and rep["passing"] == [RID], rep.get("reason")
    s = rep["skills"][RID]
    assert all(s[k]["ok"] for k in ("admitted_through_library_api", "resolvable_real_instance_evidence",
                                    "contract_with_pre_and_post", "contract_passed_the_non_vacuity_rung",
                                    "execute_use_with_postconditions_true"))
    assert s["execute_use_with_postconditions_true"]["runs"][0].startswith("vr-")
    assert s["contract_passed_the_non_vacuity_rung"]["runs"] and rep["anchor"]["run_log_exists"]


def test_fails_on_a_forged_root_with_a_consistent_chain_and_fabricated_runs(tmp_path):
    """No skill was ever validated or used: a candidate's entry is rewritten with a status, a correct unkeyed hash
    chain through every rung, evidence rows, run-log lines to match, an L3 "use" and a contract copied from a
    genuine twin -- everything a writer of the root can make without the anchor key."""
    root = tmp_path / "s"
    w = World(root, "interp")
    w.traces.save(root / "traces.jsonl")
    src, step, replay = UNITS["publish_record"]
    assert w.kit([answer("publish_record", src, replay)]).synthesize(f"flowrun/flow.t1#{step}")["ok"]
    good = World(tmp_path / "good", "interp")
    good.learn_all(("publish_record",))
    donor = good.lib.current("publish_record")
    f = copy.deepcopy(w.lib.current("publish_record"))
    f.regression_cases, f.effects, f.contract = donor.regression_cases, donor.effects, donor.contract
    f.meta = {**f.meta, "contract": donor.meta["contract"], "validated_backend": "interp"}
    rows = []
    for e in donor.evidence + [EvidenceItem("L3", "", "pass", detail={"route": "execute", "post": "TRUE", "ok": True,
                                                                     "pre_check": {"allow": True}})]:
        if e.verdict != "pass":
            continue
        body = {"id": f"vr-forged{len(rows):03d}", "ts": time.time(), "record_id": f.record_id,
                "code_digest": f.digest, "level": e.level, "case": e.case, "verdict": "pass", "backend": "interp",
                "run_id": "forged", "log_digest": anchor.digest([]), "key_id": "0" * 12,
                "detail": {"route": "execute", "post": "TRUE", "ok": True, "pre_allow": True,
                           "contract_digest": donor.contract_digest, "instance": "flow.t2"}}
        rows.append({**body, "mac": "0" * 64})
        x = copy.deepcopy(e)
        x.detail = {**x.detail, "run": {"id": body["id"], "log_digest": body["log_digest"]}}
        f.evidence.append(x)
    with open(w.lib.runs.path, "a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    f.uses_ok = 1
    for to, c in (("admitted_L1", "ADMIT_L1"), ("admitted_L2", "ADMIT_L2")):
        f.history.append(lifecycle.make_event(f, f.history, kind="transition", frm=f.status, to=to, code=c,
                                              reason="forged", view_from="CANDIDATE", view_to="ACTIVE"))
        f.status = to
    f.route_default = "execute"
    hand_edit(w.lib, f)
    assert lifecycle.verify_history(World(root, "interp").lib.get("publish_record", 1)) == []
    code, rep = run(root)
    assert code == 1 and rep["verdict"] == "FAIL" and rep["by_stored_status"] == {"admitted_L2": 1}
    s = rep["skills"][RID]
    assert not s["admitted_through_library_api"]["ok"] and not s["resolvable_real_instance_evidence"]["ok"]
    assert not s["contract_passed_the_non_vacuity_rung"]["ok"] and not s["execute_use_with_postconditions_true"]["ok"]
    assert any("integrity anchor" in x for x in s["admitted_through_library_api"]["why"])
    assert s["contract_with_pre_and_post"]["ok"]                   # the copied contract alone does not help


def test_fails_when_the_contract_was_emptied(root):
    w = World(root, "interp")
    g = copy.deepcopy(w.lib.current("publish_record"))
    g.contract = {**g.contract, "pre": [], "post": [],
                  "effects": [{**e, "changes": []} for e in g.contract["effects"]]}
    hand_edit(w.lib, g)
    code, rep = run(root)
    s = rep["skills"][RID]
    assert code == 1 and rep["verdict"] == "FAIL"
    assert not s["admitted_through_library_api"]["ok"] and not s["contract_with_pre_and_post"]["ok"]
    assert not s["contract_passed_the_non_vacuity_rung"]["ok"]
    assert any("no postcondition" in x or "no postconditions" in x for x in s["contract_with_pre_and_post"]["why"])
    # the contract dropped altogether
    g.contract = {}
    hand_edit(w.lib, g)
    code, rep = run(root)
    assert code == 1 and not rep["skills"][RID]["contract_with_pre_and_post"]["ok"]


def test_fails_on_a_vacuous_contract(root):
    """Tautologies as pre and post (the reproducer's ``HasCapability``), and a contract of write-count and
    parameter predicates: "non-empty pre AND post that parse" is not enough."""
    w = World(root, "interp")
    taut = {"pred": P.HasCapability("publish").to_dict(), "src": "proposed", "id": "0"}
    for post in ([taut], [{"pred": P.WriteCountAtMost(999).to_dict(), "src": "proposed", "id": "1"},
                          {"pred": P.ParamNonEmpty("record_id").to_dict(), "src": "proposed", "id": "2"}]):
        g = copy.deepcopy(w.lib.current("publish_record") if w.lib.admitted() else w.lib.get("publish_record", 1))
        g.contract = {**g.contract, "pre": [taut], "post": post,
                      "effects": [{**e, "changes": []} for e in g.contract["effects"]]}
        hand_edit(w.lib, g)
        code, rep = run(root)
        s = rep["skills"][RID]
        assert code == 1 and rep["verdict"] == "FAIL"
        assert any("vacuous" in x for x in s["contract_with_pre_and_post"]["why"])
        assert not s["contract_passed_the_non_vacuity_rung"]["ok"]
    # the criterion itself, on the record as the library holds it in memory (no hand edit involved)
    spec = importlib.util.spec_from_file_location("accept_skills", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    good = World(root.parent / "fresh", "interp")
    good.traces.save(root.parent / "fresh" / "traces.jsonl")
    good.learn_all(("publish_record",))
    rec = good.lib.current("publish_record")
    res = mod.check_skill(good.lib, rec, {"flowrun/flow.t1", "flowrun/flow.t2", "flowrun/flow.t3"}, None)
    assert res["contract_with_pre_and_post"]["ok"] and res["contract_passed_the_non_vacuity_rung"]["ok"]
    assert not res["execute_use_with_postconditions_true"]["ok"]                 # never used
    vac = copy.deepcopy(rec)
    vac.contract = {**rec.contract, "post": [taut], "effects": [{**e, "changes": []} for e in rec.contract["effects"]]}
    res = mod.check_skill(good.lib, vac, None, None)
    assert not res["contract_with_pre_and_post"]["ok"] and not res["contract_passed_the_non_vacuity_rung"]["ok"]
    assert sc.vacuity(vac.contract, []) == [] and sc.executable_errors(vac.contract, writes=True) == []


def test_fails_on_a_stale_rollback(root):
    """Version 2 supersedes version 1 (which had a recorded use) and is then quarantined: version 1 comes back
    QUEUED for revalidation (its interface was not re-checked). Nothing is in service: FAIL. After its cases have
    been re-run it passes again."""
    w = World(root, "interp")
    assert w.learn("publish_record", code=PUBLISH_WEAK.replace("publish_weak", "publish_record"))["status"] == \
        "admitted_L2"
    w.lib.quarantine(w.lib.current("publish_record"), "USE_FAILED", "test: version 2 failed in use")
    cur = World(root, "interp").lib.current("publish_record")
    assert cur.version == 1 and cur.meta["revalidate"]["code"] == "ROLLBACK_UNCHECKED"
    code, rep = run(root)
    assert code == 1 and rep["verdict"] == "FAIL"
    why = rep["skills"][RID]["admitted_through_library_api"]["why"]
    assert any("queued for revalidation (ROLLBACK_UNCHECKED)" in x for x in why)
    from swm2.skills.admission import revalidate
    w2 = World(root, "interp")
    assert revalidate(w2.lib, w2.lib.current("publish_record"), w2.val, reason="rolled back")[0]
    code, rep = run(root)
    assert code == 0 and rep["passing"] == [RID], rep.get("reason")


def test_fails_when_the_use_is_asserted_but_was_never_recorded(base, tmp_path):
    """The run-log row of the settled use is removed: the L3 evidence item (and its self-asserted detail) is still
    in the entry, but nothing recorded backs it."""
    root = tmp_path / "s"
    shutil.copytree(base, root)
    w = World(root, "interp")
    lines = w.lib.runs.path.read_text().splitlines()
    kept = [ln for ln in lines if json.loads(ln)["level"] != "L3"]
    assert len(kept) == len(lines) - 1
    w.lib.runs.path.write_text("".join(x + "\n" for x in kept))
    code, rep = run(root)
    s = rep["skills"][RID]
    assert code == 1 and not s["execute_use_with_postconditions_true"]["ok"]
    assert not s["admitted_through_library_api"]["ok"]             # an evidence item that resolves to nothing
    # what the recorded row of a genuine use says (this is what the acceptance check reads)
    rows = [json.loads(ln) for ln in World(base, "interp").lib.runs.path.read_text().splitlines()]
    use = next(r for r in rows if r["level"] == "L3")
    assert use["detail"]["route"] == "execute" and use["detail"]["post"] == "TRUE" and use["detail"]["pre_allow"]
    assert len(use["log_digest"]) == 64 and use["detail"]["ok"] is True
