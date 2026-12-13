"""swm2.skills in the SWMv2 slot: make_component (dormant until bind), the whole skills path inside the learning loop
on the toy (MECHANICS ONLY, scripted fakes: never evidence), persistence and the evidence guard.

    cd /home/user/agentrs && /home/user/swm_ext/venvs/swm/bin/python -m pytest -q swm/tests/swm2/skills/test_swm2_skills_component.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL1  # noqa: E402
from swm2.core.skills_slot import NullSkills  # noqa: E402
from swm2.envs.toy import ToyShopDev  # noqa: E402
from swm2.skills import SkillLibrary, make_component  # noqa: E402
from swm2.skills.component import SkillsComponent  # noqa: E402
from swm2.skills.fakes import ScriptedSkillLearner, SkillAwareToyExecutor, TemplateSkillWriter  # noqa: E402
from swm2.skills.library import ProvenanceError  # noqa: E402

N = 30


def test_dormant_component_is_null(tmp_path):
    c = make_component(tmp_path / "ckpt" / "skills")
    assert isinstance(c, SkillsComponent) and c.name == "null" and not c.bound
    assert c.plugin(object()) is None and c.learner_tools(object()) == []
    assert c.regress()["component"] == "null"
    assert c.digest() == NullSkills().digest()
    c.on_episode(None, None, episode_id="x")                 # no-op while dormant
    swm = SWMv2(tmp_path / "sys", SWMConfig(), skills="auto")
    assert isinstance(swm.skills, SkillsComponent) and swm.skills.name == "null"


def _system(root: Path, dev: ToyShopDev, ex=None) -> SWMv2:
    swm = SWMv2(root, SWMConfig(engine="E4", l3_every=10), executor_llm=ex or SkillAwareToyExecutor(),
                learner_llm=ScriptedSkillLearner(), l1_llm=ScriptedL1())
    swm.skills.bind(swm, llm=TemplateSkillWriter(), dev=dev, run_id="p2dev_skills_test_component")
    return swm


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("component") / "sys"
    dev = ToyShopDev(n_tasks=N, seed=0, orders_per_task=(2, 2), p_pending=0.0)
    ex = SkillAwareToyExecutor()
    swm = _system(root, dev, ex)
    recs = swm.run_stream(dev, dev.task_refs(), stream="t")
    ev = [json.loads(x) for x in (root / "skills" / "events.jsonl").read_text().splitlines()]
    return {"swm": swm, "dev": dev, "ex": ex, "recs": recs, "root": root, "events": ev}


@pytest.mark.skipif(sys.platform == "darwin", reason="sandbox requires Linux (os.memfd_create unavailable on macOS)")
def test_trace_bundle_shows_the_whole_skills_path(run):
    swm, root, ev = run["swm"], run["root"], run["events"]
    comp = swm.skills
    # 1 capture: one trace per episode, instance = the dev task ref
    caps = [e for e in ev if e["kind"] == "capture"]
    assert len(caps) == N and all(e["captured"] for e in caps)
    assert {t.instance_ref for t in comp.traces.all()} == set(run["dev"].task_refs())
    # 2 a learner tool call -> 3 synthesis through the logged call path (fake origin)
    tool_calls = []
    for p in sorted((root / "episodes").glob("*.json")):
        tr = json.loads(p.read_text())
        tool_calls += [x for x in (tr.get("l2") or {}).get("log", []) if x.get("kind") == "tool"]
    synth = [x for x in tool_calls if x["tool"] == "skill_synthesize" and x["ok"]]
    assert synth, [x["tool"] for x in tool_calls]
    calls = {c["call_id"]: c for c in comp.log.all()}
    assert calls and all(c.get("origin") == "fake" or (c.get("meta") or {}).get("origin") == "fake"
                         for c in calls.values())
    assert all(c == "ok" for c in comp.log.chain().values())
    # 4 static gate, L1, L2 -> admitted, with the synthesis call id in the provenance
    adm = comp.library.admitted()
    assert adm, comp.status()
    r = next(x for x in adm if x.status in ("admitted_L2", "trusted"))
    assert set(r.provenance.llm_call_ids) <= set(calls) and r.provenance.origin == "fake"
    levels = {(e.level, e.verdict) for e in r.evidence}
    assert {("S", "pass"), ("L1", "pass"), ("L2", "pass")} <= levels
    assert r.route_default == "execute"
    # 5 the executor used an admitted skill on an unseen instance -> 6 settle (L3 evidence)
    settled = [u for e in ev if e["kind"] == "settle" for u in e["settled"]]
    assert settled, "no skill use was settled"
    seen = {c.instance_ref for c in r.regression_cases}
    assert any(u["use"]["skill"] == r.name and u["use"]["instance"] not in seen for u in settled) or \
        any(u["use"]["instance"] not in {c.instance_ref for x in adm for c in x.regression_cases} for u in settled)
    assert any(e.level == "L3" for x in comp.library.records() for e in x.evidence)
    # commits of the library are learner commits in the ONE knowledge repository
    log = swm.repo.journal()
    skill_authors = {j.get("author") for j in log if any(str(op.get("id", "")).startswith("s-")
                                                          for op in j.get("ops", []))}
    assert skill_authors and skill_authors <= {"learner/L2", "learner/L3"}, skill_authors


@pytest.mark.skipif(sys.platform == "darwin", reason="sandbox requires Linux (os.memfd_create unavailable on macOS)")
def test_fake_skills_never_count_as_evidence(run):
    comp = run["swm"].skills
    rep = comp.evidence_report()
    assert rep["counted"] == 0 and not rep["learned"] and rep["not_counted"]
    # a production library (no mechanics mode) refuses the same fake-origin record
    prod = SkillLibrary(run["swm"].repo, comp.log)
    r = comp.library.admitted()[0]
    assert prod.verify_provenance(r), "a fake-origin record verified without allow_fake"
    with pytest.raises(ProvenanceError):
        prod.propose(type(r).from_payload({**r.to_payload(), "name": r.name + "_copy", "status": "candidate"}))


def test_regress_and_persistence(run, tmp_path):
    swm, dev = run["swm"], run["dev"]
    regs = [e for e in run["events"] if e["kind"] == "regress"]
    assert regs and all(e["component"] == "swm2.skills" for e in regs)
    l3 = [json.loads(p.read_text()) for p in sorted((swm.root / "l3").glob("*.json"))] \
        if (swm.root / "l3").exists() else []
    assert not l3 or all((x.get("skills_regression") or {}).get("component") == "swm2.skills" for x in l3)
    d0 = swm.digests()["skills"]
    assert d0 != NullSkills().digest()
    again = SWMv2.load(swm.root, executor_llm=SkillAwareToyExecutor(), learner_llm=ScriptedSkillLearner(),
                       l1_llm=ScriptedL1())
    assert again.skills.digest() == NullSkills().digest()           # dormant until bound
    again.skills.bind(again, llm=TemplateSkillWriter(), dev=dev, run_id="p2dev_skills_test_component")
    assert again.skills.digest() == d0
    assert len(again.skills.traces.all()) == N


def test_ab_capture_refuses_reserved_tasks(tmp_path):
    pytest.importorskip("automationbench")
    from swm2.skills.ab import reservation
    reserved, dev = reservation()
    if not reserved:
        pytest.skip("no reservation list")
    c = SkillsComponent(tmp_path)

    class _Ad:
        name = "automationbench"
    c.adapter = _Ad()
    assert c._capture_allowed(sorted(reserved)[0]) is False
    if dev - reserved:
        assert c._capture_allowed(sorted(dev - reserved)[0]) is True
