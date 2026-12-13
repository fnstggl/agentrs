"""SWMv2 end to end on the toy dev env with scripted fakes (mechanics only, not evidence)."""
import json
import subprocess

import pytest

from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
from swm2.envs.toy import ToyShopDev


def make(root, n=12, **cfg):
    dev = ToyShopDev(n_tasks=n, seed=0)
    swm = SWMv2(root, SWMConfig(**{"engine": "E4", "l3_every": 6, **cfg}), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    return dev, swm


@pytest.fixture(scope="module")
def run12(tmp_path_factory):
    root = tmp_path_factory.mktemp("run12")
    dev, swm = make(root)
    recs = swm.run_stream(dev, dev.task_refs()[:12], stream="s")
    return root, dev, swm, recs


def test_layout_and_journal(run12):
    root, dev, swm, recs = run12
    assert len(recs) == 12 and (root / "knowledge" / "repo.json").exists() and (root / "ckpt" / "state.json").exists()
    assert len(list((root / "episodes").glob("ep*.json"))) == 12
    kinds = [j["kind"] for j in swm.journal()]
    assert kinds.count("task_start") == 12 and kinds.count("task_end") == 12 and kinds.count("L2") == 12
    assert kinds.count("L3") == 2  # every K=6 tasks


def test_trace_has_predictions_outcomes_surprises(run12):
    root, *_ = run12
    tr = json.loads((root / "episodes" / "ep0004.json").read_text())
    steps = tr["wm"]["steps"]
    assert steps and all({"prediction", "outcome", "events", "id", "key", "obs_sha"} <= set(s) for s in steps)
    assert tr["knowledge"]["package"]["tokens"] <= tr["knowledge"]["package"]["budget"]
    assert tr["feedback"]["id"] == "toyshop:ep0004:feedback" and set(tr["usage_delta"]) >= {"executor", "learner_L2"}


def test_l1_causal_chain_logged(run12):
    root, *_ = run12
    chains = [c for p in sorted((root / "episodes").glob("*.json")) for c in json.loads(p.read_text())["wm"]["l1"]]
    assert chains, "L1 never fired on the toy stream"
    for c in chains:
        assert c["surprise"]["why"] in ("surprise", "repeated_error")
        assert c["prompt_digest"] and c["response"] and "later" in c
        if c["note_injected"]:
            assert c["note"]
    changed = [c for c in chains if c["note_injected"] and c["later"]["changed"]]
    assert changed, "no chain where the injected note was followed by a different action"


def test_note_reaches_executor(run12):
    root, *_ = run12
    for p in sorted((root / "episodes").glob("*.json")):
        tr = json.loads(p.read_text())
        for c in tr["wm"]["l1"]:
            if c["note_injected"]:
                notes = [n["text"] for n in tr["notes"]]
                assert any(c["chain_id"] in n for n in notes)
                return
    pytest.fail("no injected note")


def test_repo_writes_have_provenance(run12):
    root, dev, swm, recs = run12
    view = swm.repo.view
    for eid in view.ids():
        e = view.peek(eid)
        if e.kind in ("fact", "rule", "mechanism", "example"):
            assert e.derived_from, eid
            assert all(swm.resolve(x) for x in e.derived_from), (eid, e.derived_from)
    lines = [json.loads(x) for x in (root / "knowledge" / "journal.jsonl").read_text().splitlines() if x.strip()] \
        if (root / "knowledge" / "journal.jsonl").exists() else []
    learner = [x for x in lines if "learner/L2" in json.dumps(x)]
    assert learner and all("provenance" in json.dumps(x) for x in learner)
    log = subprocess.run(["git", "-C", str(root / "knowledge"), "log", "--format=%s%n%b"], capture_output=True,
                         text=True).stdout
    assert "author: learner/L0" in log and "author: learner/L2" in log


def test_teacher_executor_usage_separate(run12):
    _, _, swm, _ = run12
    u = swm.usage.as_dict()
    assert u["executor"]["calls"] > 0 and u["learner_L2"]["calls"] > 0 and u["learner_L1"]["calls"] > 0
    assert u["learner_total"]["calls"] == u["learner_L1"]["calls"] + u["learner_L2"]["calls"] + u["learner_L3"]["calls"]


def test_l3_report(run12):
    root, *_ = run12
    rep = json.loads(sorted((root / "l3").glob("*.json"))[-1].read_text())
    c = rep["compression"]
    assert c["after"]["tokens"] <= c["before"]["tokens"] and c["provenance_preserved"]
    assert {"metrics_before", "metrics_after", "wm_revision", "skills_regression"} <= set(rep)
    assert rep["skills_regression"]["component"] == "null"


def test_restart_gives_identical_digests(run12, tmp_path):
    root, dev, swm, _ = run12
    d0 = swm.digests()
    swm2 = SWMv2.load(root, executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    d1 = swm2.digests()
    assert d0 == d1
    # the stream is finished: resuming does nothing
    assert swm2.run_stream(dev, dev.task_refs()[:12], stream="s") == []


def test_ablation_no_in_task_learning(tmp_path):
    dev, swm = make(tmp_path, in_task_learning=False)
    recs = swm.run_stream(dev, dev.task_refs()[:6])
    trs = [json.loads((tmp_path / "episodes" / f"{r['episode']}.json").read_text()) for r in recs]
    assert all(not t["notes"] and not t["wm"]["l1"] for t in trs)
    assert all(s.get("outcome") is not None for t in trs for s in t["wm"]["steps"])  # replayed through L0
    assert len(swm.wm.store) == sum(len(t["wm"]["steps"]) for t in trs)


def test_engine_e1_and_e2(tmp_path):
    for eng in ("E1", "E2"):
        dev, swm = make(tmp_path / eng, engine=eng, l3_every=0)
        recs = swm.run_stream(dev, dev.task_refs()[:5])
        assert all(r["l2"]["engine"].startswith(eng) for r in recs)
        assert sum(len(r["l2"]["commits"]) for r in recs) > 0
        assert all(r["l1_chains"] == 0 for r in recs)  # L1 only in E4 by default


def test_no_llm_learning_loop_is_l0_only(tmp_path):
    dev = ToyShopDev(n_tasks=4, seed=0)
    swm = SWMv2(tmp_path, SWMConfig(engine="E2"), executor_llm=ScriptedToyExecutor())
    recs = swm.run_stream(dev, dev.task_refs()[:4])
    assert all("l2" not in r for r in recs) and len(swm.wm.store) > 0
    assert swm.usage.as_dict()["learner_total"]["calls"] == 0


def test_export_repo_history(run12, tmp_path):
    _, _, swm, _ = run12
    out = swm.export_repo_history(tmp_path / "bundle")
    assert out["ok"] and (tmp_path / "bundle" / "knowledge.git.bundle").stat().st_size > 0
    head = (tmp_path / "bundle" / "knowledge_head.txt").read_text()
    assert head.startswith(f"head {swm.repo.head}")
    clone = tmp_path / "clone"
    r = subprocess.run(["git", "clone", "-q", str(tmp_path / "bundle" / "knowledge.git.bundle"), str(clone)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert subprocess.run(["git", "-C", str(clone), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip() == swm.repo.head


def test_prequential_scoring_flag_wires_scorer(tmp_path):
    """prequential_scoring=True installs a PrequentialScorer into inner_wm."""
    from swm2.wm.scoring import PrequentialScorer
    dev, swm = make(tmp_path, prequential_scoring=True, l3_every=0)
    assert isinstance(swm.inner_wm.prequential_scorer, PrequentialScorer)
    recs = swm.run_stream(dev, dev.task_refs()[:4])
    assert len(recs) == 4
    assert swm.inner_wm.prequential_scorer is not None
