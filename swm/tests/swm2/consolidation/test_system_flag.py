"""``SWMConfig.consolidation_v2``: off by default (the lexical L3 pass, byte-for-byte as before); on, the L3 call
runs consolidation v2 as its knowledge pass and keeps the rest of the L3 report."""
import json

from swm2.consolidation import load_report, rollback
from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
from swm2.envs.toy import ToyShopDev
from swm2.learner.levels import Consolidator


def make(root, n=12, **cfg):
    dev = ToyShopDev(n_tasks=n, seed=0)
    swm = SWMv2(root, SWMConfig(**{"engine": "E4", "l3_every": 6, **cfg}), executor_llm=ScriptedToyExecutor(),
                learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    return dev, swm


def test_flag_is_off_by_default_and_the_old_pass_is_unchanged(tmp_path):
    assert SWMConfig().consolidation_v2 is False
    dev, swm = make(tmp_path / "off")
    recs = swm.run_stream(dev, dev.task_refs()[:6], stream="s")
    rep = json.loads((tmp_path / "off" / "l3" / "l3_001.json").read_text())
    assert "consolidation_v2" not in rep and not (tmp_path / "off" / "consolidation").exists()
    assert any(o["op"] == "briefings" for o in rep["ops"]) and recs[-1]["l3"]["commit"]
    assert swm.repo.journal()[-1]["author"] == "learner/L3" or any(j["author"] == "learner/L3" for j in swm.repo.journal())
    assert all("swm3" not in (swm.repo.view.peek(i).meta or {}) for i in swm.repo.view.ids())
    swm.close()


def test_flag_on_runs_v2_inside_l3_and_can_be_rolled_back(tmp_path):
    dev, swm = make(tmp_path / "on", consolidation_v2=True)
    swm.run_stream(dev, dev.task_refs()[:12], stream="s")
    l3 = json.loads(sorted((tmp_path / "on" / "l3").glob("*.json"))[-1].read_text())
    assert {"metrics_before", "metrics_after", "wm_revision", "skills_regression", "compression"} <= set(l3)
    v2 = l3["consolidation_v2"]
    assert v2["status"] in ("committed", "no_change") and v2["retention"] == 1.0
    assert [o["op"] for o in l3["ops"]] == ["consolidation_v2"]
    runs = sorted((tmp_path / "on" / "consolidation").glob("run_*.json"))
    assert len(runs) == 2  # one per L3 call (every 6 tasks)
    rep = json.loads(runs[-1].read_text())
    assert rep["evidence"]["episodes"] >= 11 and rep["run_id"] == v2["run_id"]
    assert not any(j["author"] == "learner/L3" for j in swm.repo.journal())  # the lexical pass did not run
    assert any(j["author"] == "learner/L3v2" for j in swm.repo.journal())
    view = swm.repo.view
    scored = [view.peek(i) for i in view.ids(("fact", "rule", "mechanism")) if view.peek(i).status != "retired"]
    assert scored and all(e.confidence is not None and "stats" in e.meta["swm3"] for e in scored)
    assert all(e.meta["swm3"]["stats"]["support_episodes"] >= 2 for e in scored if e.status == "confirmed")
    if rep["commit"] and swm.repo.head == rep["commit"]:
        before = load_report(swm.repo, rep["run_id"], tmp_path / "on" / "consolidation")["head_before"]
        rollback(swm.repo, rep["run_id"], report_dir=tmp_path / "on" / "consolidation")
        assert swm.repo.tree_id() == swm.repo.tree_id(before)
    swm.close()


def test_default_consolidator_signature_is_backward_compatible():
    import inspect
    sig = inspect.signature(Consolidator.run)
    assert sig.parameters["knowledge_pass"].default is None
