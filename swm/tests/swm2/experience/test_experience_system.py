"""The pipeline inside SWMv2 (toy dev env, scripted fakes): learner failures, a real SIGKILL, serving, backfill."""
import json
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from swm.llm import ChatResult, Usage

from swm2.core import SWMConfig, SWMv2
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor
from swm2.envs.toy import ToyShopDev
from swm2.experience import all_experiences, experiences_for
from swm2.experience.audit import audit
from swm2.experience.backfill import backfill, main as backfill_main
from swm2.experience.serving import SECTION_TITLE

WORKER = Path(__file__).resolve().parent / "xp_worker.py"


class LoopingL2:
    """Never finishes: every turn asks for another tool call, so the L2 session runs out of turns."""

    def chat(self, messages, *, tools=None, **kw):
        name = sorted(t["function"]["name"] for t in tools)[0] if tools else "kn_search"
        tc = [{"id": "c0", "type": "function", "function": {"name": name, "arguments": "{}"}}]
        return ChatResult("", "", Usage(calls=1), {}, tc)


class RaisingL2:
    def chat(self, messages, **kw):
        raise RuntimeError("learner backend down")


def system(root, learner, **cfg):
    dev = ToyShopDev(n_tasks=6, seed=0)
    swm = SWMv2(root, SWMConfig(**{"engine": "E4", "l3_every": 0, **cfg}), executor_llm=ScriptedToyExecutor(),
                learner_llm=learner, l1_llm=ScriptedL1())
    return dev, swm


@pytest.mark.parametrize("mode", ["l2_exhausts_turns", "l2_llm_raises", "l2_session_raises", "no_learner"])
def test_experience_is_created_whatever_the_learner_does(tmp_path, mode, monkeypatch):
    learner = {"l2_exhausts_turns": LoopingL2(), "l2_llm_raises": RaisingL2(), "l2_session_raises": ScriptedL2(),
               "no_learner": None}[mode]
    dev, swm = system(tmp_path / "s", learner, l2_max_turns=2)
    ref = dev.task_refs()[0]
    if mode == "l2_session_raises":  # the L2 session itself blows up: run_task raises before trace and checkpoint

        def boom(*a, **kw):
            raise RuntimeError("learner session crashed")
        monkeypatch.setattr(swm.l2, "learn", boom)
        with pytest.raises(RuntimeError, match="learner session crashed"):
            swm.step(dev, ref)
        assert not (tmp_path / "s" / "episodes" / "ep0001.json").exists() and not (tmp_path / "s" / "ckpt").exists()
    else:
        rec = swm.step(dev, ref)
        assert rec["feedback"]["score"] == 1.0 and rec["experience"]["results"][0]["outcome"] == "created"
        want = {"l2_exhausts_turns": "max_turns", "l2_llm_raises": "error"}.get(mode)
        assert (rec["l2"]["stopped"] == want) if want else ("l2" not in rec)
    (e,) = all_experiences(swm.repo)
    assert e.payload["polarity"] == "positive" and e.evidence_for == ["toyshop:ep0001"]
    assert not [x for x in swm.repo.view.ids(kinds=("example",)) if x != e.id]  # the learner wrote no example itself
    raw = json.loads((tmp_path / "s" / "experience" / "raw" / "ep0001.json").read_text())
    assert raw["feedback"]["score"] == 1.0 and raw["instruction"] and raw["transitions"][0]["observation"]
    assert swm.experience.status()["jobs"] == {"extract:done": 1}
    swm.close()


def test_without_the_pipeline_a_full_score_episode_leaves_no_experience(tmp_path):
    dev, swm = system(tmp_path / "s", LoopingL2(), l2_max_turns=2, experience_pipeline=False)
    assert swm.step(dev, dev.task_refs()[0])["feedback"]["score"] == 1.0
    assert not swm.repo.view.ids(kinds=("example",)) and not (tmp_path / "s" / "experience").exists()
    swm.close()


@pytest.fixture(scope="module")
def run6(tmp_path_factory):
    root = tmp_path_factory.mktemp("run6") / "s"
    dev, swm = system(root, ScriptedL2(), l3_every=3)
    recs = swm.run_stream(dev, dev.task_refs()[:6], stream="s")
    yield root, dev, swm, recs
    swm.close()


def test_all_evidence_resolves_and_gates_held(run6):
    root, dev, swm, recs = run6
    exps = all_experiences(swm.repo, None)
    assert exps and str(swm.repo.config.get("write_policy", "off")) in ("off", "enforce")
    for e in exps:
        assert e.evidence_for and all(swm.resolve(x) for x in e.evidence_for + e.derived_from), e.id
        assert not swm.resolve(e.evidence_for[0] + ":999")
        for s in e.payload["sources"]:
            assert s["episode"] in swm.state["episode_ids"] and s["feedback"] in swm.state["feedback_ids"]
            assert all(t in swm.wm.store.by_id for t in s["transitions"])
        assert e.scope.paths == ["shop/refunds/experience"]
    log = subprocess.run(["git", "-C", str(root / "knowledge"), "log", "--format=%an|%s"], capture_output=True,
                         text=True).stdout.splitlines()
    assert [x for x in log if "XP positive experience" in x] and all(x.startswith("learner:XP|") for x in log if "XP " in x)
    assert not [j for j in swm.journal() if j["kind"].startswith("experience")]  # no error, nothing to recover
    trace = json.loads((root / "episodes" / "ep0001.json").read_text())
    assert trace["experience"]["results"] and {"transitions", "wm", "feedback", "instruction", "tool_calls"} <= set(trace)


def test_audit_invariant_on_a_real_run(run6):
    root, dev, swm, recs = run6
    rep = audit(root)
    full = sum(r["feedback"]["score"] >= 1.0 for r in recs)
    assert rep["ok"] and rep["full_score_episodes"] == full and sum(rep["accounted"].values()) == full
    assert rep["accounted"]["own"] == rep["experiences"]["positive"] and rep["jobs"] == {"extract:done": 6}


def test_serving_is_off_by_default_and_on_by_flag(run6, tmp_path):
    root, dev, swm, recs = run6
    task = dev.make(dev.task_refs()[0], 0)[1]
    brief = next(e.brief for e in all_experiences(swm.repo))
    off = "\n".join(p.brief(task) or "" for p in swm.plugins(task, dev=dev))
    assert brief not in off and SECTION_TITLE not in off and "x-exp-" not in off
    kp = next(p for p in swm.plugins(task, dev=dev) if p.name == "knowledge")
    kp.brief(task)
    assert "x-exp-" not in kp.session.call("search", {"query": "worked run refund"})  # nor through the pull channel
    hits = experiences_for(swm.repo, task.instruction, dev.scope(task), 2)
    assert hits and hits[0].score >= hits[-1].score
    shutil.copytree(root, tmp_path / "s", symlinks=True)
    on = SWMv2.load(tmp_path / "s", config=SWMConfig(engine="E4", l3_every=0, experience_serving=True),
                    executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
    trace = {}
    text = "\n".join(p.brief(task) or "" for p in on.plugins(task, dev=dev, trace=trace))
    assert SECTION_TITLE in text and "Steps:" in text and trace["experience_served"]["served"][0]["id"] == hits[0].id
    assert trace["experience_served"]["tokens"] <= on.config.experience_tokens
    on.close()


@pytest.mark.parametrize("recover", [False, True])
def test_sigkill_between_commit_and_outcome_then_restart_is_exactly_once(tmp_path, recover):
    root = tmp_path / "s"
    extra = ["--recover-orphans"] if recover else []
    r = subprocess.run([sys.executable, str(WORKER), str(root), "--kill-at", "entry_committed", "--after", "2", *extra],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == -signal.SIGKILL, r.stderr[-2000:]
    files = root / "experience"
    job3 = [json.loads(p.read_text()) for p in (files / "jobs").glob("*.json")]
    assert sorted(j["state"] for j in job3) == ["done", "done", "pending"]  # ep0003: committed, not yet done
    assert (files / "raw" / "ep0003.json").exists() and not (files / "outcomes" / "ep0003.json").exists()
    assert not (root / "episodes" / "ep0003.json").exists()  # the old trace would not exist: the episode was lost
    r2 = subprocess.run([sys.executable, str(WORKER), str(root), *extra], capture_output=True, text=True, timeout=300)
    assert r2.returncode == 0, r2.stderr[-2000:]
    out = json.loads(r2.stdout.strip().splitlines()[-1])
    swm = SWMv2.load(root, executor_llm=ScriptedToyExecutor())
    exps = all_experiences(swm.repo, None)
    listed = [s["episode"] for e in exps for s in e.payload["sources"]]
    assert len(listed) == len(set(listed)) and len({e.payload["signature"] for e in exps}) == len(exps)
    assert out["status"]["jobs"] == {"extract:done": 5 if recover else 4} and audit(root)["ok"]
    killed = [x for x in listed if x.startswith("toyshop:ep0003-k")]
    if recover:  # the killed run's own trajectory was learned from, once, and its evidence resolves
        assert len(killed) == 1 and swm.resolve(killed[0]) and swm.resolve(killed[0] + ":0") and out["status"]["orphans"] == 0
        assert listed.count("toyshop:ep0003") == 1
    else:  # the record of the killed run is parked; the re-run under the same id is learned from, once
        assert not killed and listed.count("toyshop:ep0003") == 1 and out["status"]["orphans"] == 1
    # (ep0004 is a failed episode of the toy stream: no positive experience, by design)
    assert sorted(x for x in listed if "-k" not in x) == [f"toyshop:ep000{i}" for i in (1, 2, 3)]
    swm.close()


def test_backfill_dry_run_then_real_then_idempotent(tmp_path, capsys):
    dev, swm = system(tmp_path / "s", ScriptedL2(), experience_pipeline=False)
    swm.run_stream(dev, dev.task_refs()[:5], stream="s")
    swm.close()
    root = tmp_path / "s"
    dry = backfill(root, dry_run=True)
    assert dry["dry_run"] and not (root / "experience").exists() and dry["experiences"]["positive"] >= 1
    real = backfill(root)
    keys = ("episodes", "eligible_success_episodes", "experiences", "associations", "negatives_held", "skips_by_reason",
            "results_by_polarity_outcome")
    assert {k: real[k] for k in keys} == {k: dry[k] for k in keys} and real["audit"]["ok"]
    assert real["episodes"] == 5 and real["checkpoint_updated"]["repo_head"] != real["checkpoint_updated"]["repo_head_before"]
    again = backfill(root)
    assert again["experiences_created_this_run"] == 0 and again["jobs_done_this_run"] == 0 and again["checkpoint_updated"] is None
    assert backfill_main([str(root)]) == 0
    capsys.readouterr()
    swm2 = SWMv2.load(root, executor_llm=ScriptedToyExecutor())  # the checkpoint points at the backfilled head
    exps = all_experiences(swm2.repo, None)
    assert len(exps) == real["experiences"]["positive"] + real["experiences"]["negative"] >= 1
    assert all(swm2.resolve(x) for e in exps for x in e.evidence_for + e.derived_from)
    swm2.close()


def test_enrich_job_in_the_system_is_validated_and_booked_separately(tmp_path):
    # ScriptedL2 answers the enrichment prompt with prose: rejected, the deterministic record stays as it is
    dev, swm = system(tmp_path / "s", ScriptedL2(), experience_enrich=True)
    rec = swm.step(dev, dev.task_refs()[0])
    (e,) = all_experiences(swm.repo)
    jobs = {j["kind"]: j for j in swm.experience.files.jobs()}
    assert jobs["extract"]["state"] == "done" and jobs["enrich"]["state"] == "failed" and jobs["enrich"]["retryable"]
    assert jobs["enrich"]["reason"].startswith("EnrichmentRejected: malformed") and "enrichment" not in e.payload
    assert rec["usage_delta"]["learner_XP"]["calls"] == 1 and rec["usage_delta"]["learner_L2"]["calls"] >= 1
    assert [j["job_kind"] for j in swm.journal() if j["kind"] == "experience_job_failed"] == ["enrich"]
    swm.close()
