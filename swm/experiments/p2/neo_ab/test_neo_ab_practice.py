"""Team SW's practice loop in the NEO harness (round 3 integration): the ``swm_pro_1x_practice`` build. Fakes only:
$0, no network, no paid call.

    PYTHONPATH=src <venv>/bin/python -m pytest -q experiments/p2/neo_ab/test_neo_ab_practice.py

* the toy dry run of ``swm_pro_1x_practice`` lifts a skill to ``admitted_L2`` with NATURAL practice-pool instances,
  where the same stream without practice (``swm_pro_1x``) does not; its test variants load and use the skills;
* ``practice_judged`` never counts: with natural pool episodes switched off and a maximally lenient practice judge,
  the practice build reaches exactly the L2 set of the build without practice;
* guards: the development guard, the ``test_dev`` exclusion, the stream-only outcome provider, and the single
  evaluator call site of ``neo_ab`` (``protocol_outcome.py``);
* existing builds: presets and build parsing unchanged; practice is off (the stub never runs).
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

from neo_ab import components as C  # noqa: E402
from neo_ab import harness as H  # noqa: E402
from neo_ab.common import read_jsonl  # noqa: E402
from neo_ab.protocol_outcome import StreamOutcomeBit  # noqa: E402

N_LEARN, N_TEST = 3, 2
BUILD = "swm_pro_1x_practice"


def _has_ab() -> bool:
    from swm2.envs.ab import AB_ROOT
    if str(AB_ROOT) not in sys.path:
        sys.path.insert(0, str(AB_ROOT))
    try:
        import automationbench.runner  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


needs_ab = pytest.mark.skipif(not _has_ab(), reason="automationbench is not importable in this venv")


def _learn(out: Path, build: str, *extra: str) -> dict:
    H.main(["learn", "--env", "toy", "--n-learn", str(N_LEARN), "--n-test", str(N_TEST), "--build", build,
            "--out", str(out), *extra])
    return json.loads((out / "builds" / build / "snapshot.json").read_text())


def _l2(man: dict) -> set[str]:
    return {r["record_id"] for r in man["skills"]["status"].get("admitted_skills", [])
            if r["status"] in ("admitted_L2", "trusted")}


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> dict:
    """Three toy learning runs on one partition: no practice, practice, practice without natural pool episodes."""
    root = tmp_path_factory.mktemp("neo_practice")
    out: dict = {"part": H.toy_partition(N_LEARN, N_TEST)}
    out["plain"] = _learn(root / "plain", "swm_pro_1x")
    out["practice"] = _learn(root / "practice", BUILD)
    out["practice_dir"] = root / "practice"
    mp = pytest.MonkeyPatch()
    try:
        mp.setitem(C.BUDGETS, "1x_practice", {**C.BUDGETS["1x_practice"], "practice_pool_episodes": 0})
        out["nopool"] = _learn(root / "nopool", BUILD)
    finally:
        mp.undo()
    out["nopool_dir"] = root / "nopool"
    return out


# ============================================================================================== presets
def test_existing_presets_and_builds_are_unchanged():
    base = {"l2_max_turns": 6, "l2_max_tool_calls": 12, "l2_max_writes": 6, "l2_max_tokens": 3000,
            "l1_max_calls": 2, "l1_max_tokens": 1200, "builder_tokens": 120_000, "practice_episodes": 0}
    for x in (1, 2, 4):
        want = {**base, "x": x, **{k: int(base[k] * x) for k in C.SCALED}}
        assert C.BUDGETS[f"{x}x"] == want
    for name in ("swm_pro_1x", "swm_flash_1x", "swm_pro_4x"):
        b = C.make_build(name)
        assert b.budget == name.split("_")[2] and C.BUDGETS[b.budget]["practice_episodes"] == 0
    assert C.make_build("notes_flash").as_dict() == {"name": "notes_flash", "kind": "notes", "builder": "ds-flash",
                                                     "stream_executor": "ds-flash", "budget": "1x"}
    assert H.DEFAULT_BUILDS == ("swm_pro_1x", "swm_flash_1x") and BUILD not in H.OPTIONAL_BUILDS
    # the practice build: the 1x learner, plus the loop's defaults and its own builder tokens
    p = C.make_build(BUILD)
    bp = C.BUDGETS[p.budget]
    assert (p.kind, p.builder, p.budget) == ("swm", "ds-pro", "1x_practice")
    assert {k: bp[k] for k in base if k != "practice_episodes"} == {k: base[k] for k in base if k != "practice_episodes"}
    assert (bp["practice_pool_episodes"], bp["practice_reattempts"], bp["practice_synthetic"]) == (4, 1, 2)
    assert bp["practice_episodes"] == 7 and bp["builder_tokens"] + bp["practice_builder_tokens"] == 240_000
    assert C.learn_config(p) == C.learn_config(C.make_build("swm_pro_1x"))
    for bad in ("swm_pro_1x_more", "swm_pro_2x_practice", "swm_pro_practice"):
        with pytest.raises(ValueError):
            C.make_build(bad)
    # analysis: practice is a factor of its own; existing variants keep their factors
    assert H.factors("swm_pro_1x:all") == {"builder": "pro", "budget": "1x", "preset": "all", "practice": "off"}
    assert H.factors(f"{BUILD}:all")["practice"] == "on" and H.factors("swm_pro_1x_x:all") is None


# ============================================================================================== toy dry run
def test_toy_practice_build_lifts_a_skill_to_L2_with_pool_instances(runs, tmp_path):
    part, man = runs["part"], runs["practice"]
    learn, pool = set(part["learn"]), set(part["practice_pool"])
    assert man["complete"] and man["budget"]["practice_episodes"] == 7
    rep = json.loads((runs["practice_dir"] / "builds" / BUILD / "practice" / "report.json").read_text())
    assert rep["evidence_log_ok"] and rep["builder_log_ok"] and rep["executor_log_ok"] and not rep["stopped"]
    assert rep["pool_run"] and set(rep["pool_run"]) <= pool
    lifted = [s for s in rep["skills"] if s["status"] == "admitted_L2" and set(s["l2_instances"]) & pool]
    assert lifted, rep["skills"]
    for s in lifted:      # its other instances: stream tasks and pool tasks the executor ran without a skill
        assert set(s["l2_instances"]) <= learn | set(rep["pool_run"]) and not s["practice_only"]
    # the same stream without practice does not have it at L2
    assert {s["record_id"] for s in lifted} - _l2(runs["plain"]) == {s["record_id"] for s in lifted}
    assert _l2(runs["plain"]) <= _l2(man)
    # the snapshot serves it; practice costs are booked; the loop's files are outside the snapshot
    assert {s["record_id"] for s in lifted} <= _l2(man)
    assert man["usage"]["learner_practice"]["calls"] > 0 and man["usage"]["practice_executor"]["calls"] > 0
    rows = read_jsonl(runs["practice_dir"] / "builds" / BUILD / "learn_log.jsonl")
    assert len(rows) == N_LEARN and all(r["practice"]["loop"] == "sw_port" for r in rows)
    assert all(r["practice"]["ran"] <= 7 for r in rows)
    assert not list((runs["practice_dir"] / "builds" / BUILD / "system").rglob("sw_evidence.jsonl"))
    # the plain build ran the stub only
    plain_rows = read_jsonl(runs["practice_dir"].parent / "plain" / "builds" / "swm_pro_1x" / "learn_log.jsonl")
    assert all(r["practice"] is None for r in plain_rows)
    assert not (runs["practice_dir"].parent / "plain" / "builds" / "swm_pro_1x" / "practice").exists()
    # test variants of the practice build load the frozen snapshot read-only and use the skills
    out = runs["practice_dir"]
    for v in ("all", "kn+skills"):
        H.main(["test", "--env", "toy", "--n-learn", str(N_LEARN), "--n-test", str(N_TEST), "--out", str(out),
                "--variant", f"{BUILD}:{v}"])
    trs = read_jsonl(out / "test" / "rows.jsonl")
    assert {r["variant"] for r in trs} == {f"{BUILD}:all", f"{BUILD}:kn+skills"}
    assert sum(r["skill_calls"] for r in trs) > 0
    runs_l = read_jsonl(out / "test" / "runs.jsonl")
    assert all(v["before"] and v["after"] for r in runs_l for v in r["snapshot_read_only"].values())


def test_practice_judged_never_counts_in_the_neo_build(runs):
    """No natural pool episodes, a judge that calls EVERY practice attempt a success: the practice build reaches
    exactly the L2 skills of the build without practice. Practice ran, on pool and stream instances alike."""
    part, man = runs["part"], runs["nopool"]
    bdir = runs["nopool_dir"] / "builds" / BUILD
    rep = json.loads((bdir / "practice" / "report.json").read_text())
    assert man["complete"] and rep["pool_run"] == [] and rep["practice_traces"] > 0
    ev = [json.loads(x) for x in (bdir / "practice" / "sw_evidence.jsonl").read_text().splitlines() if x.strip()]
    judged = [r for r in ev if r["evidence_class"] == "practice_judged"]
    assert judged and all(not r["counts_toward_L2"] for r in judged)
    assert any((r.get("judge") or {}).get("success") for r in judged)                  # the lenient judge said yes
    assert {r["instance"] for r in judged} & set(part["practice_pool"])                   # practice touched the pool
    assert _l2(man) == _l2(runs["plain"])
    learn = set(part["learn"])
    for s in rep["skills"]:
        assert set(s["l2_instances"]) <= learn, s                                          # stream instances only
    # with the natural pool, the same build lifts more (the previous test): the difference is natural evidence
    assert _l2(runs["practice"]) > _l2(man)


# ============================================================================================== guards
def test_practice_guards_dev_test_dev_and_stream_outcome(tmp_path):
    from swm2.core import SWMv2
    try:
        _guards(tmp_path)
    finally:
        SWMv2.close_all()


def _guards(tmp_path):
    from swm2.envs.ab import is_dev
    from swm2.skills.ab import ReservedTaskError
    part = H.toy_partition(N_LEARN, N_TEST)
    # test_dev in the pool: refused before any episode is run
    bad = {**part, "practice_pool": list(part["practice_pool"]) + [part["test_dev"][0]]}
    ctx = H.Ctx(env="toy", llm="fake", out=tmp_path / "bad", part=bad, date="x")
    with pytest.raises(ValueError, match="test partition"):
        H.run_learn(ctx, C.make_build(BUILD))
    assert not (tmp_path / "bad" / "builds" / BUILD / "learn_log.jsonl").exists()
    # a ref outside the development guard (toy: not a task of the dev env; or in the partition's exclude)
    for extra, p2 in (("toy-not-a-task", part), (part["practice_pool"][0],
                                                   {**part, "exclude": [part["practice_pool"][0]]})):
        bad2 = {**p2, "practice_pool": list(p2["practice_pool"]) + ([extra] if extra not in p2["practice_pool"]
                                                                    else [])}
        ctx = H.Ctx(env="toy", llm="fake", out=tmp_path / f"bad_{len(extra)}", part=bad2, date="x")
        with pytest.raises(ReservedTaskError):
            H.run_learn(ctx, C.make_build(BUILD))
    # AB: the guard is swm2.envs.ab.is_dev minus the partition's exclusions (no reserved name is named here)
    g = C.practice_guard("ab", None, {"exclude": ["x.excluded"]})
    for name in ("x.excluded", "not_a_domain.not_a_task_000"):
        assert not g(name)
    from swm2.envs.ab import dev_task_names
    some = dev_task_names()[:5]
    assert all(g(n) == is_dev(n) for n in some)
    # the outcome provider answers for stream refs only, and only with the bit

    class Dev:
        calls = 0

        def evaluate(self, ref, env, ep):
            Dev.calls += 1
            return type("F", (), {"success": 1, "score": 0.5})()
    so = StreamOutcomeBit(Dev(), ["s1", "s2"])
    assert so("s1", None, None) is True and Dev.calls == 1
    for ref in ("p1", "t1"):
        with pytest.raises(PermissionError):
            so(ref, None, None)
    assert Dev.calls == 1 and so.refused == ["p1", "t1"] and so.calls == 1


def test_single_evaluator_call_site_in_neo_ab():
    """``protocol_outcome.py`` is the only module of the harness that calls an evaluator, once, after the stream-ref
    check; learning code (``swm2.skills.sw_port``) never does."""
    hits = {f.name: f.read_text().count(".evaluate(") for f in sorted(HERE.glob("*.py"))
            if not f.name.startswith("test_")}
    assert {k: v for k, v in hits.items() if v} == {"protocol_outcome.py": 1}
    src = (HERE / "protocol_outcome.py").read_text()
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    body = ast.get_source_segment(src, fn) or ""
    assert body.index("not in self.stream") < body.index("raise PermissionError") < body.index(".evaluate(")
    assert "bool(" in body.split(".evaluate(", 1)[0].rsplit("\n", 1)[-1]                     # the bit only
    import swm2.skills.sw_port as swp
    for f in Path(swp.__file__).parent.glob("*.py"):
        assert ".evaluate(" not in f.read_text(), f.name


# ============================================================================================== AB (fakes)
@needs_ab
def test_ab_practice_pilot_dry_run(tmp_path, capsys):
    """The pilot partition with the full practice pool (``--pilot-pool``), two learning tasks, fakes: the loop runs
    on AB development tasks; every ref it touched is a development task; nothing touches test_dev."""
    from swm2.envs.ab import is_dev
    out = tmp_path / "ab"
    H.main(["learn", "--env", "ab", "--pilot", "--pilot-pool", "--n-learn", "2", "--n-test", "2", "--build", BUILD,
            "--out", str(out)])
    capsys.readouterr()
    bdir = out / "builds" / BUILD
    man = json.loads((bdir / "snapshot.json").read_text())
    assert man["complete"] and man["budget"]["practice_episodes"] == 7
    rep = json.loads((bdir / "practice" / "report.json").read_text())
    assert rep["evidence_log_ok"] and rep["builder_log_ok"] and rep["executor_log_ok"]
    ev = [json.loads(x) for x in (bdir / "practice" / "sw_evidence.jsonl").read_text().splitlines() if x.strip()]
    touched = {r.get("instance") for r in ev if r.get("instance")}
    assert touched and all(is_dev(r) for r in touched)
    from neo_ab import partition as P
    full = P.load(H.PARTITION)
    assert not touched & set(full["test_dev"])
    assert all(r["practice"]["loop"] == "sw_port" for r in read_jsonl(bdir / "learn_log.jsonl"))
