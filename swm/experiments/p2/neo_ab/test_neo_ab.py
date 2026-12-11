"""NEO AB harness (round 3): partition, guards, pre-registration checks, the shared baseline cache, the software map
switch, dry runs end to end, the cost model and the launcher. Fakes only: $0, no network, no paid call.

    PYTHONPATH=src <venv>/bin/python -m pytest -q experiments/p2/neo_ab/test_neo_ab.py

Runs in the swm venv and in the AutomationBench venv; tests that need the ``automationbench`` package skip without it.
"""
from __future__ import annotations

import ast
import collections
import dataclasses
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
P2 = HERE.parent
TRACK = P2.parents[1]
if str(P2) not in sys.path:
    sys.path.insert(0, str(P2))

from neo_ab import baseline as B  # noqa: E402
from neo_ab import components as C  # noqa: E402
from neo_ab import guards as G  # noqa: E402
from neo_ab import harness as H  # noqa: E402
from neo_ab import partition as P  # noqa: E402
from neo_ab.common import PARTITION, domain_of, r2, read_jsonl  # noqa: E402

from swm2.envs.ab import AB_UNSATISFIABLE_DEV_TASKS, dev_task_names, is_dev  # noqa: E402

UTC = dt.timezone.utc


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


@pytest.fixture(scope="module")
def part() -> dict:
    return P.load(PARTITION)


# ============================================================================================== partition
def test_partition_hash_counts_and_disjoint(part):
    assert part["sha256"] == "6498ad8fb0a1e2d92d03c4c372d1ab8cc1afb08728b50c9ca7defa9fcdcfc83b"
    assert P.check(part, all_names=dev_task_names(), is_dev=is_dev) == []
    assert (len(part["learn"]), len(part["test_dev"]), len(part["practice_pool"]), len(part["exclude"])) \
        == (100, 100, 240, 4)
    assert sorted(part["exclude"]) == sorted(AB_UNSATISFIABLE_DEV_TASKS)
    assert collections.Counter(map(domain_of, part["learn"])) == collections.Counter(map(domain_of,
                                                                                         part["test_dev"]))


def test_partition_tamper_is_refused(part, tmp_path):
    bad = dict(part, test_dev=list(part["test_dev"][1:]) + [part["practice_pool"][0]])
    f = tmp_path / "p.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        P.load(f)
    assert "sha256 does not match the partition content" in P.check(bad)


def test_partition_rebuilds_from_apps_and_seed(part):
    doc = json.loads((HERE / "dev_apps.json").read_text())
    rebuilt = P.make_ab_partition(doc["apps"], seed=part["seed"])
    assert rebuilt["sha256"] == part["sha256"]


def test_round2_probe_set_matches_round2_code_and_overlap_recorded(part):
    s = types.SimpleNamespace(env="ab", seed=0)
    a, b = r2.SIZES["a_probes"]
    assert P.round2_plain_probe_set() == r2.task_list(s, "sales")[a:b]
    ov = part["round2_plain_overlap"]
    assert ov["in_test_dev"] == len(set(part["test_dev"]) & set(P.round2_plain_probe_set())) == 19
    assert sorted(ov["tasks"]) == sorted(set(part["test_dev"]) & set(P.round2_plain_probe_set()))


def test_quotas_largest_remainder():
    q = P.quotas(10, {"a": 5, "b": 3, "c": 2})
    assert q == {"a": 5, "b": 3, "c": 2}
    q = P.quotas(7, {"a": 50, "b": 30, "c": 20})
    assert sum(q.values()) == 7 and q == {"a": 4, "b": 2, "c": 1}
    assert P.quotas(0, {"a": 3}) == {"a": 0}


def test_tiny_and_pilot_partitions(part):
    t = P.tiny(part, 10, 10)
    assert t["parent_sha256"] == part["sha256"] and set(t["test_dev"]) <= set(part["test_dev"])
    assert t["learn"] == part["learn"][:10] and len({domain_of(x) for x in t["test_dev"]}) >= 4
    p = P.pilot(part)
    assert p["sha256"] == "eca9a02c2723f934043e676bc453f627b90fc5da0915bba7736226ddc6b883d2"
    assert p["learn"] == part["learn"][:10] and len(p["test_dev"]) == 10
    assert set(p["test_dev"]) <= set(part["round2_plain_overlap"]["tasks"]) <= set(part["test_dev"])


# ============================================================================================== guards
@pytest.mark.parametrize("when,peak", [
    ("2026-12-10T02:00", True), ("2026-12-10T04:30", False), ("2026-12-10T07:59", True),
    ("2026-12-10T10:00", False), ("2026-12-10T00:59", False), ("2026-12-12T02:00", False),  # Saturday
    ("2026-12-14T09:30", True)])
def test_peak_windows(when, peak):
    t = dt.datetime.fromisoformat(when).replace(tzinfo=UTC)
    assert G.is_peak(t) is peak
    if peak:
        with pytest.raises(G.GuardRefused):
            G.require_off_peak(t)


class _Echo:
    alias = "ds-flash"

    def __init__(self):
        self.n = 0

    def chat(self, messages, **kw):
        from swm.llm import ChatResult, Usage
        self.n += 1
        return ChatResult(text="ok", reasoning="", usage=Usage(prompt_tokens=100, completion_tokens=50), raw={})


def test_guard_trips_on_run_cap_total_cap_and_peak():
    from swm.llm import BudgetExceeded
    off = lambda: dt.datetime(2026, 12, 10, 12, tzinfo=UTC)  # noqa: E731
    spend = {"x": 0.0}
    g = G.Guard(_Echo(), "p2neo_live_t", 0.05, 25.0, spend=lambda rid: spend["x"], total=lambda: 0.0, now=off)
    g.chat([])
    spend["x"] = 0.05
    with pytest.raises(BudgetExceeded):
        g.chat([])
    assert "run cap" in g.tripped and g.llm.n == 1
    g2 = G.Guard(_Echo(), "r", 1.0, 25.0, spend=lambda rid: 0.0, total=lambda: 25.0, now=off)
    with pytest.raises(BudgetExceeded):
        g2.chat([])
    assert "total cap" in g2.tripped
    g3 = G.Guard(_Echo(), "r", 1.0, 25.0, spend=lambda rid: 0.0, total=lambda: 0.0,
                 now=lambda: dt.datetime(2026, 12, 10, 7, tzinfo=UTC))
    with pytest.raises(BudgetExceeded):
        g3.chat([])
    assert "peak" in g3.tripped and g3.llm.n == 0


def test_task_token_budget():
    from swm.llm import BudgetExceeded
    b = G.TaskTokenBudget(_Echo(), 300)
    b.chat([])
    b.chat([])
    with pytest.raises(BudgetExceeded):
        b.chat([])
    assert (b.used, b.refused) == (300, 1)
    b.reset()
    b.chat([])
    assert b.used == 150


def test_live_wrappers_keep_the_client_visible(monkeypatch, tmp_path):
    """The skills call log classifies calls by the innermost model (llmlog.base_llm): our wrappers must not hide
    the live client (round-3 resynth deviation 6)."""
    from swm.llm import MODEL_ALIASES, PROVIDERS, LLMClient
    from swm2.skills.llmlog import origin_of
    monkeypatch.setenv(PROVIDERS[MODEL_ALIASES["ds-flash"][0]]["key_env"], "dummy-not-used")
    client = LLMClient("ds-flash", run_id="p2neo_test_origin", ledger=tmp_path / "ledger.jsonl")
    chain = G.TaskTokenBudget(G.Guard(client, "p2neo_test_origin", 0.01, 0.01), 1000)
    assert origin_of(chain) == "live"
    assert origin_of(H._SharedBudget(G.Guard(client, "r", 0.01, 0.01), chain)) == "live"
    assert origin_of(C.PricedFake(_Echo(), "ds-flash")) == "fake"
    assert not (tmp_path / "ledger.jsonl").exists()  # nothing was called


def test_ledger_is_pinned():
    assert G.require_pinned_ledger().name == "cost_ledger.jsonl"


# ============================================================================================== PREREG
def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
                        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"})


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_require_prereg_and_heldout_guard(tmp_path):
    """A throwaway git repository in tmp (never the project repository)."""
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    f = repo / "PREREG.md"
    psha = "ab" * 32
    with pytest.raises(G.GuardRefused):
        G.require_prereg(None, None)
    with pytest.raises(G.GuardRefused, match="does not exist"):
        G.require_prereg(f, "0" * 64)
    f.write_text(f"draft\npartition {psha}\n{G.HELDOUT_MARKER}\n")
    with pytest.raises(G.GuardRefused, match="not committed"):
        G.require_prereg(f, _sha(f), partition_sha256=psha)
    _git(repo, "add", "PREREG.md")
    _git(repo, "commit", "-q", "-m", "prereg")
    rec = G.require_prereg(f, _sha(f), partition_sha256=psha)
    assert rec["committed"] and rec["partition_sha256"] == psha
    with pytest.raises(G.GuardRefused, match="hashes to"):
        G.require_prereg(f, "0" * 64, partition_sha256=psha)
    with pytest.raises(G.GuardRefused, match="does not name the partition"):
        G.require_prereg(f, _sha(f), partition_sha256="cd" * 32)
    with pytest.raises(G.GuardRefused, match="not part of round 3"):  # every check passes, and it still stops
        G.heldout_guard(f, _sha(f), psha)
    f.write_text(f.read_text() + "edited after commit\n")
    with pytest.raises(G.GuardRefused, match="differs from its committed version"):
        G.require_prereg(f, _sha(f), partition_sha256=psha)
    d = repo / "DRAFT.md"
    d.write_text(f"# PREREG (DRAFT)\npartition {psha}\nChosen: __________ **[LEAD]**\n")
    _git(repo, "add", "DRAFT.md")
    _git(repo, "commit", "-q", "-m", "draft")
    with pytest.raises(G.GuardRefused, match="still a draft"):
        G.require_prereg(d, _sha(d), partition_sha256=psha)
    g = repo / "NOMARK.md"
    g.write_text(f"partition {psha}\n")
    _git(repo, "add", "NOMARK.md")
    _git(repo, "commit", "-q", "-m", "m")
    with pytest.raises(G.GuardRefused, match="lacks the line"):
        G.heldout_guard(g, _sha(g), psha)


def test_draft_prereg_names_partitions_and_has_no_heldout_marker(part):
    text = (HERE / "PREREG_neo_ab_dev.md").read_text()
    assert part["sha256"] in text and P.pilot(part)["sha256"] in text
    assert G.HELDOUT_MARKER not in text


def test_live_commands_refuse_without_prereg(tmp_path):
    for cmd in ("learn", "baseline", "test"):
        with pytest.raises(SystemExit) as e:
            H.main([cmd, "--env", "toy", "--llm", "live", "--out", str(tmp_path / cmd)])
        assert "refused" in str(e.value)
    with pytest.raises(SystemExit, match="refused"):
        H.main(["heldout"])


# ============================================================================================== components
def test_variants_and_test_config():
    assert C.parse_variant("swm_pro_1x:kn+map") == ("swm_pro_1x", "kn+map", ("knowledge", "procedures", "wm", "map"))
    assert C.parse_variant("swm_pro_1x:all")[2] == ("knowledge", "procedures", "wm", "map", "skills")
    with pytest.raises(ValueError):
        C.parse_variant("swm_pro_1x:bogus")
    stored = C.learn_config(C.make_build("swm_pro_1x"))
    assert stored.map_learn and stored.map_plugin and not stored.map_l3
    assert C.learn_config(C.make_build("swm_pro_1x"), map_l3=True, live=True).map_l3_live
    for label, card in (("kn", False), ("kn+map", True), ("kn+skills", False), ("all", True)):
        cfg = C.test_config(stored, C.VARIANTS[label])
        assert (cfg.l1, cfg.l2, cfg.l3_every, cfg.map_learn, cfg.map_l3) == (False, False, 0, False, False)
        assert cfg.map_plugin is card and cfg.use_knowledge_plugin
    assert C.BUDGETS["4x"]["builder_tokens"] == 4 * C.BUDGETS["1x"]["builder_tokens"]
    assert C.make_build("swm_flash_4x").budget == "4x" and C.make_build("notes_flash").kind == "notes"
    assert C.make_build("swm_pro_1x", stream_executor="ds-flash").stream_executor == "ds-flash"


def test_plain_config_has_round2_protocol_hash(monkeypatch):
    """round2.plain_config as round2_launch.sh runs it (``--write-policy enforce``, AB protocol)."""
    ours = H.none_prec(H.Ctx(env="ab", llm="fake", out=Path("/nonexistent"), part={}, date="x"))
    monkeypatch.setattr(r2.acc, "ARGS", types.SimpleNamespace(write_policy="enforce", max_turns=None,
                                                             max_actions=None))
    theirs_cfg = r2.plain_config(types.SimpleNamespace(env="ab", seed=0))
    from swm2.envs.ab import ABDev
    theirs = B.protocol_record(dataclasses.asdict(theirs_cfg), theirs_cfg.protocol(ABDev), env=ABDev.name,
                               obs_limit=ABDev.obs_limit)
    assert B.protocol_hash(ours) == B.protocol_hash(theirs) \
        == "19fa49dc977ec7c65fa1743f686bb559c21c9a13cc1cf346f13a688f9a9c2d8b"
    assert dataclasses.asdict(theirs_cfg) == dataclasses.asdict(C.plain_config())


# ============================================================================================== baseline cache
def _prec():
    return H.none_prec(H.Ctx(env="ab", llm="fake", out=Path("/nonexistent"), part={}, date="x"))


def _row(c, ref, **kw):
    return {"ref": ref, "success": True, "protocol_hash": c.phash, "executor": c.executor, "llm": c.mode, **kw}


def test_baseline_cache_refuses_rerun_and_logs_forced_reason(tmp_path, part):
    ex = B.executor_id("ds-flash")
    c = B.BaselineCache(tmp_path, _prec(), ex, "fake")
    refs = list(part["test_dev"][:3])
    assert c.plan(refs) == refs
    for r in refs[:2]:
        c.add(_row(c, r))
    assert c.plan(refs) == refs[2:]  # only the missing task
    c.add(_row(c, refs[2]))
    with pytest.raises(SystemExit, match="refused"):
        c.plan(refs)
    with pytest.raises(SystemExit, match="needs --reason"):
        c.plan(refs, force=True, reason=" ")
    assert c.plan(refs, force=True, reason="variance check said 2 reps") == refs
    log = read_jsonl(c.dir / "log.jsonl")
    assert [e["event"] for e in log] == ["refused_rerun", "forced_rerun"]
    assert log[1]["reason"] == "variance check said 2 reps"
    res = c.result(part["sha256"], "test_dev", refs)
    assert res["covered"] == 3 and res["protocol_hash"] == c.phash
    with pytest.raises(ValueError):
        c.add({**_row(c, refs[0]), "llm": "live"})  # a fake cache never takes live rows
    live = B.BaselineCache(tmp_path, _prec(), ex, "live")
    assert live.dir != c.dir and live.rows() == []
    with pytest.raises(ValueError):
        B.BaselineCache(tmp_path, _prec(), B.executor_id("ds-pro"), "fake").add(_row(c, refs[0]))


def test_baseline_cache_refuses_other_executor_code(tmp_path):
    ex = B.executor_id("ds-flash")
    B.BaselineCache(tmp_path, _prec(), ex, "fake")
    other = tmp_path / "other_snapshot"
    for rel in B.EXECUTOR_PATH:
        (other / rel).parent.mkdir(parents=True, exist_ok=True)
        (other / rel).write_text("# different code\n")
    with pytest.raises(SystemExit, match="other executor-path code"):
        B.BaselineCache(tmp_path, _prec(), ex, "fake", code_root=other)
    c = B.BaselineCache(tmp_path, _prec(), ex, "fake", code_root=other, allow_code_diff="same loop, comments only")
    assert read_jsonl(c.dir / "log.jsonl")[-1]["event"] == "code_diff_allowed"


def _episode(ref, *, cfg=None, success=True, stopped="final", ep="ep0001"):
    cfg = cfg if cfg is not None else dataclasses.asdict(C.plain_config())
    return {"episode": ep, "ref": ref, "config": cfg, "stopped": stopped,
            "protocol": {"max_turns": 50, "max_actions": 0, "execute_final_turn": False, "show_budget": True},
            "feedback": {"success": success, "score": float(success)}, "tool_calls": [{"turn": 0}, {"turn": 3}],
            "transitions": [{}, {}], "usage_delta": {"executor": {"cost_usd": 0.01, "calls": 4}}}


def _bundle(root, eps, llm="fake"):
    root.mkdir(parents=True)
    (root / "summary.json").write_text(json.dumps({"llm": llm, "live": {"model": "ds-flash (thinking off)"}}))
    for unit, items in eps.items():
        d = root / unit / "episodes"
        d.mkdir(parents=True)
        for i, e in enumerate(items):
            (d / f"ep{i:04d}.json").write_text(json.dumps({**e, "episode": f"ep{i:04d}"}))
    return root


def test_import_round2_checks_each_episode(tmp_path, part):
    refs = sorted(part["round2_plain_overlap"]["tasks"])[:3]
    knowledge_on = dict(dataclasses.asdict(C.plain_config()), use_knowledge_plugin=True)
    b = _bundle(tmp_path / "A", {
        "probe_plain_r0": [_episode(refs[0]), _episode(refs[1], success=False), _episode(refs[2], stopped="error")],
        "probe_plain_r1": [_episode(refs[0]), _episode(refs[1], cfg=knowledge_on), _episode("toy.task-1")]})
    c = B.BaselineCache(tmp_path / "cache", _prec(), B.executor_id("ds-flash"), "fake")
    out = B.import_round2(c, b, snapshot=TRACK)
    assert out["added"] == 3 and out["code"]["differs"] == []
    assert out["skipped"] == {"protocol": 1, "duplicate": 0, "not_dev": 1, "episode_error": 1}
    assert {r["source"] for r in c.rows()} == {"round2_plain"} and c.reps()[refs[0]] == 2
    assert B.import_round2(c, b)["skipped"]["duplicate"] == 3
    live = B.BaselineCache(tmp_path / "cache", _prec(), B.executor_id("ds-flash"), "live")
    with pytest.raises(SystemExit, match="refused"):
        B.import_round2(live, b)
    assert B.turns_of({"tool_calls": [{"turn": 0}, {"turn": 3}], "stopped": "final"}) == 5
    assert B.turns_of({"tool_calls": [{"turn": 49}], "stopped": "max_turns", "protocol": {"max_turns": 50}}) == 50


def test_variance_check_decides_reps(tmp_path, part):
    refs = sorted(part["round2_plain_overlap"]["tasks"])[:4]
    eps = {f"probe_plain_r{k}": [_episode(r, success=(r in refs[:2] and k == 1) or r == refs[3]) for r in refs]
           for k in range(3)}
    b = _bundle(tmp_path / "A", eps)
    ctx = H.Ctx(env="ab", llm="fake", out=tmp_path / "out", part=part, date="x")
    vc = H.variance_check(ctx, b, 0.30)
    assert (vc["tasks_with_2plus_reps"], vc["discordant_tasks"], vc["decision_reps"]) == (4, 2, 2)
    live = dataclasses.replace(ctx, llm="live")
    with pytest.raises(SystemExit, match="variance check"):
        H.check_reps(live, 1)
    assert H.check_reps(live, 2)["decision_reps"] == 2
    assert H.check_reps(live, 1, primary_involved=False)["decision_reps"] == 2  # other variants: 1 repetition
    with pytest.raises(SystemExit, match="non-primary"):
        H.check_reps(live, 2, primary_involved=False)
    assert "refs" not in json.dumps(vc) and refs[0] not in (ctx.out / "variance_check.json").read_text()


def test_parse_shard():
    assert H.parse_shard("0/1") == (0, 1) and H.parse_shard("2/3") == (2, 3)
    for bad in ("3/3", "-1/2", "1/0"):
        with pytest.raises(SystemExit):
            H.parse_shard(bad)


def test_run_units_never_keeps_errored_episodes(tmp_path, monkeypatch):
    ctx = H.Ctx(env="toy", llm="fake", out=tmp_path, part=H.toy_partition(4, 4), date="x")
    calls = {"n": 0}

    def fake_unit(ctx_, u, dev, work, st, run_id):
        calls["n"] += 1
        if u["ref"].endswith("raise"):
            raise RuntimeError("boom")
        return {"ref": u["ref"], "stopped": "error" if u["ref"].endswith("err") else "final"}
    monkeypatch.setattr(H, "run_unit", fake_unit)
    kept = []
    units = [{"id": "v", "executor": "ds-flash", "rep": 0, "ref": r} for r in ("a", "b-err", "c-raise", "d")]
    out = H.run_units(ctx, units, sink=kept.append, kind="test", name="t")
    assert [r["ref"] for r in kept] == ["a", "d"] and out["errors"] == 2 and not out["stopped_for_errors"]
    errs = read_jsonl(tmp_path / "test" / "errors.jsonl")
    assert {e["ref"] for e in errs} == {"b-err", "c-raise"}
    many = [{"id": "v", "executor": "ds-flash", "rep": 0, "ref": f"t{i}" + ("-err" if i % 4 == 0 else "")}
            for i in range(30)]
    calls["n"] = 0
    out = H.run_units(ctx, many, sink=kept.append, kind="test", name="t2")
    assert out["stopped_for_errors"] and calls["n"] == 10  # 3 of 10 errored > 10%: stop


# ============================================================================================== dry runs
def test_toy_dryrun_end_to_end(tmp_path, capsys):
    out = tmp_path / "toy"
    H.main(["dryrun", "--env", "toy", "--n-learn", "6", "--n-test", "3", "--out", str(out)])
    capsys.readouterr()
    rep = (out / "report.md").read_text()
    assert "mechanics only, not evidence" in rep and "Primary:" in rep
    rows = read_jsonl(out / "test" / "rows.jsonl")
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["variant"], r["executor"])].append(r)
    expected = {(v.split("@")[-1], "ds-pro" if v.startswith("ds-pro@") else "ds-flash")
                for v in H.DEFAULT_VARIANTS + H.OPTIONAL_VARIANTS}
    assert expected <= set(by)
    assert all(len(v) == 3 for v in by.values())
    # skills: used where on, hidden where off; map card: served where on, absent where off
    assert sum(r["skill_calls"] for r in by[("swm_pro_1x:all", "ds-flash")]) > 0
    assert all(r["skill_calls"] == 0 and r["skill_entries_hidden"] > 0 for r in by[("swm_pro_1x:kn", "ds-flash")])
    for label in ("kn+map", "all"):
        assert all((r["map_card_tokens"] or 0) > 0 for r in by[(f"swm_pro_1x:{label}", "ds-flash")])
    for label in ("kn", "kn+skills"):
        assert all(not r["map_card_tokens"] for r in by[(f"swm_pro_1x:{label}", "ds-flash")])
    runs = read_jsonl(out / "test" / "runs.jsonl")
    assert all(v["before"] and v["after"] for r in runs for v in r["snapshot_read_only"].values())
    man = json.loads((out / "builds" / "swm_pro_1x" / "snapshot.json").read_text())
    assert man["complete"] and man["map"]["head"] and man["map"]["services"]
    assert man["config"]["map_learn"] and not man["config"]["map_l3"]
    logs = [e["event"] for p in (out / "baseline_cache").glob("*/log.jsonl") for e in read_jsonl(p)]
    assert "refused_rerun" in logs
    s = json.loads((out / "summary.json").read_text())
    assert s["primary"]["result"] is not None and "builder" in {c["factor"] for c in s["contrasts"].values()}
    assert not any(v["incomplete"] for v in s["variants"].values())
    tp = H.toy_partition(6, 3)
    wider = H.Ctx(env="toy", llm="fake", out=out, part={**tp, "test_dev": list(tp["test_dev"]) + ["toy-extra"]},
                  date="x")
    a = H.analyze(wider)  # 3 of 4 tasks covered < 95%: every arm and contrast is flagged
    assert all(v["incomplete"] for v in a["variants"].values()) and all(c["incomplete"]
                                                                       for c in a["contrasts"].values())
    assert "(incomplete)" in H.report_md(a)

    # sharded second repetition: two processes' worth of units, no duplicates, nothing missing
    for k in (0, 1):
        H.main(["test", "--env", "toy", "--n-learn", "6", "--n-test", "3", "--out", str(out), "--reps", "2",
                "--variant", "swm_pro_1x:kn+map", "--shard", f"{k}/2"])
    rows2 = [r for r in read_jsonl(out / "test" / "rows.jsonl") if r["variant"] == "swm_pro_1x:kn+map"]
    keys = [(r["ref"], r["rep"]) for r in rows2]
    assert len(keys) == len(set(keys)) == 6
    # a build that stopped early, or that was learned on another partition, is not tested
    sj = out / "builds" / "swm_pro_1x" / "snapshot.json"
    sj.write_text(json.dumps({**man, "complete": False}))
    with pytest.raises(SystemExit, match="allow-incomplete"):
        H.main(["test", "--env", "toy", "--n-learn", "6", "--n-test", "3", "--out", str(out), "--reps", "3",
                "--variant", "swm_pro_1x:kn"])
    sj.write_text(json.dumps({**man, "partition_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="learned on partition"):
        H.main(["test", "--env", "toy", "--n-learn", "6", "--n-test", "3", "--out", str(out),
                "--variant", "swm_pro_1x:kn"])
    with pytest.raises(SystemExit, match="runs once through `baseline`"):
        H.main(["test", "--env", "toy", "--n-learn", "6", "--n-test", "3", "--out", str(out), "--variant", "none"])


@needs_ab
def test_ab_dryrun_end_to_end_pilot_partition(tmp_path, capsys):
    out = tmp_path / "ab"
    H.main(["dryrun", "--env", "ab", "--pilot", "--n-learn", "2", "--n-test", "2", "--no-optional", "--out",
            str(out)])
    capsys.readouterr()
    rows = read_jsonl(out / "test" / "rows.jsonl")
    assert {r["variant"] for r in rows} == set(H.DEFAULT_VARIANTS)
    assert all(is_dev(r["ref"]) for r in rows)
    man = json.loads((out / "builds" / "swm_flash_1x" / "snapshot.json").read_text())
    assert man["map"]["head"] and man["partition_sha256"] != P.load(PARTITION)["sha256"]


@needs_ab
def test_round2_fake_bundle_imports_with_same_protocol(tmp_path):
    """Round 2's own driver (fake, $0) writes a plain-arm bundle; every episode imports under our protocol hash."""
    r2out = tmp_path / "r2"
    env = {**os.environ, "PYTHONPATH": str(TRACK / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, str(P2 / "round2.py"), "A", "--env", "ab", "--llm", "fake", "--size",
                    "a_stream=0:1", "--size", "a_probes=52:54", "--reps", "2", "--out", str(r2out)],
                   check=True, capture_output=True, env=env, timeout=900, cwd=str(tmp_path))
    bundle = next(r2out.rglob("summary.json")).parent
    c = B.BaselineCache(tmp_path / "cache", _prec(), B.executor_id("ds-flash"), "fake")
    out = B.import_round2(c, bundle, snapshot=TRACK)
    assert out["added"] == 4 and out["skipped"]["protocol"] == 0


# ============================================================================================== learning isolation
def test_no_grader_or_hidden_state_in_neo_code():
    """Learning and harness code never imports a grader, AB domain sources or assertion code; the only
    automationbench import is the app-signature helper in partition.compute_dev_apps."""
    ab_imports = []
    for f in sorted(HERE.glob("*.py")):
        if f.name.startswith("test_"):
            continue
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                mods = [node.module or ""]
            for m in mods:
                low = m.lower()
                assert not any(w in low for w in ("grader", "grade", "assertion", "domains", "hidden")), (f.name, m)
                if low.startswith("automationbench"):
                    ab_imports.append((f.name, m))
    assert ab_imports == [("partition.py", "automationbench.runner")]
    src = (HERE / "components.py").read_text() + (HERE / "harness.py").read_text()
    assert ".evaluate(" not in src and "assertions" not in src


# ============================================================================================== cost model
def test_cost_model_scenarios_are_ordered():
    from neo_ab import cost_model as CM
    m = CM.build_model()
    for mdl in ("ds-flash", "ds-pro"):
        e = m["executor"][mdl]
        assert e["low"]["usd"] <= e["central"]["usd"] <= e["high"]["usd"]
    for x in (1, 4):
        b = [m["builder"]("ds-pro", x, s)["usd"] for s in CM.SCEN]
        assert b == sorted(b)
    pilot = CM.plan(m, n_learn=10, n_test=10, reps=1, builds=["swm_pro_1x", "swm_flash_1x"],
                    variants=CM.PILOT_TEST, overlap=10)
    t = pilot["total"]
    assert t["low"] <= t["central"] <= t["high"] < 2.5
    assert pilot["items"][2]["central"] == 0.0  # the pilot's baseline comes from round 2
    card = 52 * m["map_card"]("ds-flash", "central")
    assert 0.003 < card < 0.02  # about $0.01 per A-sized run


# ============================================================================================== launcher
def _reseal(sn: Path) -> None:
    cmd = ("find src experiments tests archaeology -type f -not -path '*/__pycache__/*' 2>/dev/null | LC_ALL=C sort "
           "| xargs sha256sum | sha256sum | cut -d' ' -f1")
    h = subprocess.run(["bash", "-c", cmd], cwd=sn, capture_output=True, text=True, check=True).stdout.strip()
    (sn / "SNAPSHOT.txt").write_text(f"files_sha256 {h}\n")


def _snapshot(root: Path) -> Path:
    sn = root / "snap"
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(TRACK / "src", sn / "src", ignore=ign)
    shutil.copytree(P2, sn / "experiments" / "p2", ignore=ign)
    shutil.copytree(TRACK / "archaeology" / "raw" / "P2_env", sn / "archaeology" / "raw" / "P2_env", ignore=ign)
    _reseal(sn)
    return sn


def _launch(sn, sha, cmd, *args, repo, out):
    env = {**os.environ, "NEO_REPO": str(repo), "NEO_LLM": "fake", "NEO_OUT": str(out), "NEO_PY": sys.executable}
    return subprocess.run(["bash", str(HERE / "launch_neo_ab.sh"), str(sn), sha, cmd, "0.01", *args],
                          capture_output=True, text=True, env=env, timeout=300)


def test_launcher_refuses_and_runs(tmp_path):
    out = tmp_path / "out"
    r = subprocess.run(["bash", str(HERE / "launch_neo_ab.sh")], capture_output=True, text=True)
    assert r.returncode == 2 and "usage" in r.stderr
    sn = _snapshot(tmp_path)
    repo = tmp_path / "repo"
    rel = Path("swm/experiments/p2/neo_ab/PREREG_neo_ab_dev.md")
    (repo / rel).parent.mkdir(parents=True)
    _git(repo, "init", "-q")
    prereg = repo / rel
    draft = (sn / "experiments/p2/neo_ab/PREREG_neo_ab_dev.md").read_text()
    if "(DRAFT)" not in draft:  # the committed PREREG is final since 2443057: re-mark it as a draft for this check
        draft = draft.replace("# Pre-registration:", "# Pre-registration (DRAFT):", 1)
        (sn / "experiments/p2/neo_ab/PREREG_neo_ab_dev.md").write_text(draft)
        _reseal(sn)
    prereg.write_text(draft)
    _git(repo, "add", str(rel))
    _git(repo, "commit", "-q", "-m", "draft")
    r = _launch(sn, _sha(prereg), "plan", repo=repo, out=out)
    assert r.returncode == 2 and "still a draft" in r.stderr  # the draft itself never launches
    final = draft.replace("[LEAD", "[decided").replace("__________", "decided").replace("(DRAFT)", "(final)")
    (sn / "experiments/p2/neo_ab/PREREG_neo_ab_dev.md").write_text(final)  # the lead's final text, frozen
    _reseal(sn)
    prereg.write_text(final)
    sha = _sha(prereg)
    r = _launch(sn, sha, "plan", repo=repo, out=out)
    assert r.returncode == 2 and "hashes to" in r.stderr  # not committed yet: HEAD holds the draft
    _git(repo, "add", str(rel))
    _git(repo, "commit", "-q", "-m", "prereg")
    r = _launch(sn, "0" * 64, "plan", repo=repo, out=out)
    assert r.returncode == 2 and "hashes to" in r.stderr
    r = _launch(sn, sha, "dryrun", repo=repo, out=out)
    assert r.returncode == 2 and "unknown command" in r.stderr
    r = _launch(sn, sha, "plan", repo=repo, out=out)
    assert r.returncode == 0, r.stderr + (out / "logs" / "launch.log").read_text()
    logs = sorted((out / "logs").glob("plan_*.log"))
    assert logs and P.load(PARTITION)["sha256"] in logs[-1].read_text()
    prereg.write_text(prereg.read_text() + "\nedited\n")
    r = _launch(sn, sha, "plan", repo=repo, out=out)
    assert r.returncode == 2 and "hashes to" in r.stderr
    prereg.write_text(final)
    (sn / "src" / "swm2" / "__init__.py").write_text("# tampered\n")
    r = _launch(sn, sha, "plan", repo=repo, out=out)
    assert r.returncode == 2 and "snapshot files changed" in r.stderr
    launch_log = (out / "logs" / "launch.log").read_text()
    assert launch_log.count("refused") == 6 and "start plan" in launch_log
