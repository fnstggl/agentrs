"""AppWorldEnv round trips in a real world (AppWorld venv only; LLM-free; no ground truth read by the test).

Run: PYTHONPATH=src /home/user/swm_ext/venvs/appworld_f2/bin/python -m pytest tests/swm2/appworld -q
"""
from __future__ import annotations

import json

import pytest

pytest.importorskip("appworld")

from swm2.appworld.env import AppWorldDev, AppWorldEnv, WorldProcess  # noqa: E402
from swm2.appworld.splits import AW_DATA, OUT_ROOT, SRC_ROOT, ReservedTaskError, dev_ids, is_dev  # noqa: E402

TID = dev_ids("dev")[0]


@pytest.fixture(scope="module")
def env():
    e = AppWorldEnv(TID)
    yield e
    e.close()


def _login(env: AppWorldEnv, app: str) -> str:
    ok, pw = env.execute("call_api", {"app": "supervisor", "api": "show_account_passwords", "args": {}})
    assert ok
    pw = {d["account_name"]: d["password"] for d in json.loads(pw)}
    user = env.info["supervisor"]["phone_number" if app == "phone" else "email"]
    ok, obs = env.execute("call_api", {"app": app, "api": "login", "args": {"username": user, "password": pw[app]}})
    assert ok, obs
    return json.loads(obs)["access_token"]


def test_tools_and_task(env):
    names = [s["function"]["name"] for s in env.tool_schemas()]
    assert names == ["list_apps", "list_apis", "show_api_doc", "call_api", "complete_task"]
    task = env.task()
    assert task.id == TID and task.instruction.startswith("Task: ") and "@" in task.context
    assert task.meta["system"].startswith("You are an autonomous agent")


def test_discovery_tools_mirror_api_docs(env):
    ok, apps = env.execute("list_apps", {})
    assert ok and {"spotify", "venmo", "supervisor"} <= {a["name"] for a in json.loads(apps)}
    ok, apis = env.execute("list_apis", {"app": "spotify"})
    assert ok and "login" in {a["name"] for a in json.loads(apis)}
    ok, doc = env.execute("show_api_doc", {"app": "spotify", "api": "login"})
    assert ok and json.loads(doc)["method"] == "POST"
    assert env.execute("list_apis", {}) == (False, "Error: give the app name (and the api name for show_api_doc).")


def test_call_api_ok_error_and_alias(env):
    ok, obs = env.execute("call_api", {"app": "spotify", "api": "login",
                                       "args": {"username": "nobody@example.com", "password": "x"}})
    assert not ok and obs.startswith("Error: Response status code is 401")
    tok = _login(env, "spotify")
    a = {"app": "spotify", "api": "show_song", "args": {"song_id": 1}}
    o1 = env.execute("call_api", a)
    o2 = env.execute("spotify.show_song", {"song_id": 1})
    assert o1 == o2 and o1[0] and json.loads(o1[1])["song_id"] == 1
    ok, obs = env.execute("call_api", {"app": "spotify", "api": "no_such_api", "args": {}})
    assert not ok and obs.startswith("Error:")
    ok, obs = env.execute("call_api", {"app": "spotify; import os", "api": "x", "args": {}})
    assert not ok and "plain names" in obs                                   # no code reaches the shell
    ok, obs = env.execute("call_api", {"app": "spotify", "api": "show_account", "args": {"access_token": tok}})
    assert ok and "email" in json.loads(obs)
    assert env.execute("run_python", {"code": "1"})[0] is False


def test_evaluate_is_scalar_and_report_goes_to_audit():
    path = OUT_ROOT / "audit" / "test_evaluations.jsonl"
    n0 = len(path.read_text().splitlines()) if path.exists() else 0
    dev = AppWorldDev([TID], audit_path=path)
    e, task = dev.make(TID)
    try:
        fb = dev.evaluate(TID, e)
    finally:
        e.close()
    assert set(fb.as_dict()) == {"success", "score", "text"} and fb.success is False and 0.0 <= fb.score < 1.0
    rows = path.read_text().splitlines()
    assert len(rows) == n0 + 1
    row = json.loads(rows[-1])
    assert row["task_id"] == TID and {"passes", "failures"} <= set(row["report"])   # full report: audit file only
    assert SRC_ROOT.parent not in path.resolve().parents


def test_reserved_ids_refused_before_any_load():
    reserved = (AW_DATA / "datasets" / "test_challenge.txt").read_text().split()[0]
    assert not is_dev(reserved)
    with pytest.raises(ReservedTaskError):
        AppWorldEnv(reserved)                                   # refused in this process, before a world exists
    wp = WorldProcess()                                         # and refused again inside the world process
    try:
        with pytest.raises(ReservedTaskError):
            wp.request("open", task_id=reserved, experiment="swm2_reserved_probe")
        assert wp.request("loads")["loads"] == []               # nothing of the reserved task was loaded
    finally:
        wp.close()


def test_world_loads_only_development_ids(env):
    loads = env.loads()
    assert loads and all(is_dev(x["task_id"]) for x in loads)


def test_reset_gives_a_pristine_world():
    e = AppWorldEnv(TID)
    try:
        tok = _login(e, "simple_note")
        ok, obs = e.execute("call_api", {"app": "simple_note", "api": "create_note",
                                         "args": {"title": "swm probe", "content": "x", "access_token": tok}})
        assert ok
        nid = json.loads(obs)["note_id"]
        assert e.execute("simple_note.show_note", {"note_id": nid, "access_token": tok})[0]
        e.reset()
        tok2 = _login(e, "simple_note")
        assert tok2 == tok                                       # frozen clock: same token in a fresh world
        assert not e.execute("simple_note.show_note", {"note_id": nid, "access_token": tok2})[0]
    finally:
        e.close()
