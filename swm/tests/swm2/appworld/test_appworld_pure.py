"""AppWorld adapter: pure-Python parts (run under the swm venv too; no world process, no ground truth).

Reads the AppWorld API docs and split id files from /home/user/swm_ext at run time; nothing AppWorld-derived is
stored in this file.

Run: PYTHONPATH=src /home/user/swm_ext/venvs/swm/bin/python -m pytest tests/swm2/appworld -q
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from swm2.appworld import docs
from swm2.appworld.env import (SYSTEM_PROMPT, TOOL_NAMES, TOOL_SCHEMAS, action_key, is_write, to_call, wm_action)
from swm2.appworld.splits import (AW_DATA, OUT_ROOT, SRC_ROOT, ReservedTaskError, assert_outside_repo, dev_ids,
                                  is_dev, require_dev, reserved_counts)

pytestmark = pytest.mark.skipif(not (AW_DATA / "api_docs" / "standard").exists(), reason="AppWorld data absent")
REPO = SRC_ROOT.parent


def _reserved_sample() -> str:
    """One reserved id (ids may be counted / used for refusal tests; nothing else of the task is read)."""
    return (AW_DATA / "datasets" / "test_normal.txt").read_text().split()[0]


# ------------------------------------------------------------------------------------------------ splits
def test_dev_allow_list_and_reserved_counts():
    assert len(dev_ids("train")) == 90 and len(dev_ids("dev")) == 57 and len(dev_ids()) == 147
    assert reserved_counts() == {"test_normal": 168, "test_challenge": 417}
    r = _reserved_sample()
    assert not is_dev(r)
    with pytest.raises(ReservedTaskError):
        require_dev(r)
    with pytest.raises(ReservedTaskError):
        dev_ids("test_normal")
    for bad in ("../x", "50e1ac9_1; rm", "", None):
        assert not is_dev(bad)                                   # type: ignore[arg-type]


def test_outputs_refuse_repo_paths():
    assert_outside_repo(OUT_ROOT / "x.json")
    with pytest.raises(PermissionError):
        assert_outside_repo(REPO / "results" / "appworld.json")


# ------------------------------------------------------------------------------------------------ docs / keys
def test_catalogue_and_read_write_classes():
    d = docs.load_docs()
    assert len(d) == 457
    writes = {k for k, v in d.items() if v.is_write}
    assert len(writes) == 299 and len(d) - len(writes) == 158
    assert "spotify.login" in writes and "spotify.show_song" not in writes
    assert "gmail.download_attachment" in writes           # GET that writes a file into file_system
    assert "splitwise.show_person_balance" not in writes   # POST read
    m = docs.match_route("GET", "/spotify/songs/12")
    assert m and m[0].key == "spotify.show_song" and m[1] == {"song_id": "12"}
    assert docs.match_route("GET", "/file_system/file/exists")[0].key == "file_system.file_exists"
    assert docs.coerce_args("spotify", "show_song_library", {"page_index": "3"}) == {"page_index": 3}


def test_tool_set_and_action_keys():
    assert [s["function"]["name"] for s in TOOL_SCHEMAS] == list(TOOL_NAMES)
    a = {"app": "spotify", "api": "login", "args": {"username": "u", "password": "p"}}
    assert action_key("call_api", a) == action_key("spotify.login", a["args"]) == "spotify.login"
    assert to_call("call_api", {**a, "args": json.dumps(a["args"])})[2] == a["args"]   # JSON-string args accepted
    assert action_key("list_apis", {"app": "venmo"}) == "api_docs.show_api_descriptions"
    assert action_key("complete_task", {"answer": "3"}) == "supervisor.complete_task"
    assert is_write("call_api", a) and is_write("complete_task", {}) and not is_write("show_api_doc", {})
    assert not is_write("call_api", {"app": "spotify", "api": "show_song", "args": {"song_id": 1}})
    k, wa = wm_action("call_api", {"app": "spotify", "api": "show_song", "args": {"song_id": 1, "access_token": "t"}})
    assert k == "spotify.show_song" and wa == {"song_id": 1}
    assert "access_token" in SYSTEM_PROMPT and "complete_task" in SYSTEM_PROMPT


def test_readback_rules_cover_each_kind():
    table = docs.readback_table()
    assert set(table) == {"created-id", "same-path", "deleted", "member", "token", "request-equivalence"}
    assert docs.readback_rule("spotify.create_playlist").get_key == "spotify.show_playlist"
    assert docs.readback_rule("venmo.create_transaction").kind == "created-id"
    assert docs.readback_rule("file_system.create_file").kind == "same-path"
    assert docs.readback_rule("spotify.delete_playlist").kind == "deleted"
    assert docs.readback_rule("spotify.add_song_to_playlist").kind == "member"
    assert docs.readback_rule("spotify.like_song") is None          # request equivalence only
    assert sum(len(v) for v in table.values()) == 299


def test_skills_adapter_protocol_without_a_world():
    pytest.importorskip("swm2.skills")
    from swm2.appworld.skills_adapter import AppWorldSkillEnv, fields_match
    from swm2.skills.static_gate import static_gate
    ad = AppWorldSkillEnv()
    cat = ad.catalogue()
    assert cat.ground("spotify.login") == ["tool:spotify.login"] and "tool:spotify.login" in cat.by_id
    assert ad.has_readback("tool:spotify.login") and not ad.has_readback("tool:spotify.like_song")
    r1 = ad.normalize_request("call_api", {"app": "spotify", "api": "show_song_library",
                                           "args": {"page_index": "1", "access_token": "t"}})
    r2 = ad.normalize_request("spotify.show_song_library", {"access_token": "t", "page_index": 1})
    assert r1 == r2 and r1["key"] == "spotify.show_song_library" and r1["args"]["access_token"] == "<access_token>"
    import base64
    jwt = "x." + base64.urlsafe_b64encode(json.dumps({"sub": "venmo+a@b.c", "exp": 1}).encode()).decode().rstrip("=")
    jwt2 = "x." + base64.urlsafe_b64encode(json.dumps({"sub": "venmo+a@b.c", "exp": 2}).encode()).decode().rstrip("=")
    n1 = ad.normalize_request("venmo.show_account", {"access_token": jwt + ".sig1"})
    assert n1 == ad.normalize_request("venmo.show_account", {"access_token": jwt2 + ".sig2"})
    assert n1["args"]["access_token"] == "<access_token:venmo+a@b.c>"
    assert "call_api" not in ad.tool_names() and "spotify.login" in ad.tool_names()
    probes = ad.readback_probes("call_api", {"app": "venmo", "api": "create_transaction",
                                             "args": {"receiver_email": "a@b.c", "amount": 5, "access_token": "t"}},
                                '{"message": "ok", "transaction_id": 77}')
    assert len(probes) == 1 and probes[0].action == "venmo.show_transaction"
    assert probes[0].args == {"transaction_id": 77, "access_token": "t"}
    assert probes[0].predicate(True, '{"transaction_id": 77, "amount": 5.0}')
    assert not probes[0].predicate(True, '{"transaction_id": 77, "amount": 6}')
    assert fields_match({"title": "x", "access_token": "t"}, {"title": "x"})
    ok = '''def login_app(username: str, password: str) -> dict:
    """Log in to spotify (ANALYST FIXTURE for mechanics; never counted as learned)."""
    r = call("spotify.login", username=username, password=password)
    check(bool(r.get("access_token")), "a token was returned")
    return {"logged_in": True}
'''
    # skills review fix 7: a check on the write's own response is not a read-back -> request-equivalence
    rep = static_gate(ok, "login_app", ad)
    assert rep.passed, rep.rejections
    assert [(e.key, e.write, e.post_kind) for e in rep.effects] == [("spotify.login", True, "request-equivalence")]
    # the adapter's read-back of a login: the returned token authorises show_account
    assert docs.readback_rule("spotify.login").get_key == "spotify.show_account"
    rb = ok.replace('    check(bool(r.get("access_token")), "a token was returned")\n',
                    '    me = call("spotify.show_account", access_token=r["access_token"])\n'
                    '    check(bool(me), "the returned token authorises show_account")\n')
    rep_rb = static_gate(rb, "login_app", ad)
    assert rep_rb.passed, rep_rb.rejections
    # skills review 2 fix 5: show_account reads the written object (with the token the write returned), but a check
    # that compares nothing with what was written (bool(me), cf. N10b) is not a read-back -> request-equivalence
    assert [(e.key, e.write, e.post_kind) for e in rep_rb.effects] == [("spotify.login", True, "request-equivalence"),
                                                                       ("spotify.show_account", False, "")]
    assert rep_rb.post_kind == "request-equivalence"
    # the same read of the written object, compared with a value the write sent (the account logged in) is a read-back
    rb_cmp = rb.replace('check(bool(me), "the returned token authorises show_account")',
                        'check(me.get("email") == username, "the token authorises the account that logged in")')
    rep_cmp = static_gate(rb_cmp, "login_app", ad)
    assert rep_cmp.passed, rep_cmp.rejections
    assert [(e.key, e.write, e.post_kind) for e in rep_cmp.effects] == [("spotify.login", True, "readback"),
                                                                        ("spotify.show_account", False, "")]
    assert rep_cmp.post_kind == "readback"
    # known limit of the data-flow approximation: absence after a DELETE checked through a caught ToolError is not
    # recognised as a read-back (request-equivalence, i.e. capped at advise); a check that the deleted id is absent
    # from a later list read is (skills review 2 fix 5: "!=" / "not in" against an id argument of the write)
    drop = '''def drop_playlist(playlist_id: int, access_token: str) -> dict:
    """Delete a playlist (ANALYST FIXTURE)."""
    call("spotify.delete_playlist", playlist_id=playlist_id, access_token=access_token)
    gone = False
    try:
        call("spotify.show_playlist", playlist_id=playlist_id, access_token=access_token)
    except ToolError:
        gone = True
    check(gone, "the playlist can no longer be read")
    return {"deleted": playlist_id}
'''
    assert static_gate(drop, "drop_playlist", ad).post_kind == "request-equivalence"
    drop_list = drop.split("    gone = False")[0] + (
        '    left = call("spotify.show_playlist_library", access_token=access_token)\n'
        '    check(all(p.get("playlist_id") != playlist_id for p in left), "no longer listed")\n'
        '    return {"deleted": playlist_id}\n')
    assert static_gate(drop_list, "drop_playlist", ad).post_kind == "readback"
    blanket = ok.replace('call("spotify.login", username=username, password=password)',
                         'call("call_api", app="spotify", api="login", args={"username": username})')
    assert not static_gate(blanket, "login_app", ad).passed       # no blanket capability through call_api
    unknown = ok.replace('"spotify.login"', '"spotify.steal_tokens"')
    assert "tools" in " ".join(static_gate(unknown, "login_app", ad).rejections)


# ------------------------------------------------------------------------------------------------ hygiene
def _canary() -> str:
    d = json.loads((AW_DATA / "api_docs" / "standard" / "api_docs.json").read_text())
    return next(iter(d.values()))["canary_string"]


def _repo_text_files():
    for p in REPO.rglob("*"):
        if ".git" in p.parts or "__pycache__" in p.parts or not p.is_file():
            continue
        if p.stat().st_size > 20_000_000:
            continue
        yield p


def test_no_appworld_data_in_repo():
    """No file of the repository carries the AppWorld data canary or a development task's instruction text."""
    canary = _canary().encode()
    instr = []
    for t in dev_ids():
        spec = json.loads((AW_DATA / "tasks" / t / "specs.json").read_text())
        s = spec["instruction"].strip()
        if len(s) >= 40:
            instr.append(s[:60].encode())
    hits = []
    for p in _repo_text_files():
        b = p.read_bytes()
        if canary in b or any(i in b for i in instr):
            hits.append(str(p.relative_to(REPO)))
    assert not hits, hits


def test_ground_truth_only_in_privileged_test_module():
    """src/swm2/appworld never reads ground truth; only tests/swm2/appworld/_privileged_gold.py does."""
    pat = re.compile(r"ground_truth|compiled_solution|api_calls\.json|answer\.json|evaluation\.py")
    src = [p for p in (SRC_ROOT / "swm2" / "appworld").glob("*.py")]
    offenders = []
    for p in src:
        for ln in p.read_text().splitlines():
            if pat.search(ln) and p.name != "worker.py":
                offenders.append(f"{p.name}: {ln.strip()[:80]}")
            if p.name == "worker.py" and pat.search(ln) and "gt_mod" not in ln and "GroundTruth" not in ln \
                    and "ground_truth\"" not in ln and "load_ground_truth" not in ln:
                offenders.append(f"{p.name}: {ln.strip()[:80]}")
    assert not offenders, offenders
    tests = Path(__file__).parent
    readers = sorted(p.name for p in tests.glob("*.py") if "api_calls.json" in p.read_text() and p.name != Path(__file__).name)
    assert readers == ["_privileged_gold.py"], readers
