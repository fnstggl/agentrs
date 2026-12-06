"""Command Center service: incremental run view, instruction lifecycle (submitted -> received -> incorporated ->
completed), CAM's replies displayed (never generated here), run switching and log replacement."""
from __future__ import annotations

import json
import os

from cam_live.runtime import command_center as cc


def _w(path, recs, mode="a"):
    with open(path, mode) as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def _ev(seq, type_, data, trust="", ts=None):
    return {"rid": f"ev-{seq:010d}", "seq": seq, "type": type_, "data": data, "trust": trust,
            "ts": float(ts if ts is not None else 1000 + seq)}


def _dec(seq, did, ts, op="browser.navigate"):
    return {"rid": f"dc-{seq:010d}", "type": "decision",
            "data": {"decision": {"decision_id": did, "ts": ts, "chosen": {"operation": op, "provenance": "backbone"}}}}


def _run(tmp_path, name="run_a"):
    d = tmp_path / name
    d.mkdir()
    (d / "state.json").write_text(json.dumps({"run_id": name, "status": "running", "counters": {"decisions": 1},
                                              "activity": {"phase": "deciding", "detail": "", "since": 1.0}}))
    _w(d / "events.jsonl", [], "w")
    _w(d / "decisions.jsonl", [], "w")
    return str(d)


def test_lifecycle_moves_through_the_stages_and_shows_cams_reply(tmp_path):
    cc._VIEWS.clear()
    rd = _run(tmp_path)
    hist = str(tmp_path / "history.jsonl")
    cc.append_history(hist, {"t": 1001.0, "run_dir": rd, "cmd": "message", "text": "how is it going?",
                             "reason": "", "result": {"ok": True, "id": "cmd_1", "cmd": "message"}})
    c = cc.conversation(hist)[-1]
    assert c["status"] == "submitted" and c["stages"]["submitted"] == 1001.0 and c["stages"]["received"] is None
    _w(os.path.join(rd, "events.jsonl"), [
        _ev(1, "operator_command", {"id": "cmd_1", "cmd": "message", "ok": True, "authenticated": True,
                                    "detail": "delivered"}, "operator", 1002.0),
        _ev(2, "observation", {"observation": {"kind": "event", "text": "how is it going?", "ts": 1003.0,
                                               "data": {"operator_cmd_id": "cmd_1"}}}, "operator", 1003.0)])
    c = cc.conversation(hist)[-1]
    assert c["status"] == "received" and c["stages"]["received"] == 1002.0
    st = cc.build_state(rd)
    assert st["messages_seen"][-1]["cmd_id"] == "cmd_1" and st["activity"]["what"] == "deciding"
    _w(os.path.join(rd, "events.jsonl"), [
        _ev(3, "operator_reply", {"cmd_id": "cmd_1", "obs_id": "obs_x", "reply": "I am testing two channels.",
                                  "latent_conditioned": True, "in_window": True, "window_items": 40,
                                  "adapter_version": 7, "seconds": 12.5}, "self", 1004.0)])
    c = cc.conversation(hist)[-1]
    assert c["status"] == "received" and c["reply"] == "I am testing two channels."      # answered, not yet decided
    assert c["reply_info"]["latent_conditioned"] is True
    _w(os.path.join(rd, "decisions.jsonl"), [_dec(1, "dec_42", 1005.0)])
    _w(os.path.join(rd, "events.jsonl"), [
        _ev(4, "operator_message_incorporated", {"cmd_id": "cmd_1", "obs_id": "obs_x", "decision_id": "dec_42"},
            "", 1005.5)])
    c = cc.conversation(hist)[-1]
    assert c["status"] == "completed" and c["decision_id"] == "dec_42"
    assert c["stages"]["incorporated"] == 1005.5 and c["stages"]["completed"] == 1005.5
    assert cc.build_state(rd)["recent_decisions"][-1]["decision_id"] == "dec_42"


def test_control_commands_refusals_and_unsubmitted(tmp_path):
    cc._VIEWS.clear()
    rd = _run(tmp_path)
    hist = str(tmp_path / "history.jsonl")
    cc.append_history(hist, {"t": 1.0, "run_dir": rd, "cmd": "pause", "reason": "look", "result": {"ok": True, "id": "c_p"}})
    cc.append_history(hist, {"t": 2.0, "run_dir": rd, "cmd": "resume", "result": {"ok": True, "id": "c_r"}})
    cc.append_history(hist, {"t": 3.0, "run_dir": rd, "cmd": "message", "text": "x",
                             "result": {"ok": False, "error": "no active run"}})
    _w(os.path.join(rd, "events.jsonl"), [
        _ev(1, "operator_command", {"id": "c_p", "cmd": "pause", "ok": True, "detail": "paused"}, "operator", 5.0),
        _ev(2, "operator_command", {"id": "c_r", "cmd": "resume", "ok": False, "detail": "not paused"}, "operator", 6.0)])
    p, r, m = cc.conversation(hist)
    assert p["status"] == "completed" and p["stages"]["completed"] == 5.0 and p["stages"]["incorporated"] is None
    assert r["status"] == "refused" and r["detail"] == "not paused"
    assert m["status"] == "not_submitted" and m["detail"] == "no active run"


def test_incorporation_is_inferred_only_without_the_explicit_record_and_flagged(tmp_path):
    """Runs started before the explicit record existed: a decision after receipt read the window holding the
    message; the page marks the stage as inferred."""
    cc._VIEWS.clear()
    rd = _run(tmp_path)
    hist = str(tmp_path / "history.jsonl")
    cc.append_history(hist, {"t": 1.0, "run_dir": rd, "cmd": "message", "text": "hi", "result": {"ok": True, "id": "c1"}})
    _w(os.path.join(rd, "events.jsonl"), [_ev(1, "operator_command", {"id": "c1", "cmd": "message", "ok": True},
                                              "operator", 10.0)])
    _w(os.path.join(rd, "decisions.jsonl"), [_dec(1, "d_old", 5.0), _dec(2, "d_new", 12.0)])
    c = cc.conversation(hist)[-1]
    assert c["status"] == "incorporated" and c["incorporated_inferred"] is True and c["stages"]["incorporated"] == 12.0
    assert "reply" not in c


def test_follower_reads_only_appended_complete_lines_and_survives_replacement(tmp_path):
    p = tmp_path / "e.jsonl"
    p.write_bytes(b'{"rid": "a", "type": "x"}\n{"rid": "b", "ty')
    f = cc._Follow(str(p))
    reset, recs = f.poll()
    assert not reset and [r["rid"] for r in recs] == ["a"]          # the torn last line waits
    with open(p, "ab") as h:
        h.write(b'pe": "x"}\n')
    assert [r["rid"] for r in f.poll()[1]] == ["b"]
    assert f.poll() == (False, [])                                  # nothing new: nothing parsed
    os.remove(p)
    p.write_bytes(b'{"rid": "c", "type": "x"}\n')                   # replaced (new inode)
    reset, recs = f.poll()
    assert reset and [r["rid"] for r in recs] == ["c"]


def test_state_follows_the_pointer_to_the_active_run(tmp_path):
    cc._VIEWS.clear()
    a, b = _run(tmp_path, "run_a"), _run(tmp_path, "run_b")
    ptr = tmp_path / "current_run"
    ptr.write_text(a + "\n")
    assert cc.build_state(cc.resolve_run(str(ptr), ""))["run_id"] == "run_a"
    ptr.write_text(b + "\n")
    assert cc.build_state(cc.resolve_run(str(ptr), ""))["run_id"] == "run_b"
    ptr.write_text(str(tmp_path / "gone") + "\n")
    st = cc.build_state(cc.resolve_run(str(ptr), ""))
    assert st["ok"] is False and st["error"] == "no active run"
