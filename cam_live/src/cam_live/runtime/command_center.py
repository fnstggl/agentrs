"""cam_live.runtime.command_center — the operator's direct interface to the live CAM runtime (spec: Command Center).

A small standard-library web service. It does NOT interpret commands or generate CAM's replies; it is a thin, audited
conduit:

* read-only view of the active run (objective, status, verified progress, recent decisions, open operator requests,
  the operator messages CAM has received) built from the run directory with :class:`RunReader`;
* operator actions delivered through the existing authenticated control channel (:class:`OperatorControl`), which
  signs each one with the run's operator Ed25519 key: ``message`` (free text into CAM's observation stream),
  ``pause``, ``resume``, ``stop``. No Claude or other model sits between the operator and CAM.

Operator <-> CAM conversation (CC): a message is answered by CAM itself in the run (``LiveRuntime._answer_operator``
-> ``CamLiveAgent.operator_reply``: its backbone with its trained adapters, conditioned on the belief its experiential
core reads from the window holding the message); this service only displays that reply. Every command carries a
lifecycle built from durable records: **submitted** (signed and written to the control channel: the history file),
**received** (the runtime verified and applied it: ``operator_command``), **incorporated** (a message was in CAM's
experience window when it made a decision: ``operator_message_incorporated``), **completed** (a message: CAM replied
and incorporated it; pause / resume / stop: applied). Run logs are followed incrementally (only appended bytes are
parsed), so polling stays cheap as a run's logs grow.

It auto-connects to the run named in the pointer file (``--pointer``, default ``/root/.config/camlive/current_run``)
so the operator never configures a run directory by hand, and it persists the command / communication history to a
durable file (``--history``) so it survives run transitions and restarts. It binds to ``127.0.0.1`` and is meant to
be fronted by the instance's authenticated reverse proxy (Caddy token auth); it adds no auth of its own and must not
be exposed on a raw public port. It must run as the operator's uid, so that the control key it signs with
(``<run_dir>/operator/control.key``) verifies against the run's ``control.pub``.

    python -m cam_live.runtime.command_center --port 17071 [--pointer PATH] [--history PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from collections import OrderedDict, deque

from ..contracts import RunFiles
from .control import OperatorControl
from .logs import RunReader, _open_log_read

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "command_center.html")
DEFAULT_POINTER = "/root/.config/camlive/current_run"
DEFAULT_HISTORY = "/root/.config/camlive/command_center_history.jsonl"
ALLOWED_CMDS = ("message", "pause", "resume", "stop")
_LOCK = threading.Lock()


def resolve_run(pointer: str, override: str) -> str:
    if override:
        return override
    try:
        with open(pointer) as f:
            return f.read().strip()
    except OSError:
        return ""


# ------------------------------------------------------------------------------------------ incremental run view
class _Follow:
    """Incremental reader of one append-only JSONL file: each poll parses only the complete lines appended since the
    previous one. A replaced or truncated file (another inode, a smaller size) is read again from the start
    (``reset`` is then True for that poll). ``keep(raw_line)`` filters lines before JSON parsing."""

    MAX_READ = 256 << 20

    def __init__(self, path: str, keep: Any = None):
        self.path, self.keep = path, keep
        self.ino: Optional[int] = None
        self.off = 0
        self.buf = b""

    def poll(self) -> "tuple[bool, List[Dict[str, Any]]]":
        try:
            st = os.stat(self.path)
        except OSError:
            return False, []
        reset = False
        if self.ino != st.st_ino or st.st_size < self.off:
            reset = self.ino is not None
            self.ino, self.off, self.buf = st.st_ino, 0, b""
        if st.st_size == self.off:
            return reset, []
        f = _open_log_read(self.path)
        if f is None:
            return reset, []
        with f:
            f.seek(self.off)
            chunk = f.read(min(st.st_size - self.off, self.MAX_READ))
        self.off += len(chunk)
        lines = (self.buf + chunk).split(b"\n")
        self.buf = lines.pop()                             # an incomplete last line waits for the next poll
        out = []
        for ln in lines:
            if not ln.strip() or (self.keep is not None and not self.keep(ln)):
                continue
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return reset, out


_OP_TYPES = (b'"operator_command"', b'"operator_reply"', b'"operator_reply_unavailable"',
             b'"operator_message_incorporated"')


def _event_line_of_interest(ln: bytes) -> bool:
    if b'"type": "observation"' in ln or b'"type":"observation"' in ln:
        return b'"trust": "operator"' in ln or b'"trust":"operator"' in ln
    return any(t in ln for t in _OP_TYPES)


class RunView:
    """What the command center shows of one run, kept current by following its event and decision logs."""

    def __init__(self, run_dir: str):
        self.run_dir = run_dir
        r = RunReader(run_dir)
        self.events = _Follow(r.path(RunFiles.EVENTS), _event_line_of_interest)
        self.decisions_f = _Follow(r.path(RunFiles.DECISIONS),
                                   lambda ln: b'"type": "decision"' in ln or b'"type":"decision"' in ln)
        self._clear()
        self.lock = threading.Lock()

    def _clear(self) -> None:
        self.decisions: "deque[Dict[str, Any]]" = deque(maxlen=15)
        self.decision_ts: "deque[float]" = deque(maxlen=4000)
        self.messages: "deque[Dict[str, Any]]" = deque(maxlen=12)
        self.cmds: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _cmd(self, cid: str) -> Dict[str, Any]:
        d = self.cmds.get(cid)
        if d is None:
            d = self.cmds[cid] = {}
            while len(self.cmds) > 500:
                self.cmds.popitem(last=False)
        return d

    def refresh(self) -> None:
        with self.lock:
            r1, evs = self.events.poll()
            r2, decs = self.decisions_f.poll()
            if r1 or r2:                                   # a log was replaced: rebuild from the start next time
                self._clear()
                self.events = _Follow(self.events.path, self.events.keep)
                self.decisions_f = _Follow(self.decisions_f.path, self.decisions_f.keep)
                _, evs = self.events.poll()
                _, decs = self.decisions_f.poll()
            for e in decs:
                if "rid" not in e:
                    continue
                d = (e.get("data") or {}).get("decision") or {}
                ch = d.get("chosen") or {}
                self.decisions.append({"decision_id": d.get("decision_id"), "ts": d.get("ts"),
                                       "operation": ch.get("operation"), "provenance": ch.get("provenance")})
                try:
                    self.decision_ts.append(float(d.get("ts") or e.get("ts") or 0.0))
                except (TypeError, ValueError):
                    pass
            for e in evs:
                if "rid" not in e:
                    continue
                t, data, ts = e.get("type"), e.get("data") or {}, e.get("ts")
                if t == "observation":
                    o = data.get("observation") or {}
                    if e.get("trust") == "operator" and o.get("kind") == "event" and str(o.get("text") or "").strip():
                        self.messages.append({"ts": o.get("ts"), "text": str(o.get("text"))[:1000],
                                              "cmd_id": (o.get("data") or {}).get("operator_cmd_id", "")})
                elif t == "operator_command" and data.get("id"):
                    self._cmd(str(data["id"])).update(received_at=ts, ok=bool(data.get("ok")),
                                                      detail=str(data.get("detail") or "")[:300],
                                                      authenticated=bool(data.get("authenticated")))
                elif t == "operator_reply" and data.get("cmd_id"):
                    self._cmd(str(data["cmd_id"])).update(
                        replied_at=ts, reply=str(data.get("reply") or ""),
                        reply_info={k: data.get(k) for k in ("latent_conditioned", "in_window", "window_items",
                                                             "adapter_version", "seconds")})
                elif t == "operator_reply_unavailable" and data.get("cmd_id"):
                    self._cmd(str(data["cmd_id"])).update(reply_unavailable=str(data.get("reason") or ""),
                                                          unavailable_at=ts)
                elif t == "operator_message_incorporated" and data.get("cmd_id"):
                    self._cmd(str(data["cmd_id"])).update(incorporated_at=ts,
                                                          decision_id=str(data.get("decision_id") or ""))

    def first_decision_after(self, ts: float) -> Optional[float]:
        for t in self.decision_ts:
            if t > ts:
                return t
        return None


_VIEWS: "OrderedDict[str, RunView]" = OrderedDict()
_VIEWS_LOCK = threading.Lock()


def run_view(run_dir: str) -> RunView:
    with _VIEWS_LOCK:
        v = _VIEWS.get(run_dir)
        if v is None:
            v = _VIEWS[run_dir] = RunView(run_dir)
            while len(_VIEWS) > 4:
                _VIEWS.popitem(last=False)
        else:
            _VIEWS.move_to_end(run_dir)
    v.refresh()
    return v


def lifecycle(entry: Dict[str, Any], view: Optional[RunView]) -> Dict[str, Any]:
    """One command of the history with its stages (unix times; None = not reached) and its current status."""
    res = entry.get("result") or {}
    cid, cmd = str(res.get("id") or ""), str(entry.get("cmd") or "")
    out: Dict[str, Any] = {"id": cid, "cmd": cmd, "text": entry.get("text", ""), "reason": entry.get("reason", ""),
                           "run_dir": entry.get("run_dir", ""), "run_id": os.path.basename(entry.get("run_dir", "")),
                           "stages": {"submitted": entry.get("t") if res.get("ok") else None, "received": None,
                                      "incorporated": None, "completed": None}}
    if not res.get("ok"):
        out.update(status="not_submitted", detail=str(res.get("error") or ""))
        return out
    st = out["stages"]
    rec = (view.cmds.get(cid) if view is not None and cid else None) or {}
    if rec.get("received_at") is None:
        out["status"] = "submitted"
        return out
    st["received"] = rec["received_at"]
    if not rec.get("ok"):
        out.update(status="refused", detail=rec.get("detail", ""))
        return out
    if cmd != "message":
        st["completed"] = rec["received_at"]
        out.update(status="completed", detail=rec.get("detail", ""))
        return out
    if rec.get("incorporated_at") is not None:
        st["incorporated"] = rec["incorporated_at"]
        out["decision_id"] = rec.get("decision_id", "")
    elif view is not None:                                 # a run without the explicit record: a decision after
        later = view.first_decision_after(float(rec["received_at"]))   # receipt read the window that held it
        if later is not None:
            st["incorporated"], out["incorporated_inferred"] = later, True
    if rec.get("reply"):
        out.update(reply=rec["reply"], reply_info=rec.get("reply_info") or {}, replied_at=rec.get("replied_at"))
    if rec.get("reply_unavailable"):
        out["reply_unavailable"] = rec["reply_unavailable"]
    if out.get("reply") and st["incorporated"] is not None:
        st["completed"] = max(float(rec.get("replied_at") or 0.0), float(st["incorporated"]))
        out["status"] = "completed"
    elif st["incorporated"] is not None:
        out["status"] = "incorporated"
    else:
        out["status"] = "received"
    return out


def conversation(history: str, n: int = 60) -> List[Dict[str, Any]]:
    out, views = [], {}
    for e in read_history(history, n):
        rd = str(e.get("run_dir") or "")
        if rd not in views:
            views[rd] = run_view(rd) if rd and os.path.isdir(rd) else None
        out.append(lifecycle(e, views[rd]))
    return out


def _recent_decisions(r: RunReader, n: int) -> List[Dict[str, Any]]:
    out = []
    for e in r.records(RunFiles.DECISIONS, types=["decision"], tail=n) or []:
        d = (e.get("data") or {}).get("decision") or {}
        ch = d.get("chosen") or {}
        out.append({"decision_id": d.get("decision_id"), "ts": d.get("ts"),
                    "operation": ch.get("operation"), "provenance": ch.get("provenance")})
    return out


def _operator_messages_seen(r: RunReader, n: int) -> List[Dict[str, Any]]:
    """What CAM has actually received from the operator: OPERATOR-trust event observations in its stream."""
    out = []
    for e in r.records(RunFiles.EVENTS, types=["observation"], tail=400) or []:
        if e.get("trust") != "operator":
            continue
        o = (e.get("data") or {}).get("observation") or {}
        if o.get("kind") == "event" and str(o.get("text") or "").strip():
            out.append({"ts": o.get("ts"), "text": str(o.get("text"))[:1000]})
    return out[-n:]


def _open_requests(run_dir: str) -> List[Dict[str, Any]]:
    path = os.path.join(run_dir, "operator_requests.jsonl")
    latest: Dict[str, Dict[str, Any]] = {}
    try:
        with open(path) as f:
            for ln in f:
                try:
                    d = json.loads(ln)
                except ValueError:
                    continue
                if d.get("id"):
                    latest[d["id"]] = d
    except OSError:
        return []
    return [{"id": d.get("id"), "title": d.get("title"), "kind": d.get("kind"), "ts": d.get("ts")}
            for d in latest.values() if d.get("status") == "open"]


def _activity(a: Any) -> Dict[str, Any]:
    if not isinstance(a, dict):
        return {}
    return {"what": str(a.get("phase") or ""), "detail": str(a.get("detail") or "")[:200], "since": a.get("since")}


def build_state(run_dir: str) -> Dict[str, Any]:
    if not run_dir or not os.path.isdir(run_dir):
        return {"ok": False, "error": "no active run", "run_dir": run_dir}
    r = RunReader(run_dir)
    view = run_view(run_dir)
    st = r.state() or {}
    task = st.get("task") or {}
    success = task.get("success") if isinstance(task.get("success"), dict) else {}
    lv = st.get("last_verified") or {}
    limits = st.get("limits") or {}
    return {
        "ok": True,
        "run_id": st.get("run_id"),
        "run_dir": run_dir,
        "status": st.get("status"),
        "status_reason": st.get("status_reason"),
        "objective": task.get("objective"),
        "success": success,
        "verified": {"metric": success.get("metric"), "value": lv.get("value"),
                     "target": success.get("target"), "at": lv.get("at")},
        "counters": st.get("counters") or {},
        "limits": {k: {"used": v.get("used"), "limit": v.get("limit")}
                   for k, v in limits.items() if isinstance(v, dict)},
        "awaiting_operator": st.get("awaiting_operator"),
        "activity": _activity(st.get("activity")),
        "obstacles_open": st.get("obstacles_open"),
        "recent_decisions": list(view.decisions),
        "messages_seen": list(view.messages),
        "open_requests": _open_requests(run_dir),
        "updated_at": st.get("updated_at"),
        "server_time": time.time(),
    }


def append_history(history: str, entry: Dict[str, Any]) -> None:
    try:
        os.makedirs(os.path.dirname(history), exist_ok=True)
        with _LOCK, open(history, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except OSError:
        pass


def read_history(history: str, n: int) -> List[Dict[str, Any]]:
    try:
        with open(history) as f:
            lines = f.readlines()[-n:]
    except OSError:
        return []
    out = []
    for ln in lines:
        try:
            out.append(json.loads(ln))
        except ValueError:
            continue
    return out


def send_command(run_dir: str, cmd: str, text: str, reason: str) -> Dict[str, Any]:
    op = OperatorControl(run_dir)
    if cmd == "message":
        if not text.strip():
            return {"ok": False, "error": "a message needs text"}
        return {"ok": True, "id": op.message(text), "cmd": cmd}
    if cmd == "pause":
        return {"ok": True, "id": op.pause(reason), "cmd": cmd}
    if cmd == "resume":
        return {"ok": True, "id": op.resume(), "cmd": cmd}
    if cmd == "stop":
        return {"ok": True, "id": op.stop(reason), "cmd": cmd}
    return {"ok": False, "error": f"unsupported command {cmd!r}"}


def make_handler(pointer: str, override: str, history: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # noqa: D401 - quiet; the reverse proxy logs access
            pass

        def _json(self, code: int, body: Dict[str, Any]) -> None:
            data = json.dumps(body, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                try:
                    with open(PAGE, "rb") as f:
                        data = f.read()
                except OSError:
                    self._json(500, {"error": "frontend missing"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/api/state":
                st = build_state(resolve_run(pointer, override))
                try:
                    st["conversation"] = conversation(history, 60)
                except Exception as e:  # noqa: BLE001 - the status view never fails on the conversation
                    st["conversation_error"] = f"{type(e).__name__}: {e}"
                self._json(200, st)
                return
            if path == "/api/conversation":
                self._json(200, {"ok": True, "conversation": conversation(history, 200)})
                return
            if path == "/api/history":
                self._json(200, {"ok": True, "history": read_history(history, 200)})
                return
            self._json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path.split("?", 1)[0] != "/api/command":
                self._json(404, {"error": "not found"})
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, OSError):
                self._json(400, {"error": "bad request body"})
                return
            cmd = str(payload.get("cmd") or "")
            if cmd not in ALLOWED_CMDS:
                self._json(400, {"error": f"command must be one of {ALLOWED_CMDS}"})
                return
            run_dir = resolve_run(pointer, override)
            if not run_dir or not os.path.isdir(run_dir):
                self._json(409, {"error": "no active run"})
                return
            text, reason = str(payload.get("text") or ""), str(payload.get("reason") or "")
            try:
                res = send_command(run_dir, cmd, text, reason)
            except Exception as e:  # noqa: BLE001
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            append_history(history, {"t": time.time(), "run_dir": run_dir, "cmd": cmd,
                                     "text": text[:4000], "reason": reason[:200], "result": res})
            self._json(200 if res.get("ok") else 500, res)

    return Handler


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CAM Live Command Center")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=17071)
    ap.add_argument("--pointer", default=DEFAULT_POINTER, help="file naming the active run directory")
    ap.add_argument("--run-dir", default="", help="pin a run directory instead of the pointer")
    ap.add_argument("--history", default=DEFAULT_HISTORY, help="durable command/communication history file")
    a = ap.parse_args(argv)
    handler = make_handler(a.pointer, a.run_dir, a.history)
    srv = ThreadingHTTPServer((a.host, a.port), handler)
    print(f"command center on http://{a.host}:{a.port} (pointer {a.pointer})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
