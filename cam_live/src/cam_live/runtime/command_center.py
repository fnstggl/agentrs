"""cam_live.runtime.command_center — the operator's direct interface to the live CAM runtime (spec: Command Center).

A small standard-library web service. It does NOT interpret commands or generate CAM's replies; it is a thin, audited
conduit:

* read-only view of the active run (objective, status, verified progress, recent decisions, open operator requests,
  the operator messages CAM has received) built from the run directory with :class:`RunReader`;
* operator actions delivered through the existing authenticated control channel (:class:`OperatorControl`), which
  signs each one with the run's operator Ed25519 key: ``message`` (free text into CAM's observation stream),
  ``pause``, ``resume``, ``stop``. No Claude or other model sits between the operator and CAM.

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

from ..contracts import RunFiles
from .control import OperatorControl
from .logs import RunReader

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


def build_state(run_dir: str) -> Dict[str, Any]:
    if not run_dir or not os.path.isdir(run_dir):
        return {"ok": False, "error": "no active run", "run_dir": run_dir}
    r = RunReader(run_dir)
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
        "obstacles_open": st.get("obstacles_open"),
        "recent_decisions": _recent_decisions(r, 15),
        "messages_seen": _operator_messages_seen(r, 12),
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
                self._json(200, build_state(resolve_run(pointer, override)))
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
