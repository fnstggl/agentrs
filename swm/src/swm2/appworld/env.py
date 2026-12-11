"""AppWorld (StonyBrookNLP/appworld 0.1.3.post1, data v0.1.0) as a step-level ``ToolEnvironment`` for swm2.runtime.

TOOL DESIGN (and why)
---------------------
AppWorld's own agent interface is a Python REPL: the agent writes code cells that may call any number of APIs. SWM v2
needs *one transition = one primitive action* (ARCHITECTURE_V2 §3.1, §5, §6): the world model predicts the outcome of
each API call, skills discovery slices data flow between individual calls, and a skill's capabilities are granted per
API by the broker. A code tool would make each step an opaque program (no action key, no per-call effect, and a way
around the broker). Exposing all 457 APIs as tools would cost ~100k prompt tokens per turn and bypass AppWorld's
intended discovery through documentation. So the executor gets a small fixed set:

* ``list_apps()``, ``list_apis(app)``, ``show_api_doc(app, api)`` -- the ``api_docs`` app's ``show_app_descriptions``,
  ``show_api_descriptions``, ``show_api_doc``, executed in the world (identical text to what AppWorld shows);
* ``call_api(app, api, args)`` -- exactly one API call through ``AppWorld.execute``; returns the JSON response or an
  ``Error: ...`` text (HTTP status and message, as AppWorld reports it);
* ``complete_task(answer, status)`` -- ``supervisor.complete_task``; afterwards the agent replies with no tool call.

Login and tokens are part of the task, as AppWorld intends: the agent reads passwords with
``supervisor.show_account_passwords``, calls ``<app>.login(username, password)`` and passes ``access_token`` itself.

Skills address APIs directly: ``execute("spotify.login", {...})`` is the same single call as
``execute("call_api", {"app": "spotify", "api": "login", "args": {...}})`` (an alias, not shown to the executor),
so a skill's effects are per-API keys the static gate and the broker can check.

ACTION KEYS: every call maps to ``"<app>.<api>"`` (``action_key``); the discovery tools map to ``api_docs.*`` and
``complete_task`` to ``supervisor.complete_task``. Reads / writes come from the API docs (``docs.is_write``: HTTP
method, corrected for GET downloads that write a file and POST ``show_*`` reads).

FEEDBACK: ``AppWorldDev.evaluate`` returns ``swm2.envs.protocol.Feedback`` only: ``success`` (all tests pass) and
``score`` (fraction of tests passed). The full evaluator report goes to ``AUDIT_DIR/evaluations.jsonl``, written by
the world process; this process never holds it.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

from swm.agent import Task

from . import docs
from .splits import (AUDIT_DIR, OUT_ROOT, RUN_ROOT, SRC_ROOT, ReservedTaskError, appworld_python, dev_ids,
                     ensure_run_root, require_dev)

TOOL_NAMES = ("list_apps", "list_apis", "show_api_doc", "call_api", "complete_task")
TOOL_KEYS = {"list_apps": "api_docs.show_app_descriptions", "list_apis": "api_docs.show_api_descriptions",
             "show_api_doc": "api_docs.show_api_doc", "complete_task": "supervisor.complete_task"}
OBS_LIMIT = 20000

SYSTEM_PROMPT = """You are an autonomous agent that completes a task for your supervisor by operating apps
(spotify, venmo, phone, file_system, simple_note, gmail, amazon, splitwise, todoist, plus `supervisor` for your
supervisor's profile, addresses, payment cards and account passwords) through their APIs.

Tools:
- list_apps(), list_apis(app), show_api_doc(app, api): read the API documentation. Check an API's doc before
  calling it the first time; parameter names and types must match.
- call_api(app, api, args): make exactly one API call; `args` is a JSON object of the API's parameters.
- complete_task(answer, status): call once at the end. If the task asks a question, `answer` is the short exact
  answer (a number, a name, or comma-separated items); otherwise leave it empty. status is "success" or "fail".

How the apps work:
- Most apps need an access token: get the password from supervisor.show_account_passwords, call
  <app>.login(username=<the supervisor's email, or phone number for the phone app>, password=...), then pass
  "access_token" to every call of that app.
- List APIs are paginated (page_index from 0, page_limit up to 20): keep reading pages until a page is empty or
  shorter than page_limit, or you may miss items.
- Act only on what the task asks; do not change anything else. Do not ask for confirmation; decide yourself.
- After complete_task, reply with a one-line summary and no tool call."""


def _schema(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": desc,
                                             "parameters": {"type": "object", "properties": props,
                                                            "required": required}}}


TOOL_SCHEMAS = [
    _schema("list_apps", "List the available apps with one-line descriptions.", {}, []),
    _schema("list_apis", "List the APIs of one app with one-line descriptions.",
            {"app": {"type": "string", "description": "app name, e.g. spotify"}}, ["app"]),
    _schema("show_api_doc", "Show one API's documentation: parameters (name, type, required, default) and the "
            "response schema.", {"app": {"type": "string"}, "api": {"type": "string"}}, ["app", "api"]),
    _schema("call_api", "Make exactly one API call in the world and return its JSON response (or an error).",
            {"app": {"type": "string", "description": "app name, e.g. spotify"},
             "api": {"type": "string", "description": "API name, e.g. login"},
             "args": {"type": "object", "description": "the API's parameters as a JSON object, e.g. "
                      "{\"username\": \"...\", \"password\": \"...\"}"}}, ["app", "api"]),
    _schema("complete_task", "Mark the task as finished (supervisor.complete_task). Give `answer` only when the "
            "task asks for information.",
            {"answer": {"type": ["string", "number", "null"], "description": "the requested answer, if any"},
             "status": {"type": "string", "enum": ["success", "fail"]}}, []),
]


# ================================================================================================ action keys
def to_call(name: str, args: dict[str, Any]) -> tuple[str, str, dict[str, Any]] | None:
    """Primitive action -> (app, api, api args), or None when it is not an API call."""
    args = dict(args or {})
    if name == "call_api":
        inner = args.get("args")
        if isinstance(inner, str):
            try:
                inner = json.loads(inner) if inner.strip() else {}
            except ValueError:
                pass
        return str(args.get("app", "")), str(args.get("api", "")), inner if isinstance(inner, dict) else {"args": inner}
    if name == "list_apps":
        return "api_docs", "show_app_descriptions", {}
    if name == "list_apis":
        return "api_docs", "show_api_descriptions", {"app_name": args.get("app", args.get("app_name"))}
    if name == "show_api_doc":
        return "api_docs", "show_api_doc", {"app_name": args.get("app", args.get("app_name")),
                                            "api_name": args.get("api", args.get("api_name"))}
    if name == "complete_task":
        a = {"status": args.get("status") or "success"}
        if args.get("answer") not in (None, ""):
            a["answer"] = args["answer"]
        return "supervisor", "complete_task", a
    if "." in name:
        app, _, api = name.partition(".")
        return app, api, args
    return None


def action_key(name: str, args: dict[str, Any]) -> str:
    c = to_call(name, args)
    return f"{c[0]}.{c[1]}" if c else name


def is_write(name: str, args: dict[str, Any]) -> bool:
    c = to_call(name, args)
    if c is None:
        return True
    return docs.is_write_key(f"{c[0]}.{c[1]}")


def wm_action(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """(world-model action key, world-model args): ``"<app>.<api>"`` and the API's own arguments (access tokens
    dropped: a credential, not a state feature)."""
    c = to_call(name, args)
    if c is None:
        return name, dict(args or {})
    return f"{c[0]}.{c[1]}", {k: v for k, v in c[2].items() if not docs.TOKEN_RE.search(str(k))}


# ================================================================================================ the world process
class WorldProcess:
    """A JSON-lines client for one ``worker.py`` process (one world)."""

    def __init__(self, *, python: str | None = None, log_dir: Path | None = None, timeout_s: float = 300.0):
        ensure_run_root()
        env = dict(os.environ)
        env["APPWORLD_ROOT"] = str(RUN_ROOT)
        env["PYTHONPATH"] = str(SRC_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.pop("DEEPSEEK_API_KEY", None)                     # the world needs no credentials
        env.pop("OPENROUTER_API_KEY", None)
        log_dir = log_dir or (OUT_ROOT / "logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"worker_{uuid.uuid4().hex[:8]}.log"
        self._log = open(self.log_path, "w")
        self.proc = subprocess.Popen([python or appworld_python(), "-m", "swm2.appworld.worker"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                     cwd=str(RUN_ROOT), env=env, text=True, bufsize=1)
        self.timeout_s = timeout_s
        self._lock = threading.Lock()

    def request(self, op: str, **kw: Any) -> dict[str, Any]:
        with self._lock:
            if self.proc.poll() is not None:
                raise RuntimeError(f"world process exited ({self.proc.returncode}); log {self.log_path}")
            self.proc.stdin.write(json.dumps({"op": op, **kw}) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"world process gave no reply to {op!r}; log {self.log_path}")
        rep = json.loads(line)
        if rep.get("fatal"):
            if "ReservedTaskError" in rep.get("error", ""):
                raise ReservedTaskError(rep["error"])
            raise RuntimeError(f"world error on {op!r}: {rep.get('error')}")
        return rep

    def close(self) -> None:
        try:
            if self.proc.poll() is None:
                self.request("close")
                self.proc.wait(timeout=30)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        finally:
            self._log.close()


class AppWorldEnv:
    """One AppWorld task instance as a ``ToolEnvironment`` (``tool_schemas``, ``execute``). Development ids only."""

    def __init__(self, task_id: str, *, experiment: str | None = None, python: str | None = None,
                 keep_outputs: bool = False, obs_limit: int = OBS_LIMIT,
                 audit_path: str | Path | None = None) -> None:
        self.task_id = require_dev(task_id)
        self.experiment = experiment or f"swm2_{uuid.uuid4().hex[:10]}"
        self.python = python
        self.keep_outputs = keep_outputs
        self.obs_limit = obs_limit
        self.audit_path = Path(audit_path) if audit_path else AUDIT_DIR / "evaluations.jsonl"
        self.completed = False
        self.n_calls = 0
        self._proc: WorldProcess | None = None
        self.info: dict[str, Any] = {}
        self._open()

    # ------------------------------------------------------------------------------------------ lifecycle
    def _open(self) -> None:
        self._proc = WorldProcess(python=self.python)
        rep = self._proc.request("open", task_id=self.task_id, experiment=self.experiment)
        self.info = {k: rep.get(k) for k in ("instruction", "datetime", "supervisor")}
        self.output_dir = rep.get("output_dir", "")
        self.completed = False
        self.n_calls = 0

    def reset(self) -> "AppWorldEnv":
        """A fresh world for the same task (new process, pristine databases)."""
        self.close()
        self._open()
        return self

    def close(self) -> None:
        if self._proc is not None:
            self._proc.close()
            self._proc = None
        if not self.keep_outputs:
            shutil.rmtree(RUN_ROOT / "experiments" / "outputs" / self.experiment, ignore_errors=True)

    def __enter__(self) -> "AppWorldEnv":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort (validators may drop instances unclosed)
        try:
            if self._proc is not None:
                self._proc.proc.kill()
                self._proc._log.close()
                self._proc = None
            if not self.keep_outputs:
                shutil.rmtree(RUN_ROOT / "experiments" / "outputs" / self.experiment, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------------------------------ agent side
    def tool_schemas(self) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(s)) for s in TOOL_SCHEMAS]

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        c = to_call(name, args)
        if c is None:
            return False, f"Error: unknown tool {name!r}; tools: {', '.join(TOOL_NAMES)}"
        app, api, a = c
        if name in ("list_apis", "show_api_doc") and not a.get("app_name"):
            return False, "Error: give the app name (and the api name for show_api_doc)."
        if name == "call_api" and (not app or not api):
            return False, "Error: call_api needs app and api, e.g. call_api(app='spotify', api='login', args={...})"
        rep = self._proc.request("call", app=app, api=api, args=a)
        self.n_calls += 1
        ok, obs = bool(rep.get("ok")), str(rep.get("obs", ""))
        if ok and app == "supervisor" and api == "complete_task":
            self.completed = True
            obs = obs + "\nTask marked as complete. Reply with a one-line summary and no tool call."
        if len(obs) > self.obs_limit:
            obs = obs[:self.obs_limit] + f"...[truncated {len(obs) - self.obs_limit} chars]"
        return ok, obs

    # ------------------------------------------------------------------------------------------ harness side
    def task(self) -> Task:
        s = self.info.get("supervisor") or {}
        ctx = (f"My name is {s.get('first_name')} {s.get('last_name')}. My personal email is {s.get('email')} and "
               f"my phone number is {s.get('phone_number')}.")
        return Task(id=self.task_id, instruction=f"Task: {self.info.get('instruction', '')}", domain="appworld",
                    context=ctx, meta={"system": SYSTEM_PROMPT, "ref": self.task_id})

    def evaluate(self, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        """{success, score} only; the full report is appended to ``audit_path`` by the world process."""
        rep = self._proc.request("evaluate", audit_path=str(self.audit_path), meta=meta or {})
        return {"success": bool(rep["success"]), "score": float(rep["score"])}

    def save_state(self, state_id: str | None = None) -> str:
        return str(self._proc.request("save_state", state_id=state_id)["state_id"])

    def load_state(self, state_id: str) -> None:
        self._proc.request("load_state", state_id=state_id)

    def loads(self) -> list[dict[str, Any]]:
        """Every Task/GroundTruth load the world process made (hygiene check)."""
        return list(self._proc.request("loads")["loads"])


# ================================================================================================ DevEnvironment
class AppWorldDev:
    """``swm2.envs.protocol.DevEnvironment`` over AppWorld train + dev (development ids only)."""

    name = "appworld"
    obs_limit = 6000

    def __init__(self, refs: list[str] | None = None, *, split: str | None = None, python: str | None = None,
                 keep_outputs: bool = False, audit_path: str | Path | None = None) -> None:
        refs = list(refs) if refs is not None else list(dev_ids(split))
        for r in refs:
            require_dev(r)
        self.refs = refs
        self.python = python
        self.keep_outputs = keep_outputs
        self.audit_path = audit_path

    def task_refs(self) -> list[str]:
        return list(self.refs)

    def make(self, ref: str, t: int = 0) -> tuple[AppWorldEnv, Task]:
        env = AppWorldEnv(ref, python=self.python, keep_outputs=self.keep_outputs, audit_path=self.audit_path)
        task = env.task()
        task.meta["t"] = t
        return env, task

    def evaluate(self, ref: str, env: AppWorldEnv, episode: Any = None):
        from swm2.envs.protocol import scalar_feedback
        try:
            r = env.evaluate(meta={"ref": ref})
        except Exception:  # noqa: BLE001 -- an evaluator crash counts as a failure
            return scalar_feedback(False, 0.0)
        return scalar_feedback(r["success"], r["score"])

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return wm_action(name, args)

    def is_read(self, key: str) -> bool:
        return not docs.is_write_key(key)

    def scope(self, task: Task) -> str:
        return "appworld/tasks"


__all__ = ["AppWorldEnv", "AppWorldDev", "WorldProcess", "TOOL_SCHEMAS", "TOOL_NAMES", "TOOL_KEYS", "SYSTEM_PROMPT",
           "to_call", "action_key", "is_write", "wm_action", "ReservedTaskError"]
