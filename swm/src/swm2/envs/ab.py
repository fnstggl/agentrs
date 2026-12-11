"""AutomationBench DEVELOPMENT tasks as a step-level environment for SWM v2 (zapier/AutomationBench v1.0.6 @ 4a8e106,
MIT), through the frozen v1 adapter (``swm.adapters.automationbench.ABEnv``: world construction, the three upstream
agent tools, the upstream rubric). Must run in the AutomationBench venv (Python 3.13) with ``PYTHONPATH=src``; the
action-key mapping below is pure Python and importable anywhere.

Hold-out discipline (P2 brief; ``archaeology/raw/P2_env/ab_reservation.json`` + ``..._amendment_1.json``):
* development = ``AB_DEV`` plus the 13 names the amendment moved out of ``AB_HO_APPS``; everything in ``AB_HO_ID`` /
  ``AB_HO_APPS`` (minus those 13) is reserved;
* ``dev_rows`` reads each dataset row's ``task_name`` with a regular expression on the raw ``info`` text and drops a
  reserved or unknown name BEFORE the row is parsed (the upstream loader returns all rows of a domain; nothing of a
  reserved row is parsed, kept or returned). The v1 ``AutomationBenchAdapter.make`` is NOT used because it parses
  every row of a domain;
* ``ABDev.make`` refuses any name that is not a development task.

Feedback protocol: scalar only -- ``success`` = upstream ``task_completed_correctly``, ``score`` = upstream
``partial_credit`` (exactly what the v1 adapter gives the v1 learner). The rubric, its assertions and the world state
are evaluator-side and never reach the learner.

World-model action keys (``ab_action_key``; documented mapping)
----------------------------------------------------------------
The executor has three tools; the world model needs actions at the level of API endpoints:

* ``api_fetch(method, url, params, body)`` -> ``"<method>_<service>/<route>"`` with
  - ``<method>`` lower case (``get_`` is one of the world model's read prefixes, so GETs are reads and every other
    method is a write -- ``swm2.wm.features.is_read_action``);
  - ``<service>``: the registered-domain label of the host (``app.asana.com`` -> ``asana``,
    ``yoursubdomain.freshdesk.com`` -> ``freshdesk``), except on ``googleapis.com`` where the sub-domain names the
    service (``gmail.googleapis.com`` -> ``gmail``; ``www.googleapis.com`` -> ``googleapis``);
  - ``<route>``: the URL path with identifier segments replaced by ``{id}``. A segment is an identifier when it has
    a digit (but is not a version such as ``v1``, ``v3``, ``1.0``, ``3``), an ``_``, ``@``, a space or ``!``, is
    longer than 24 characters, or is ``me``. A Google-style custom verb survives: ``Sheet1!A1:append`` ->
    ``{id}:append``. Query strings are dropped.
  - Example: ``GET https://gmail.googleapis.com/gmail/v1/users/me/messages/msg_fac_011`` ->
    ``get_gmail/gmail/v1/users/{id}/messages/{id}``.
* ``api_search(query)`` -> ``search_api`` (a read); ``base64_encode(text)`` -> ``get_base64`` (pure, a read).
* World-model args: ``service`` and ``method`` (so rules can generalise across the routes of one service, e.g.
  ``args.service = "hubapi"``), ``params`` and ``body`` parsed from their JSON strings into objects (so their
  fields become ``args.params.*`` / ``args.body.*`` features), plus the path identifiers as ``args.path.p0``,
  ``p1``, ... The raw URL is dropped (the key carries the route).
"""
from __future__ import annotations

import functools
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from swm.agent import Task

from .protocol import Feedback, scalar_feedback

TRACK_ROOT = Path(__file__).resolve().parents[3]
RESERVATION = TRACK_ROOT / "archaeology" / "raw" / "P2_env" / "ab_reservation.json"
AMENDMENT = TRACK_ROOT / "archaeology" / "raw" / "P2_env" / "ab_reservation_amendment_1.json"
AB_ROOT = Path(os.environ.get("SWM_AB_ROOT", "/home/user/swm_ext/AutomationBench"))
_NAME_RE = re.compile(r'"task_name"\s*:\s*"([^"]+)"')
_VERSION_RE = re.compile(r"^(v\d+(\.\d+)*|\d{1,2}(\.\d+)?)$")
_CUSTOM_VERB = re.compile(r"^(.*?)(:[A-Za-z][A-Za-z]*)$")


class ReservedTaskError(PermissionError):
    pass


# ================================================================================================ dev split
@functools.lru_cache(maxsize=1)
def reservation() -> tuple[frozenset[str], frozenset[str]]:
    """(reserved names, development names)."""
    r = json.loads(RESERVATION.read_text())
    a = json.loads(AMENDMENT.read_text())
    moved = set(a["removed_from_AB_HO_APPS"])
    reserved = (set(r["AB_HO_ID"]) | set(r["AB_HO_APPS"])) - moved
    dev = (set(r["AB_DEV"]) | moved) - reserved
    return frozenset(reserved), frozenset(dev)


def is_dev(name: str) -> bool:
    reserved, dev = reservation()
    return name in dev and name not in reserved


def dev_task_names() -> list[str]:
    return sorted(reservation()[1])


@functools.lru_cache(maxsize=None)
def dev_rows(domain: str) -> dict[str, dict[str, Any]]:
    """Development rows of one domain: {task_name: {"prompt": [...], "info": {...}}}; reserved rows are dropped by
    name before their ``info`` is parsed."""
    if str(AB_ROOT) not in sys.path:
        sys.path.insert(0, str(AB_ROOT))
    from automationbench.domains import DOMAINS  # noqa: PLC0415 -- AB venv only
    out = {}
    for row in DOMAINS[domain]():
        raw = row["info"]
        m = _NAME_RE.search(raw) if isinstance(raw, str) else None
        if not m or not is_dev(m.group(1)):
            continue  # reserved or non-development: never parsed, never kept
        info = json.loads(raw)
        if info.get("task_name") != m.group(1) or not is_dev(info["task_name"]):
            continue
        out[info["task_name"]] = {"prompt": row["prompt"], "info": info}
    return out


# ================================================================================================ action keys
def _service(host: str) -> str:
    labels = [x for x in host.lower().split(".") if x]
    if len(labels) >= 2 and labels[-2] == "googleapis":
        return labels[0] if len(labels) >= 3 and labels[0] != "www" else "googleapis"
    if len(labels) >= 2:
        return labels[-2]
    return labels[0] if labels else "unknown"


def _is_id(seg: str) -> bool:
    if not seg:
        return False
    if _VERSION_RE.match(seg):
        return False
    if seg == "me" or len(seg) > 24:
        return True
    return bool(re.search(r"[0-9_@ !]", seg))


def split_url(url: str) -> tuple[str, list[str]]:
    u = str(url or "").strip().split("?", 1)[0].split("#", 1)[0]
    u = re.sub(r"^[a-zA-Z]+://", "", u)
    host, _, path = u.partition("/")
    return host, [s for s in path.split("/") if s]


def normalise_route(url: str) -> tuple[str, list[str]]:
    """-> ("<service>/<route with {id}>", [identifier segments in order])."""
    host, segs = split_url(url)
    out, ids = [], []
    for s in segs:
        m = _CUSTOM_VERB.match(s)
        if m and _is_id(m.group(1)):
            out.append("{id}" + m.group(2))
            ids.append(m.group(1))
        elif _is_id(s):
            out.append("{id}")
            ids.append(s)
        else:
            out.append(s)
    return f"{_service(host)}/{'/'.join(out)}".rstrip("/"), ids


def _maybe_json(x: Any) -> Any:
    if isinstance(x, (dict, list)):
        return x
    if isinstance(x, str) and x.strip()[:1] in "{[":
        try:
            return json.loads(x)
        except json.JSONDecodeError:
            return x
    return x


def ab_action_key(name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Primitive AB tool call -> (world-model action key, world-model args). See the module docstring."""
    args = dict(args or {})
    if name == "api_search":
        return "search_api", {"query": str(args.get("query", ""))[:200]}
    if name == "base64_encode":
        return "get_base64", {}
    if name != "api_fetch":
        return name, args
    method = str(args.get("method") or "GET").strip().lower() or "get"
    route, ids = normalise_route(str(args.get("url", "")))
    wargs: dict[str, Any] = {"service": route.split("/", 1)[0], "method": method}
    if ids:
        wargs["path"] = {f"p{i}": v for i, v in enumerate(ids)}
    for k in ("params", "body"):
        v = _maybe_json(args.get(k))
        if v not in (None, "", {}, []):
            wargs[k] = v
    return f"{method}_{route}", wargs


AB_READ_METHODS = ("get", "head", "options")  # HTTP methods without side effects
AB_READ_TOOLS = ("search_api", "get_base64")  # api_search, base64_encode


def ab_is_read(key: str) -> bool:
    """Read-vs-write rule for AB world-model action keys, by HTTP method: ``api_fetch`` keys are
    ``<method>_<service>/<route>`` and are reads iff the method is GET, HEAD or OPTIONS; ``search_api`` and
    ``get_base64`` are reads; any other key (an unknown tool name) is a write."""
    if key in AB_READ_TOOLS:
        return True
    method, sep, rest = key.partition("_")
    return bool(sep and rest) and method in AB_READ_METHODS


# R2.0: AutomationBench's own executor protocol, applied to every condition (it is harness, not learning).
# Source: automationbench/scripts/eval.py (``--max-steps`` default 50: "model responses per task"; the sales system
# prompt says "~50 tool-using turns"); verifiers ``MultiTurnEnv.max_turns_reached`` is
# ``len(state["trajectory"]) >= max_turns`` with one trajectory step per model response, ``ToolEnv.env_response``
# executes every tool call of a response (parallel calls cost one turn, no action cap), and the rollout loop checks
# the stop condition before the next ``env_response``, so the tool calls of the 50th response are not executed.
AB_PROTOCOL: dict[str, Any] = {"max_turns": 50, "max_actions": 0, "execute_final_turn": False,
                               "source": "automationbench scripts/eval.py max_turns=50; verifiers MultiTurnEnv"}

# R2.6: dev tasks with a scored assertion no trajectory can pass. Their ``slack_message_exists`` check passes a
# channel *name* where upstream compares ``msg.channel_id`` (archaeology/P2_diagnosis_live_AE.md §0). They stay in
# every stream and probe set (the grader is not modified); reports flag them. Known from the 112 sales episodes of
# live A/E only; other apps were not checked.
AB_UNSATISFIABLE_DEV_TASKS = frozenset({
    "sales.champion_change_alert", "sales.chatgpt_email_sentiment_routing", "sales.full_sales_cycle_orchestrator",
    "sales.zoom_regional_webinar_coordinator"})


def ab_task_flags(ref: str) -> list[str]:
    """Report flags of a dev task (never a reason to exclude it)."""
    return ["unsatisfiable_slack_channel_check"] if ref in AB_UNSATISFIABLE_DEV_TASKS else []


# ================================================================================================ environment
class ABDev:
    """AutomationBench development tasks (AB venv only)."""

    name = "automationbench"
    obs_limit = 6000
    protocol = AB_PROTOCOL  # executor budget under the benchmark's own protocol (SWMConfig may override)

    def __init__(self, refs: list[str] | None = None) -> None:
        refs = list(refs) if refs is not None else dev_task_names()
        bad = [r for r in refs if not is_dev(r)]
        if bad:
            raise ReservedTaskError(f"not development tasks (reserved or unknown): {bad[:5]}")
        self.refs = refs

    def task_refs(self) -> list[str]:
        return list(self.refs)

    def row(self, ref: str) -> dict[str, Any]:
        if not is_dev(ref):
            raise ReservedTaskError(f"{ref!r} is not an AutomationBench development task")
        rows = dev_rows(ref.split(".", 1)[0])
        if ref not in rows:
            raise KeyError(f"development task {ref!r} not found")
        return rows[ref]

    def make(self, ref: str, t: int = 0) -> tuple[Any, Task]:
        from swm.adapters.automationbench import ABEnv  # noqa: PLC0415 -- AB venv only
        row = self.row(ref)
        system = next((m["content"] for m in row["prompt"] if m["role"] == "system"), "")
        user = "\n\n".join(m["content"] for m in row["prompt"] if m["role"] == "user")
        env = ABEnv(row["info"])
        task = Task(id=ref, instruction=user, domain=ref.split(".", 1)[0],
                    meta={"ref": ref, "t": t, "system": system + "\n\nWhen you have finished, reply with a short "
                                                                  "summary and no tool call."})
        return env, task

    def evaluate(self, ref: str, env: Any, episode: Any = None) -> Feedback:
        from automationbench.rubric import partial_credit, task_completed_correctly  # noqa: PLC0415
        st = env.state()
        try:  # same order as the v1 adapter: task_completed_correctly reads the value partial_credit caches
            score = float(partial_credit(st))
            ok = bool(task_completed_correctly(st))
        except Exception:  # noqa: BLE001 -- a grader crash counts as a failure
            return scalar_feedback(False, 0.0)
        return scalar_feedback(ok, score)

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return ab_action_key(name, args)

    @staticmethod
    def is_read(key: str) -> bool:
        return ab_is_read(key)

    def scope(self, task: Task) -> str:
        return f"ab/{task.domain or 'misc'}"
