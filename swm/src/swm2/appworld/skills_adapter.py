"""AppWorld for the skill pipeline (``swm2.skills.envs.SkillEnv``): development tasks only.

The same protocol as ``swm2.skills.ab.ABSkillEnv``, so discovery, the static gate and L1/L2 replay run unchanged:

* ``make(ref)``              -- a FRESH world (own process, pristine databases) and its ``swm.agent.Task``;
* ``catalogue()``            -- one entry per documented API, id ``tool:<app>.<api>`` (plus the discovery tools),
                                from the API docs the agent reads through the ``api_docs`` app;
* ``action_key`` / ``is_write`` / ``normalize_request`` -- ``"<app>.<api>"``; reads/writes from the docs; the
                                request is the API's own arguments, canonical (``call_api(app, api, args)`` and the
                                direct alias ``"<app>.<api>"`` normalise identically); access tokens are replaced by
                                the account they authorise (``token_label``: token text varies with the world's RNG
                                state). Consequence for discovery: a write's data-flow slice no longer reaches the
                                login that produced its token (login is discovered as its own unit);
* ``readback_probes``        -- agent-visible read-backs derived from the docs (``docs.ReadbackRule``): created ids
                                read with ``show_<x>``, same-path GETs for updates, absence after deletes, membership
                                for nested collections, token validity after ``login``. Every other write is
                                confirmed only by request equivalence (``has_readback`` False);
* ``audit_snapshot`` / ``audit_diff`` -- PRIVILEGED, audit channel only: the world's saved database change log.

Skill dialect on AppWorld: an API is a plain tool named ``"<app>.<api>"`` --
``call("spotify.login", username=u, password=p)`` -- so the gate's ``tools`` check resolves it against the
catalogue and the broker grants it by exact key. ``call_api`` itself is NOT a skill tool (it would be a blanket
capability over every API); ``tool_names()`` omits it, so the gate rejects a skill that uses it.
"""
from __future__ import annotations

import json
import weakref
from pathlib import Path
from typing import Any

from swm.agent import Task
from swm2.skills.catalogue import Catalogue, CatalogueEntry
from swm2.skills.envs import BaseSkillEnv, ReadbackProbe
from swm2.skills.equivalence import norm_value

from . import docs
from .env import SYSTEM_PROMPT, TOOL_KEYS, AppWorldEnv, action_key, is_write, to_call
from .splits import AW_DATA, require_dev

DISCOVERY_TOOLS = ("list_apps", "list_apis", "show_api_doc")
ACTION_CONTRACT = """- Environment actions on AppWorld: each documented API is a tool named "<app>.<api>", called with the
  API's parameters as keyword arguments, e.g. `call("spotify.login", username=email, password=pw)` or
  `call("spotify.show_playlist", playlist_id=pid, access_token=token)`. `call` returns the parsed JSON response and
  raises ToolError on failure. Get access tokens with "<app>.login" (passwords: "supervisor.show_account_passwords")."""


def _obs_json(obs: Any) -> Any:
    if isinstance(obs, (dict, list)):
        return obs
    try:
        return json.loads(obs)
    except (TypeError, ValueError):
        return None


def token_label(token: Any) -> str:
    """A session token as the account it authorises: ``<access_token:<sub>>`` from the JWT payload the agent
    received (decoded, not verified). Login draws the token's expiry from the world's RNG, so the token text depends
    on how many random draws happened before (other logins, other APIs); two requests made for the same account are
    the same request whatever the token text."""
    import base64
    try:
        payload = str(token).split(".")[1]
        sub = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))["sub"]
        return f"<access_token:{sub}>"
    except Exception:  # noqa: BLE001 -- not a JWT
        return "<access_token>"


def _canon(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    return x


def _id_values(x: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(x, dict):
        for k, v in x.items():
            if (k == "id" or str(k).endswith("_id")) and isinstance(v, (int, str)) and not isinstance(v, bool):
                out.add(str(v))
            else:
                out |= _id_values(v)
    elif isinstance(x, list):
        for v in x:
            out |= _id_values(v)
    return out


def fields_match(request: dict[str, Any], response: Any, skip: set[str] = frozenset()) -> bool:
    """Every request field (not a token, not ``skip``, not None) that the read returns has the requested value."""
    if not isinstance(response, dict):
        return False
    for k, v in request.items():
        if k in skip or docs.TOKEN_RE.search(k) or v is None or k not in response:
            continue
        if norm_value(v) != norm_value(response[k]):
            return False
    return True


class AppWorldSkillEnv(BaseSkillEnv):
    name = "appworld"
    fetch_tool = None

    def __init__(self, *, python: str | None = None) -> None:
        self.python = python
        self._cat: Catalogue | None = None
        self._open: "weakref.WeakSet[AppWorldEnv]" = weakref.WeakSet()

    # -------------------------------------------------------------------------------------------- instances
    def make(self, instance_ref: str) -> tuple[AppWorldEnv, Task]:
        env = AppWorldEnv(require_dev(instance_ref), python=self.python)
        self._open.add(env)
        return env, env.task()

    def close_all(self) -> None:
        for e in list(self._open):
            e.close()

    def instruction(self, instance_ref: str) -> str:
        spec = json.loads((AW_DATA / "tasks" / require_dev(instance_ref) / "specs.json").read_text())
        return f"Task: {spec['instruction']}"

    def tool_names(self) -> list[str]:
        return sorted(docs.load_docs()) + list(DISCOVERY_TOOLS) + ["complete_task"]

    action_contract = ACTION_CONTRACT

    # -------------------------------------------------------------------------------------------- catalogue
    def catalogue(self) -> Catalogue:
        if self._cat is None:
            ents = []
            for key, d in sorted(docs.load_docs().items()):
                ents.append(CatalogueEntry(f"tool:{key}", d.method, f"appworld{d.path}", d.param_names,
                                           [], d.description, "", d.app))
            fields = {"list_apps": [], "list_apis": ["app"], "show_api_doc": ["app", "api"]}
            for t in DISCOVERY_TOOLS:
                ents.append(CatalogueEntry(f"tool:{t}", "GET", t, fields[t],
                                           description=f"discovery tool -> {TOOL_KEYS[t]}"))
            ents.append(CatalogueEntry("tool:complete_task", "POST", "complete_task", ["answer", "status"],
                                       description="-> supervisor.complete_task"))
            self._cat = Catalogue(ents)
        return self._cat

    # -------------------------------------------------------------------------------------------- requests
    def action_key(self, action: str, args: dict[str, Any]) -> str:
        return action_key(action, args)

    def is_write(self, action: str, args: dict[str, Any]) -> bool:
        return is_write(action, args)

    def normalize_request(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        c = to_call(action, args)
        if c is None:
            return {"key": action, "action": action, "args": _canon(dict(args or {}))}
        key = f"{c[0]}.{c[1]}"
        a = {k: (token_label(v) if docs.TOKEN_RE.search(str(k)) else v)
             for k, v in docs.coerce_args(c[0], c[1], c[2]).items()}
        return {"key": key, "action": key, "args": _canon(a)}

    def has_readback(self, catalogue_id: str) -> bool:
        key = catalogue_id.split(":", 1)[1] if catalogue_id.startswith("tool:") else catalogue_id
        return docs.readback_rule(key) is not None

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        c = to_call(action, args)
        if c is None:
            return []
        app, api, a = c[0], c[1], docs.coerce_args(c[0], c[1], c[2])
        rule = docs.readback_rule(f"{app}.{api}")
        if rule is None:
            return []
        res = _obs_json(obs)
        g = docs.load_docs()[rule.get_key]
        token = {k: v for k, v in a.items() if k == "access_token"}
        gtok = token if "access_token" in g.param_names else {}
        if rule.kind == "token":
            tok = res.get("access_token") if isinstance(res, dict) else None
            if not tok:
                return []
            return [ReadbackProbe(f"{app}.token", rule.get_key, {"access_token": tok},
                                  f"the token returned by {app}.login authorises {rule.get_key}",
                                  lambda ok, o: ok)]
        if rule.kind == "created-id":
            new_id = res.get(rule.id_field) if isinstance(res, dict) else None
            if new_id is None:
                return []
            return [ReadbackProbe(f"{rule.get_key}:{new_id}", rule.get_key, {rule.get_id_param: new_id, **gtok},
                                  f"the created {rule.id_field[:-3]} exists with the requested fields",
                                  lambda ok, o, req=dict(a): ok and fields_match(req, _obs_json(o)))]
        req_params = {p: a[p] for p in docs._required(g) if p in a}
        if rule.kind in ("same-path", "deleted"):
            if rule.kind == "deleted":
                return [ReadbackProbe(f"{rule.get_key}:{req_params}", rule.get_key, {**req_params, **gtok},
                                      f"the deleted item can no longer be read with {rule.get_key}",
                                      lambda ok, o: not ok)]
            return [ReadbackProbe(f"{rule.get_key}:{req_params}", rule.get_key, {**req_params, **gtok},
                                  f"{rule.get_key} shows the written fields",
                                  lambda ok, o, req=dict(a), sk=set(req_params): ok and
                                  fields_match(req, _obs_json(o), sk))]
        if rule.kind == "member":
            child = a.get(rule.id_field)
            if child is None:
                return []
            want = not api.startswith(("remove", "delete", "unlike", "unfollow"))
            return [ReadbackProbe(f"{rule.get_key}:{req_params}", rule.get_key, {**req_params, **gtok},
                                  f"{rule.id_field}={child} is {'' if want else 'no longer '}listed by {rule.get_key}",
                                  lambda ok, o, ch=str(child), w=want: ok and ((ch in _id_values(_obs_json(o))) == w))]
        return []

    # -------------------------------------------------------------------------------------------- AUDIT ONLY
    def audit_snapshot(self, env: AppWorldEnv) -> dict[str, list[str]]:
        """PRIVILEGED harness view: the world's saved database change log per app. Audit channel only."""
        out: dict[str, list[str]] = {}
        d = Path(getattr(env, "output_dir", "") or "/nonexistent") / "dbs"
        for f in sorted(d.glob("*.jsonl")):
            lines = [x for x in f.read_text().splitlines() if x.strip()]
            if lines:
                out[f.stem] = sorted(lines)
        return out

    def audit_diff(self, before: Any, after: Any) -> dict[str, Any]:
        import collections
        out = {}
        for p in sorted(set(before or {}) | set(after or {})):
            ca, cb = collections.Counter((before or {}).get(p, [])), collections.Counter((after or {}).get(p, []))
            add, rem = list((cb - ca).elements()), list((ca - cb).elements())
            if add or rem:
                out[p] = {"added": len(add), "removed": len(rem), "added_all": add, "removed_all": rem}
        return out


__all__ = ["AppWorldSkillEnv", "fields_match", "ACTION_CONTRACT", "DISCOVERY_TOOLS", "SYSTEM_PROMPT"]
