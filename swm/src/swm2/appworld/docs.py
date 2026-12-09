"""AppWorld's public API documentation as an agent-visible catalogue (read from ``data/api_docs/standard`` at run
time; nothing of it is stored in the repository).

The same documentation is what an AppWorld agent reads through the ``api_docs`` app (``show_app_descriptions``,
``show_api_descriptions``, ``show_api_doc``). From it this module derives, LLM-free:

* the action key of a call: ``"<app>.<api>"`` (``action_key``);
* read / write classification (``is_write``), by HTTP method, with two documented corrections:
  - a GET whose parameters include ``download_to_file_path`` writes a file into the ``file_system`` app
    (``*.download_*_receipt``, ``gmail.download_attachment`` ...): a write;
  - a POST whose name is a read verb (``show_*`` / ``search_*``; e.g. ``splitwise.show_person_balance``): a read;
* the read-back rules for writes (``readback_rule``), see ``ReadbackRule``;
* argument coercion from the documented parameter types (``coerce_args``), and ``match_route`` (method + concrete
  path -> api and path parameters) used to map recorded requests to API calls.
"""
from __future__ import annotations

import dataclasses
import functools
import json
import re
from pathlib import Path
from typing import Any

from .splits import AW_DATA

READ_NAME_PREFIXES = ("show_", "search_")
DOWNLOAD_PARAM = "download_to_file_path"
TOKEN_RE = re.compile(r"(^|_)access_token$")


@dataclasses.dataclass(frozen=True)
class Param:
    name: str
    type: str
    required: bool
    default: Any = None
    description: str = ""


@dataclasses.dataclass(frozen=True)
class ApiDoc:
    app: str
    api: str
    method: str
    path: str
    description: str
    params: tuple[Param, ...]
    success_schema: Any = None

    @property
    def key(self) -> str:
        return f"{self.app}.{self.api}"

    @property
    def param_names(self) -> list[str]:
        return [p.name for p in self.params]

    @property
    def path_params(self) -> list[str]:
        return re.findall(r"\{([^}]+)\}", self.path)

    @property
    def is_write(self) -> bool:
        if self.method == "GET":
            return DOWNLOAD_PARAM in self.param_names
        return not self.api.startswith(READ_NAME_PREFIXES)

    @property
    def route_regex(self) -> re.Pattern[str]:
        return re.compile("^" + "".join(f"(?P<{p[1:-1]}>[^/]+)" if p.startswith("{") else re.escape(p)
                                       for p in re.split(r"(\{[^}]+\})", self.path)) + "/?$")


def docs_dir() -> Path:
    return AW_DATA / "api_docs" / "standard"


@functools.lru_cache(maxsize=1)
def load_docs() -> dict[str, ApiDoc]:
    """{"app.api": ApiDoc} for every documented API (457 in data v0.1.0)."""
    out: dict[str, ApiDoc] = {}
    for f in sorted(docs_dir().glob("*.json")):
        for api, d in json.loads(f.read_text()).items():
            params = tuple(Param(p["name"], str(p.get("type", "")), bool(p.get("required")), p.get("default"),
                                 str(p.get("description", ""))) for p in d.get("parameters") or [])
            schemas = d.get("response_schemas") or {}
            doc = ApiDoc(d.get("app_name", f.stem), d.get("api_name", api), str(d["method"]).upper(), d["path"],
                         d.get("description", ""), params, schemas.get("success"))
            out[doc.key] = doc
    return out


def apps() -> list[str]:
    return sorted({d.app for d in load_docs().values()})


def doc(app: str, api: str) -> ApiDoc | None:
    return load_docs().get(f"{app}.{api}")


def split_key(key: str) -> tuple[str, str]:
    app, _, api = key.partition(".")
    return app, api


def is_write_key(key: str) -> bool:
    d = load_docs().get(key)
    return True if d is None else d.is_write     # an undocumented call is treated as a write (conservative)


def match_route(method: str, path: str) -> tuple[ApiDoc, dict[str, str]] | None:
    """A recorded request (method, concrete path) -> (api doc, path parameters)."""
    m = method.upper()
    p = "/" + path.split("?", 1)[0].lstrip("/")
    hits = []
    for d in load_docs().values():
        if d.method != m:
            continue
        r = d.route_regex.match(p)
        if r:
            hits.append((len(d.path_params), d, r.groupdict()))
    if not hits:
        return None
    hits.sort(key=lambda h: h[0])                 # a literal segment beats a parameter (/x/exists vs /x/{id})
    return hits[0][1], hits[0][2]


def _coerce(v: Any, typ: str) -> Any:
    if not isinstance(v, str):
        return v
    t = typ.lower()
    try:
        if t == "integer" and re.fullmatch(r"[-+]?\d+", v.strip()):
            return int(v)
        if t == "number" and re.fullmatch(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?", v.strip()):
            return float(v)
        if t == "boolean" and v.strip().lower() in ("true", "false"):
            return v.strip().lower() == "true"
        if t in ("list", "array", "dict", "object") and v.strip()[:1] in "[{":
            return json.loads(v)
    except ValueError:
        return v
    return v


def coerce_args(app: str, api: str, args: dict[str, Any]) -> dict[str, Any]:
    d = doc(app, api)
    if d is None:
        return dict(args)
    types = {p.name: p.type for p in d.params}
    return {k: _coerce(v, types.get(k, "")) for k, v in args.items()}


# ------------------------------------------------------------------------------------------------ read-back rules
@dataclasses.dataclass(frozen=True)
class ReadbackRule:
    """How a write's effect can be read back through a documented GET (agent-visible), derived from the docs.

    kinds:
    * ``created-id``  -- a POST whose success response has a ``<x>_id``; read it back with the GET ``show_<x>``
      (or the GET whose single path parameter is named ``<x>_id``); the request fields the GET returns must equal;
    * ``same-path``   -- a POST/PATCH on a path that also has a GET whose required parameters are all supplied by
      the write's own arguments (e.g. ``file_system.create_file`` -> ``show_file(file_path)``,
      ``update_playlist`` -> ``show_playlist(playlist_id)``); fields the GET returns must equal;
    * ``deleted``     -- a DELETE on such a path: the GET must now fail;
    * ``member``      -- a POST/DELETE on ``<parent GET path>/<collection>/{child}`` (e.g. ``add_song_to_playlist``
      -> ``show_playlist(playlist_id)``): the child id must (POST) / must not (DELETE) appear as an id in the read;
    * ``token``       -- ``<app>.login``: the returned token must authorise ``<app>.show_account``.
    """
    kind: str
    get_key: str
    id_field: str = ""                 # created-id: response field holding the new id; member: the child param
    get_id_param: str = ""             # created-id: the GET parameter that takes it


def _gets() -> list[ApiDoc]:
    return [d for d in load_docs().values() if d.method == "GET" and not d.is_write]


def _required(d: ApiDoc) -> list[str]:
    return [p.name for p in d.params if p.required and not TOKEN_RE.search(p.name)]


@functools.lru_cache(maxsize=None)
def readback_rule(key: str) -> ReadbackRule | None:
    d = load_docs().get(key)
    if d is None or not d.is_write:
        return None
    gets = [g for g in _gets() if g.app == d.app]
    names = set(d.param_names)
    if d.api == "login":
        acct = load_docs().get(f"{d.app}.show_account")
        return ReadbackRule("token", acct.key) if acct else None
    if d.method == "POST" and isinstance(d.success_schema, dict):
        ids = [k for k in d.success_schema if k.endswith("_id")]
        if len(ids) == 1:
            x = ids[0][:-3]
            cands = [g for g in gets if g.api == f"show_{x}" and len(g.path_params) == 1] or \
                    [g for g in gets if g.path == f"{d.path.rstrip('/')}/{{{ids[0]}}}"] or \
                    [g for g in gets if len(g.path_params) == 1 and g.path_params[0] == ids[0]
                     and g.path.endswith("{" + ids[0] + "}")]
            if len(cands) == 1:
                return ReadbackRule("created-id", cands[0].key, ids[0], cands[0].path_params[0])
    same = [g for g in gets if g.path == d.path and set(_required(g)) <= names and _required(g)]
    if len(same) == 1:
        return ReadbackRule("deleted" if d.method == "DELETE" else "same-path", same[0].key)
    if d.method in ("POST", "DELETE") and d.path_params:
        child = d.path_params[-1]
        if d.path.endswith("{" + child + "}"):
            parent_path = d.path.rsplit("/", 2)[0]
            par = [g for g in gets if g.path == parent_path and _required(g) and set(_required(g)) <= names - {child}]
            if len(par) == 1:
                return ReadbackRule("member", par[0].key, child)
    return None


def readback_table() -> dict[str, list[str]]:
    """Aggregate: write keys by read-back kind (or ``request-equivalence`` when there is none)."""
    out: dict[str, list[str]] = {}
    for k, d in sorted(load_docs().items()):
        if not d.is_write:
            continue
        r = readback_rule(k)
        out.setdefault(r.kind if r else "request-equivalence", []).append(k)
    return out


__all__ = ["Param", "ApiDoc", "load_docs", "apps", "doc", "split_key", "is_write_key", "match_route",
           "coerce_args", "ReadbackRule", "readback_rule", "readback_table", "TOKEN_RE", "READ_NAME_PREFIXES"]
