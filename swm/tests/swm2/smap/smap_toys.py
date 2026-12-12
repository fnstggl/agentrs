"""Two unfamiliar toy environments for the structural-map tests, plus map-less explorer policies.

* ``TrackrAPI`` -- an API environment with the 3-tool convention (``api_search`` docs, ``api_fetch`` calls) for a
  made-up service: projects, tasks, users. Record ids are drawn from the seed, so another seed = unseen ids.
  Hidden mechanics: a locked task cannot be closed; creating a task needs a title; PATCH status has an allowed set;
  ``flaky_search`` makes the one-step search fail 3 calls out of 4; ``retired_close`` (the drift switch) retires the
  close endpoint.
* ``ShopGUI`` -- a screen environment: ``look()``, ``click(control, ...)``, ``type(control, text)``; observations are
  the screen as JSON (title, fields, rows, controls). Hidden mechanics: refund only works on a shipped order; the
  cancel button is only shown on an open order; saving a note needs the note typed first.

Nothing here is given to the map: it sees only the calls and the observation strings.
"""
from __future__ import annotations

import json
import random
import re
from typing import Any, Callable

HOST = "https://api.trackr.test"
DOCS = [
    ("GET", "/v1/projects", "List all projects.", {}),
    ("GET", "/v1/projects/{project_id}", "Fetch one project.", {"project_id": "path"}),
    ("GET", "/v1/projects/{project_id}/tasks", "List the tasks of a project.", {"project_id": "path"}),
    ("GET", "/v1/users", "List users.", {}),
    ("GET", "/v1/users/{user_id}", "Fetch one user.", {"user_id": "path"}),
    ("GET", "/v1/tasks/{task_id}", "Fetch one task.", {"task_id": "path"}),
    ("GET", "/v1/search", "Search tasks by title.", {"q": "query"}),
    ("POST", "/v1/tasks", "Create a task in a project.", {"project_id": "body", "title": "body"}),
    ("PATCH", "/v1/tasks/{task_id}", "Update a task.", {"task_id": "path", "status": "body"}),
    ("POST", "/v1/tasks/{task_id}/close", "Close a task.", {"task_id": "path"}),
    ("DELETE", "/v1/tasks/{task_id}", "Delete a task.", {"task_id": "path"}),
]


def _schema(name: str, props: dict[str, str]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}}}}


class TrackrAPI:
    def __init__(self, seed: int = 0, *, flaky_search: bool = False, retired_close: bool = False) -> None:
        rng = random.Random(seed)
        ids = iter(rng.sample(range(100, 999), 40))
        self.users = {u["id"]: u for u in ({"id": f"usr_{next(ids)}", "name": n, "role": r}
                                           for n, r in (("Ada", "admin"), ("Bo", "member")))}
        uids = list(self.users)
        self.projects, self.tasks = {}, {}
        for pn in ("Apollo", "Borealis"):
            pid = f"prj_{next(ids)}"
            self.projects[pid] = {"id": pid, "name": pn, "owner_id": uids[0], "archived": False}
            for title, status in (("Draft spec", "open"), ("Legal review", "locked"), ("Ship it", "open")):
                tid = f"tsk_{next(ids)}"
                self.tasks[tid] = {"id": tid, "project_id": pid, "title": f"{title} {pn}", "status": status,
                                   "assignee_id": uids[1], "priority": rng.choice(["low", "high"])}
        self._ids = ids
        self.flaky_search, self.retired_close = flaky_search, retired_close
        self.n_search = 0
        self.calls = 0

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [_schema("api_search", {"query": "string"}),
                _schema("api_fetch", {"method": "string", "url": "string", "params": "string", "body": "string"})]

    @staticmethod
    def _err(code: int, msg: str) -> tuple[bool, str]:
        return False, json.dumps({"error": {"code": code, "message": msg}})

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        self.calls += 1
        if name == "api_search":
            q = set(re.findall(r"[a-z]+", str(args.get("query", "")).lower()))
            res = [{"id": f"trackr.{m.lower()}.{u}", "method": m, "description": d, "url": HOST + u,
                    "parameters": {k: {"type": "string", "required": True, "location": loc} for k, loc in ps.items()}}
                   for m, u, d, ps in DOCS if not q or q & set(re.findall(r"[a-z]+", (u + " " + d).lower()))]
            return True, json.dumps({"results": res})
        if name != "api_fetch":
            return False, f"unknown tool {name}"
        method = str(args.get("method", "GET")).upper()
        path = str(args.get("url", "")).replace(HOST, "").split("?")[0].strip("/").split("/")
        js = lambda x: (json.loads(x) if isinstance(x, str) and x else (x or {}))  # noqa: E731
        params, body = js(args.get("params")), js(args.get("body"))
        if path[:1] != ["v1"]:
            return self._err(404, "no such route")
        p = path[1:]
        if p == ["projects"] and method == "GET":
            return True, json.dumps({"projects": list(self.projects.values())})
        if len(p) == 2 and p[0] == "projects" and method == "GET":
            return (True, json.dumps(self.projects[p[1]])) if p[1] in self.projects else \
                self._err(404, f"project '{p[1]}' not found")
        if len(p) == 3 and p[0] == "projects" and p[2] == "tasks" and method == "GET":
            if p[1] not in self.projects:
                return self._err(404, f"project '{p[1]}' not found")
            return True, json.dumps({"tasks": [t for t in self.tasks.values() if t["project_id"] == p[1]]})
        if p == ["users"] and method == "GET":
            return True, json.dumps({"users": list(self.users.values())})
        if len(p) == 2 and p[0] == "users" and method == "GET":
            return (True, json.dumps(self.users[p[1]])) if p[1] in self.users else self._err(404, "user not found")
        if p == ["search"] and method == "GET":
            self.n_search += 1
            if self.flaky_search and self.n_search % 4 != 0:
                return self._err(503, "search backend unavailable")
            q = str(params.get("q", "")).lower()
            return True, json.dumps({"results": [t for t in self.tasks.values() if q in t["title"].lower()]})
        if p == ["tasks"] and method == "POST":
            if not body.get("title"):
                return self._err(422, "title is required")
            if body.get("project_id") not in self.projects:
                return self._err(422, "project_id is required")
            tid = f"tsk_{next(self._ids)}"
            self.tasks[tid] = {"id": tid, "project_id": body["project_id"], "title": body["title"], "status": "open",
                               "assignee_id": None, "priority": "low"}
            return True, json.dumps(self.tasks[tid])
        if len(p) >= 2 and p[0] == "tasks":
            t = self.tasks.get(p[1])
            if t is None:
                return self._err(404, f"task '{p[1]}' not found")
            if len(p) == 2 and method == "GET":
                return True, json.dumps(t)
            if len(p) == 2 and method == "PATCH":
                if body.get("status") not in ("open", "done"):
                    return self._err(422, "status must be one of: open, done")
                t["status"] = body["status"]
                return True, json.dumps(t)
            if len(p) == 3 and p[2] == "close" and method == "POST":
                if self.retired_close:
                    return self._err(410, "this endpoint was retired")
                if t["status"] == "locked":
                    return self._err(409, "task is locked")
                t["status"] = "done"
                return True, json.dumps(t)
        return self._err(404, "no such route")

    # ---- scripting helpers for tests (the "agent" side)
    def get(self, path: str, **params: Any) -> tuple[str, dict[str, Any]]:
        a: dict[str, Any] = {"method": "GET", "url": HOST + path}
        if params:
            a["params"] = json.dumps(params)
        return "api_fetch", a

    def send(self, method: str, path: str, **body: Any) -> tuple[str, dict[str, Any]]:
        a: dict[str, Any] = {"method": method, "url": HOST + path}
        if body:
            a["body"] = json.dumps(body)
        return "api_fetch", a

    def pid(self, name: str) -> str:
        return next(p["id"] for p in self.projects.values() if p["name"] == name)

    def tid(self, project: str, status: str = "open", nth: int = 0) -> str:
        return [t["id"] for t in self.tasks.values() if t["project_id"] == self.pid(project)
                and t["status"] == status][nth]


class ShopGUI:
    def __init__(self, seed: int = 0) -> None:
        rng = random.Random(1000 + seed)
        ids = iter(rng.sample(range(100, 999), 20))
        self.customers = {c["customer_id"]: c for c in ({"customer_id": f"c_{next(ids)}", "name": n, "vip": v}
                                                        for n, v in (("Kim", True), ("Lee", False)))}
        cids = list(self.customers)
        self.orders = {}
        for i, status in enumerate(("open", "shipped", "open", "shipped")):
            oid = f"o_{next(ids)}"
            self.orders[oid] = {"order_id": oid, "status": status, "customer_id": cids[i % 2],
                                "total": rng.choice([20, 55, 80]), "note": ""}
        self.screen: tuple[str, str | None] = ("home", None)
        self.typed = ""
        self.calls = 0

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [_schema("look", {}), _schema("click", {"control": "string", "order_id": "string",
                                                         "customer_id": "string"}),
                _schema("type", {"control": "string", "text": "string"})]

    def view(self, error: str = "") -> str:
        kind, rid = self.screen
        nav = lambda *xs: [{"id": x, "kind": "click", "label": f"Go to {x}"} for x in xs]  # noqa: E731
        d: dict[str, Any]
        if kind == "home":
            d = {"title": "Home", "fields": {}, "controls": nav("orders", "customers", "settings")}
        elif kind == "orders":
            d = {"title": "Orders", "fields": {"count": len(self.orders)},
                 "rows": [{"order_id": o["order_id"], "status": o["status"]} for o in self.orders.values()],
                 "controls": [{"id": "open_order", "kind": "click", "label": "Open an order", "params": ["order_id"]}]
                 + nav("home")}
        elif kind == "customers":
            d = {"title": "Customers", "fields": {"count": len(self.customers)},
                 "rows": [{"customer_id": c["customer_id"], "name": c["name"]} for c in self.customers.values()],
                 "controls": [{"id": "open_customer", "kind": "click", "label": "Open a customer",
                               "params": ["customer_id"]}] + nav("home")}
        elif kind == "order":
            o = self.orders[rid]
            ctl = nav("orders", "customer") + [
                {"id": "refund", "kind": "click", "label": "Refund this order"},
                {"id": "note", "kind": "type", "label": "Note text", "params": ["text"]},
                {"id": "save_note", "kind": "click", "label": "Save the note"}]
            if o["status"] == "open":
                ctl.append({"id": "cancel", "kind": "click", "label": "Cancel this order"})
            d = {"title": f"Order {rid}", "fields": dict(o), "controls": ctl}
        elif kind == "customer":
            d = {"title": f"Customer {rid}", "fields": dict(self.customers[rid]), "controls": nav("home", "orders")}
        else:
            d = {"title": "Settings", "fields": {"theme": "light"}, "controls": nav("home")}
        if error:
            d["error"] = error
        return json.dumps(d)

    def execute(self, name: str, args: dict[str, Any]) -> tuple[bool, str]:
        self.calls += 1
        kind, rid = self.screen
        ctl = args.get("control")
        avail = {c["id"]: c for c in json.loads(self.view())["controls"]}
        if name == "look":
            return True, self.view()
        if ctl not in avail or avail[ctl]["kind"] != name:
            return False, self.view(f"no control '{ctl}' on this screen")
        if name == "type":
            self.typed = str(args.get("text", ""))
            return True, self.view()
        if ctl in ("home", "orders", "customers", "settings"):
            self.screen, self.typed = (ctl, None), ""
        elif ctl == "open_order":
            if args.get("order_id") not in self.orders:
                return False, self.view("order_id is required")
            self.screen, self.typed = ("order", args["order_id"]), ""
        elif ctl == "open_customer":
            if args.get("customer_id") not in self.customers:
                return False, self.view("customer_id is required")
            self.screen = ("customer", args["customer_id"])
        elif ctl == "customer":
            self.screen = ("customer", self.orders[rid]["customer_id"])
        elif ctl == "cancel":
            self.orders[rid]["status"] = "cancelled"
        elif ctl == "refund":
            if self.orders[rid]["status"] != "shipped":
                return False, self.view("order is not shipped")
            self.orders[rid]["status"] = "refunded"
        elif ctl == "save_note":
            if not self.typed:
                return False, self.view("note is required")
            self.orders[rid]["note"], self.typed = self.typed, ""
        return True, self.view()

    def oid(self, status: str, nth: int = 0) -> str:
        return [o["order_id"] for o in self.orders.values() if o["status"] == status][nth]


def run_script(env: Any, script: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict, bool, str]]:
    """Execute a fixed call list (a past agent's trace) -> steps for ``swm2.smap.replay``."""
    out = []
    for action, args in script:
        ok, obs = env.execute(action, args)
        out.append((action, dict(args), ok, obs))
    return out


# ------------------------------------------------------------------------------------------------ training traces
def api_training(seed: int = 0, **kw: Any) -> list[tuple[str, list]]:
    """Three earlier episodes on one seed. None of them runs list-projects -> list-tasks -> close end to end."""
    e1 = TrackrAPI(seed, **kw)
    a, b = e1.pid("Apollo"), e1.pid("Borealis")
    ep1 = run_script(e1, [("api_search", {"query": "projects tasks"}), e1.get("/v1/projects"), e1.get(f"/v1/projects/{a}"),
                          e1.get(f"/v1/projects/{a}/tasks"), e1.get(f"/v1/tasks/{e1.tid('Apollo')}"),
                          e1.get("/v1/projects"), e1.get(f"/v1/projects/{b}/tasks"), e1.get("/v1/users"),
                          e1.get(f"/v1/users/{next(iter(e1.users))}")])
    e2 = TrackrAPI(seed, **kw)   # task ids are GIVEN here (as if named in the instruction): no listing first
    t_open, t_open2, t_lock = e2.tid("Apollo"), e2.tid("Apollo", nth=1), e2.tid("Apollo", "locked")
    ep2 = run_script(e2, [e2.get(f"/v1/tasks/{t_open}"), e2.send("POST", f"/v1/tasks/{t_open}/close"),
                          e2.get(f"/v1/tasks/{t_open}"), e2.get(f"/v1/tasks/{t_lock}"),
                          e2.send("POST", f"/v1/tasks/{t_lock}/close"), e2.get(f"/v1/tasks/{t_open2}"),
                          e2.send("POST", f"/v1/tasks/{t_open2}/close")])
    e3 = TrackrAPI(seed, **kw)
    b3, tb, tl = e3.pid("Borealis"), e3.tid("Borealis"), e3.tid("Borealis", "locked")
    ep3 = run_script(e3, [e3.get("/v1/projects"), e3.send("POST", "/v1/tasks", project_id=b3),
                          e3.send("POST", "/v1/tasks", project_id=b3, title="New thing"),
                          e3.get("/v1/search", q="ship"), e3.get("/v1/search", q="draft"),
                          e3.get("/v1/search", q="legal"), e3.get("/v1/search", q="thing"),
                          e3.get(f"/v1/tasks/{tb}"), e3.send("PATCH", f"/v1/tasks/{tb}", status="closed"),
                          e3.send("PATCH", f"/v1/tasks/{tb}", status="done"), e3.get(f"/v1/tasks/{tb}"),
                          e3.get(f"/v1/tasks/{tl}"), e3.send("POST", f"/v1/tasks/{tl}/close"),
                          e3.get(f"/v1/tasks/{e3.tid('Borealis')}"),
                          e3.send("POST", f"/v1/tasks/{e3.tid('Borealis')}/close")])
    return [("t1", ep1), ("t2", ep2), ("t3", ep3)]


def gui_training(seed: int = 0) -> list[tuple[str, list]]:
    g = ShopGUI(seed)
    o1, o2, s1, s2 = g.oid("open"), g.oid("open", 1), g.oid("shipped"), g.oid("shipped", 1)
    c = lambda ctl, **kw: ("click", {"control": ctl, **kw})  # noqa: E731
    ep1 = run_script(g, [("look", {}), c("orders"), c("open_order", order_id=o1), c("refund"), c("customer"),
                         c("orders"), c("open_order", order_id=s1), c("refund"), c("orders"),
                         c("open_order", order_id=s2), c("refund"), c("orders"), c("open_order", order_id=o2),
                         c("refund"), c("save_note"), ("type", {"control": "note", "text": "call back"}),
                         c("save_note"), c("orders"), c("home"), c("settings"), c("home"), c("customers")])
    g2 = ShopGUI(seed)
    ep2 = run_script(g2, [("look", {}), c("orders"), c("open_order", order_id=g2.oid("open")), c("cancel"),
                          c("orders"), c("open_order", order_id=g2.oid("shipped")), c("customer")])
    return [("g1", ep1), ("g2", ep2)]


# ------------------------------------------------------------------------------------------------ map-less explorers
def api_explorer(pick: dict[str, Callable[[dict], bool]]) -> Callable[[Any, list], Any]:
    """Documentation-driven explorer: read the docs once, then try documented operations in order (reads first),
    filling ``{x_id}`` from records it has seen (preferring records the task's predicates select)."""
    def policy(env: Any, hist: list[dict[str, Any]]) -> Any:
        if not hist:
            return "api_search", {"query": ""}
        docs = json.loads(hist[0]["obs"])["results"]
        seen: dict[str, list[dict]] = {}
        for h in hist[1:]:
            if not h["ok"]:
                continue
            j = json.loads(h["obs"])
            recs = next((v for v in j.values() if isinstance(v, list)), [j]) if isinstance(j, dict) else []
            for r in recs:
                if isinstance(r, dict) and "id" in r:
                    seen.setdefault(r["id"].split("_")[0], []).append(r)
        tried = {(h["args"].get("method"), h["args"].get("url")) for h in hist[1:]}
        order = [d for d in docs if d["method"] == "GET"] + [d for d in docs if d["method"] not in ("GET", "DELETE")]
        for d in order:
            url, okfill = d["url"], True
            for ph in re.findall(r"\{(\w+)_id\}", url):
                recs = seen.get({"project": "prj", "task": "tsk", "user": "usr"}[ph], [])
                want = pick.get(ph)
                recs = [r for r in recs if want is None or want(r)]
                if not recs:
                    okfill = False
                    break
                url = url.replace("{" + ph + "_id}", recs[0]["id"])
            if okfill and (d["method"], url) not in tried:
                return "api_fetch", {"method": d["method"], "url": url}
        return None
    return policy


def gui_explorer(given: dict[str, Any]) -> Callable[[Any, list], Any]:
    """Depth-first explorer over the controls each screen advertises (untried first, in listed order)."""
    def policy(env: Any, hist: list[dict[str, Any]]) -> Any:
        if not hist:
            return "look", {}
        cur = json.loads(hist[-1]["obs"])
        title = re.sub(r"\d+", "N", cur["title"])
        tried: dict[str, int] = {}
        for i, h in enumerate(hist[1:]):
            t = re.sub(r"\d+", "N", json.loads(hist[i]["obs"])["title"])
            key = f"{t}|{h['args'].get('control')}"
            tried[key] = tried.get(key, 0) + 1
        best = None
        for c in cur["controls"]:
            args: dict[str, Any] = {"control": c["id"]}
            for p in c.get("params", []):
                v = given.get(p) or next((r[p] for r in cur.get("rows", []) if p in r), None)
                if v is not None:
                    args[p] = v
            n = tried.get(f"{title}|{c['id']}", 0)
            if best is None or n < best[0]:
                best = (n, c["kind"], args)
        return (best[1], best[2]) if best else None
    return policy
