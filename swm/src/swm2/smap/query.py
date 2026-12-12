"""Query and planning over the structural map (pure Python; ``plugin.py`` exposes it as one executor tool).

Planning model. Facts: ``at:<resource>`` (a view was reached), ``have:<entity>.<field>`` (the agent holds a value
of that entity field, e.g. a record id), ``done:<operation>``. Every observed transition is a hyper-edge
``preconditions -> effects`` with cost ``1/p (+2 if the edge regressed)``, p = the edge's confidence:

* preconditions: being at the source view (located operations, i.e. GUI controls); for each parameter of the arg
  pattern whose values were observed to come from earlier responses (value flow) or that is a path id of an entity
  some operation yields: ``have:<entity>.<field>``; operations that had to run first (learned from failure -> fix);
* effects: ``done:<op>``, ``at:<destination>``, ``have:<entity>.<field>`` for id fields seen in its responses.

``how_to_reach`` is a shortest-hyperpath search (Knuth's generalisation of Dijkstra, additive costs) from what the
agent has, plus alternatives obtained by banning each edge of the best route in turn. Operations known only from
documentation (never executed) are usable as edges with p = ``DOC_P`` and are always reported as *unverified*; if
no chain of observed/documented edges produces the goal the answer is ``unknown`` -- nothing is invented.
"""
from __future__ import annotations

import heapq
import re
from typing import Any

from .adapters import AutoAdapter, path_entities
from .model import Session, SMap, confidence, is_flag, is_id_key, laplace

DOC_P = 0.4
_SET = re.compile(r"^(.+?): .*->(.+)$")  # side effect "entity.field: old->new" -> fact set:entity.field=new
_STOP = {"the", "a", "an", "of", "to", "for", "in", "on", "and", "or", "with", "id", "have", "get", "is", "by",
         "from", "that", "this", "it", "all", "any", "me", "my", "v1", "v2", "v3", "api"}
VERBS = {"create": ("post", "add", "new", "insert", "make"), "update": ("patch", "put", "edit", "modify", "change", "set"),
         "delete": ("delete", "remove", "cancel", "trash"), "read": ("get", "list", "find", "search", "fetch", "show",
                                                                    "look", "open", "view", "read", "check"),
         "send": ("post", "send", "submit")}


def toks(text: Any) -> list[str]:
    out = []
    for t in re.split(r"[^A-Za-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))):
        t = t.lower()
        if len(t) > 3 and t.endswith("s"):
            t = t[:-1]
        if t and t not in _STOP:
            out.append(t)
    return out


class MapQuery:
    def __init__(self, smap: SMap, adapter: Any = None) -> None:
        self.m = smap
        self.adapter = adapter or AutoAdapter()

    # ============================================================================================ describing
    def param_source(self, o: dict[str, Any], k: str) -> dict[str, Any]:
        """Where a parameter's value comes from: {"fact"?: precondition, "how": text, "basis": ...}."""
        p = o["params"].get(k) or {}
        flows = p.get("sources", {})
        nflow = sum(flows.values())
        if nflow and nflow >= p.get("given", 0):
            own = f"{p.get('entity')}.{(self.m['entities'].get(p.get('entity') or '') or {}).get('id_field') or 'id'}"
            best = own if own in flows else sorted(flows.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            return {"fact": f"have:{best}", "how": self._from(best), "basis": f"value flow x{flows[best]}"}
        vals = p.get("values", {})
        if not nflow and vals and len(vals) <= 2 and sum(vals.values()) >= 2 and sum(vals.values()) == p.get("n_ok"):
            return {"how": "constant " + " | ".join(repr(v) for v in sorted(vals)), "basis": "same value every time"}
        ent = p.get("entity")
        if not ent and is_id_key(k):
            stem = re.sub(r"(_id|Id|ID)$", "", k.rsplit(".", 1)[-1]).lower().rstrip("s")
            ent = next((e for e, x in sorted(self.m["entities"].items())
                        if x["app"] == o["app"] and e.split(":")[-1].lower().rstrip("s") == stem and stem), None)
        if ent:
            f = f"{ent}.{(self.m['entities'].get(ent) or {}).get('id_field') or 'id'}"
            if self.producers(f"have:{f}"):
                return {"fact": f"have:{f}", "how": self._from(f), "basis": "structural (id of the parent resource)"}
            return {"how": f"given (an id of {ent}; no observed operation yields it)"
                    + (f"; seen: {', '.join(sorted(vals)[:3])}" if vals else ""), "basis": "unknown source"}
        if p.get("allowed"):
            return {"how": "one of " + ", ".join(p["allowed"]), "basis": "listed by an error message"}
        if vals and len(vals) <= 4 and min(vals.values()) >= 2 and sum(vals.values()) == p.get("n_ok"):
            return {"how": "one of " + ", ".join(sorted(vals)), "basis": "repeated observed values"}
        return {"how": "given by the task", "basis": "never seen in an earlier response"}

    def producers(self, fact: str) -> list[str]:
        y = fact.removeprefix("have:")
        return sorted((o for o, x in self.m["operations"].items() if x.get("yields", {}).get(y)),
                      key=lambda o: (-self.m["operations"][o]["yields"][y], o))

    def _from(self, ef: str) -> str:
        prods = self.producers(f"have:{ef}")
        return f"{ef}" + (f" (from {' or '.join(prods[:2])})" if prods else "")

    def params_of(self, op: str) -> dict[str, str]:
        o = self.m["operations"][op]
        n_ok = o["ev"]["n_for"]
        out: dict[str, str] = {}
        for k, p in sorted(o["params"].items()):
            typ = max(p["types"], key=p["types"].get) if p["types"] else "?"
            doc = o["doc_params"].get(k.rsplit(".", 1)[-1], {})
            if p.get("missing_err"):
                req = "required (error names it)"
            elif n_ok >= 2 and p["n_ok"] == n_ok:
                req = "in every success"
            elif doc.get("required"):
                req = "required (docs)"
            else:
                req = f"in {p['n_ok']}/{n_ok} successes"
            s = f"{typ}, {req}; {self.param_source(o, k)['how']}"
            bad = sorted(v for v in p.get("bad_values", {}) if v not in p.get("values", {}))
            if bad and p.get("allowed"):
                s += f"; rejected: {', '.join(bad[:3])}"
            out[k] = s
        for k, d in sorted(o["doc_params"].items()):
            if not any(x.rsplit(".", 1)[-1] == k for x in o["params"]):
                out[f"doc.{k}"] = f"{d.get('type') or '?'}, {'required' if d.get('required') else 'optional'} (docs only)"
        return out

    def availability(self, op: str) -> list[str]:
        o = self.m["operations"][op]
        out = []
        if o["located"]:
            out.append(f"only on {o['resource']}")
        from .model import explain_split
        av = o.get("avail") or {}
        sp = explain_split(av.get("ctx", {}), av.get("n", 0)) if av else None
        if sp:
            out.append(f"shown only when {sp[0]} in {sorted(v for v, c in sp[1].items() if c == 'present')}")
        for _, t in self.m.transitions_of(op):
            sp = self.m.split_of(t)
            if sp:
                okv = sorted(v for v, c in sp[1].items() if c == "ok")
                bad = {v: c[4:] for v, c in sp[1].items() if c != "ok"}
                out.append(f"works when {sp[0]} in {okv}; fails when " +
                           "; ".join(f"{sp[0]}={v} ({e[:60]})" for v, e in sorted(bad.items())))
        for op2, n in sorted(o.get("requires_ops", {}).items()):
            out.append(f"needs {op2} first (seen x{n})")
        return out

    def op_card(self, op: str) -> dict[str, Any]:
        o = self.m["operations"][op]
        ev = o["ev"]
        d = {"op": op, "location": o["resource"],
             "evidence": f"ok {ev['n_for']}/{ev['n_for'] + ev['n_against']}" if ev["n_for"] + ev["n_against"]
             else "never executed (documented / advertised only)",
             "confidence": confidence(o) if ev["n_for"] + ev["n_against"] else None,
             "verified": ev["n_for"] > 0, "params": self.params_of(op), "availability": self.availability(op)}
        if o["purpose"]:
            d["purpose"] = o["purpose"]
        eff = [f"creates {e}" for e in sorted(o["creates"])] + [f"yields {y}" for y in sorted(o["yields"])[:4]]
        if eff:
            d["effect"] = eff
        return d

    # ============================================================================================ 1. where_am_i
    def where_am_i(self, action: str, args: dict[str, Any] | None, ok: bool, observation: Any,
                   session: Session | None = None) -> dict[str, Any]:
        e = self.adapter.parse(action, args or {}, ok, observation)
        sig = (e.dst if (e.ok or e.located) else None) or e.src or (session.state if session else None)
        if sig is None:
            return {"recognized": False, "state": None, "reason": "the observation names no resource"}
        return self.locate(sig, {k: v for _, rec, _ in e.records[:1] for k, v in rec.items() if is_flag(k, v)})

    def locate(self, sig: str, flags: dict[str, Any] | None = None) -> dict[str, Any]:
        """Recognise a structural signature (and, where the state was split, the flag values) in the map."""
        flags = flags or {}
        r = self.m["resources"].get(sig)
        if r is None or r["ev"]["n_for"] == 0:
            return {"recognized": False, "state": sig, "resource": sig,
                    "reason": "never visited" if r is None or not self.m.ops_of(sig) else "known but never reached"}
        state, split_flags = sig, set()
        for sid, st in self.m.states().items():
            if st["resource"] == sig and st["cond"]:
                split_flags |= set(st["cond"])
                if all(str(flags.get(f)) == v for f, v in st["cond"].items()):
                    state = sid
        flags = {k: v for k, v in flags.items() if k in split_flags}  # only the flags that distinguish states
        return {"recognized": True, "state": state, "resource": sig, "kind": r["kind"], "label": r["label"],
                "visits": r["ev"]["n_for"], "entity": r.get("entity") or (sig if sig in self.m["entities"] else None),
                "parent": r.get("parent"), "operations": self.m.ops_of(sig)[:10], "flags": flags}

    # ============================================================================================ planning graph
    def edges(self, flags: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        m, flags, out = self.m, flags or {}, []
        used = set()
        for tkey, t in sorted(m["transitions"].items()):
            if t["ev"]["n_for"] == 0:
                continue
            o = m["operations"][t["op"]]
            used.add(t["op"])
            pre, binds = ([f"at:{t['src']}"] if o["located"] else []), {}
            for k in [x for x in t["pattern"].split(",") if x]:
                b = binds[k] = self.param_source(o, k)
                if b.get("fact") and b["fact"] not in pre:
                    pre.append(b["fact"])
            pre += [f"done:{x}" for x in sorted(o.get("requires_ops", {})) if x in m["operations"]]
            eff = [f"done:{t['op']}"] + sorted({f"at:{oc['dst']}" for oc in t["outcomes"].values() if oc["ok"]})
            eff += [f"have:{y}" for y in sorted(o["yields"])]
            eff += sorted({f"set:{mm.group(1)}={mm.group(2)}" for se in t["side_effects"]
                           for mm in [_SET.match(se)] if mm})
            p, cond = confidence(t), None
            sp = m.split_of(t)
            if sp:
                okv = sorted(v for v, c in sp[1].items() if c == "ok")
                cond = f"only when {sp[0]} in {okv}"
                if sp[0] in flags:
                    p = m.conf(t) if str(flags[sp[0]]) in okv else 0.02
                else:
                    p = min(m.conf(t), 0.6)  # the condition is not known to hold
            out.append({"id": tkey, "op": t["op"], "src": t["src"], "pre": pre, "eff": eff, "p": p, "binds": binds,
                        "cost": round(1.0 / max(p, 0.02) + (2.0 if t["regressed"] else 0.0), 3), "verified": True,
                        "cond": cond, "regressed": t["regressed"],
                        "evidence": f"ok {t['ev']['n_for']}/{t['ev']['n_for'] + t['ev']['n_against']}"})
        for _, r in sorted(m["relations"].items()):  # two entity types observed to share record ids: same ids
            if r["basis"].get("same_id") and r["field"] == (m["entities"].get(r["src"]) or {}).get("id_field"):
                dst_id = (m["entities"].get(r["dst"]) or {}).get("id_field") or "id"
                out.append({"id": f"same:{r['src']}={r['dst']}", "op": None, "src": None, "p": 1.0, "cost": 0.01,
                            "pre": [f"have:{r['src']}.{r['field']}"], "eff": [f"have:{r['dst']}.{dst_id}"],
                            "binds": {}, "verified": True, "cond": None, "regressed": False, "evidence": ""})
        for op, o in sorted(m["operations"].items()):  # known to exist (docs / advertised control), never executed
            if op in used or o["ev"]["n_for"] + o["ev"]["n_against"] > 0:
                continue
            pre, binds = ([f"at:{o['resource']}"] if o["located"] else []), {}
            if not o["located"]:
                for k, ent in path_entities(o["resource"]).items():
                    f = f"have:{ent}.{(m['entities'].get(ent) or {}).get('id_field') or 'id'}"
                    binds[k] = {"how": self._from(f.removeprefix("have:")), "basis": "structural"}
                    if self.producers(f):
                        pre.append(f)
            eff = [f"done:{op}"] + ([] if o["located"] else [f"at:{o['resource']}"])
            out.append({"id": f"unverified:{op}", "op": op, "src": o["resource"], "pre": pre, "eff": eff, "p": DOC_P,
                        "binds": binds, "cost": round(1.0 / DOC_P, 3), "verified": False, "cond": None,
                        "regressed": False, "evidence": "never executed (known from docs / the view only)"})
        return out

    @staticmethod
    def solve(edges: list[dict[str, Any]], init: set[str], banned: set[str] = frozenset()) -> tuple[dict, dict]:
        cost: dict[str, float] = {}
        best: dict[str, int] = {}
        by_pre: dict[str, list[int]] = {}
        need, acc = {}, {}
        pq: list[tuple[float, str, int]] = [(0.0, f, -1) for f in sorted(init)]
        for i, e in enumerate(edges):
            if e["id"] in banned:
                continue
            pre = set(e["pre"])
            need[i], acc[i] = len(pre), e["cost"]
            for f in pre:
                by_pre.setdefault(f, []).append(i)
            if not pre:
                for f in e["eff"]:
                    pq.append((e["cost"], f, i))
        heapq.heapify(pq)
        while pq:
            c, f, via = heapq.heappop(pq)
            if f in cost:
                continue
            cost[f] = c
            if via >= 0:
                best[f] = via
            for i in by_pre.get(f, []):
                need[i] -= 1
                acc[i] += c
                if need[i] == 0:
                    for g in edges[i]["eff"]:
                        if g not in cost:
                            heapq.heappush(pq, (acc[i], g, i))
        return cost, best

    def _route(self, goal: str, edges: list[dict], init: set[str], banned: set[str]) -> dict[str, Any] | None:
        cost, best = self.solve(edges, init, banned)
        if goal not in cost:
            return None
        order: list[int] = []
        seen: set[str] = set()

        def expand(f: str) -> None:
            if f in init or f in seen or f not in best:
                return
            seen.add(f)
            for g in edges[best[f]]["pre"]:
                expand(g)
            if best[f] not in order:
                order.append(best[f])
        expand(goal)
        steps, conf = [], 1.0
        for i in order:
            e = edges[i]
            if e["op"] is None:
                continue
            o = self.m["operations"][e["op"]]
            conf *= e["p"]
            st = {"op": e["op"], "at": e["src"], "evidence": e["evidence"], "p": round(e["p"], 2),
                  "verified": e["verified"], "edge": e["id"],
                  "params": {k: b["how"] for k, b in sorted(e["binds"].items())},
                  "needs": [f for f in e["pre"] if f not in init]}
            if e["cond"]:
                st["condition"] = e["cond"]
            if e["regressed"]:
                st["warning"] = "this step used to work and failed last time (contradiction recorded)"
            fails = sorted(o["failures"].items(), key=lambda kv: -kv[1]["n"])[:1]
            if fails:
                err, f = fails[0]
                fix = sorted(f["fixes"].items(), key=lambda kv: -kv[1])[:1]
                st["known_failure"] = err[:80] + (f" -> fix: {fix[0][0]}" if fix else "")
            steps.append(st)
        verified = all(s["verified"] for s in steps)
        return {"status": "known" if verified else "unverified", "goal": goal, "steps": steps,
                "cost": round(sum(edges[i]["cost"] for i in order), 2), "confidence": round(conf, 3),
                **({} if verified else {"note": "steps marked verified=false were never executed; not guaranteed"})}

    # ============================================================================================ 2. how_to_reach
    def goal_fact(self, target: str) -> tuple[str | None, str]:
        m, t = self.m, str(target or "").strip()
        bare = t[5:] if t.startswith("done:") else t
        located = [o for o in m["operations"] if o.startswith(bare + "@")]
        if bare not in m["operations"] and len(located) == 1:  # a control named without its view
            return f"done:{located[0]}", "operation (control, located by the map)"
        if t.startswith(("at:", "done:", "set:")):
            return t, "literal"
        if t.startswith("have:"):
            body = t[5:]
            if body in m["entities"]:
                return f"have:{body}.{m['entities'][body]['id_field'] or 'id'}", "entity id"
            return t, "literal"
        if t in m["operations"]:
            return f"done:{t}", "operation"
        if t in m["resources"]:
            return f"at:{t}", "resource"
        if t in m["entities"]:
            return f"have:{t}.{m['entities'][t]['id_field'] or 'id'}", "entity id"
        q = set(toks(t))
        if not q:
            return None, "empty target"
        cands: list[tuple[float, int, str, str]] = []
        for e, x in m["entities"].items():
            cands.append((len(q & set(toks(e.split(":")[-1]))) + 0.5 * len(q & set(toks(e.split(":")[0]))), 0,
                          f"have:{e}.{x['id_field'] or 'id'}", "entity id (matched by name)"))
        for o, x in m["operations"].items():
            cands.append((len(q & set(toks(o))) * 0.9 + 0.3 * len(q & set(toks(x["purpose"]))), 1, f"done:{o}",
                          "operation (matched by name)"))
        cands = [c for c in cands if c[0] >= 1]
        if not cands:
            return None, "nothing in the map matches the target"
        cands.sort(key=lambda c: (-c[0], c[1], c[2]))
        return cands[0][2], cands[0][3]

    def how_to_reach(self, target: str, *, have: Any = (), at: str | None = None, flags: dict[str, Any] | None = None,
                     banned: Any = (), k: int = 3) -> dict[str, Any]:
        goal, how = self.goal_fact(target)
        if goal is None:
            return {"status": "unknown", "target": target, "reason": how}
        init = {h if h.startswith(("have:", "at:", "done:", "set:")) else f"have:{h}" for h in have}
        apps = sorted(self.m["apps"])
        init |= {f"at:{a}/@start" for a in apps} if at is None else {f"at:{at}"}
        if goal in init:
            return {"status": "known", "goal": goal, "steps": [], "cost": 0, "confidence": 1.0, "note": "already holds"}
        edges = self.edges(flags)
        banned = set(banned)
        first = self._route(goal, edges, init, banned)
        if first is None:
            prods = [e for e in edges if goal in e["eff"]]
            if not prods:
                reason = f"no observed or documented operation produces {goal}"
            else:
                cost, _ = self.solve(edges, init, banned)
                miss = sorted({f for e in prods for f in e["pre"] if f not in cost})
                reason = (f"{len(prods)} operation(s) produce it, but their preconditions cannot be met from here: "
                          + ", ".join(miss[:4])) if miss else "the producing edges are excluded"
            return {"status": "unknown", "goal": goal, "resolved_as": how, "reason": reason}
        routes, seen = [first], {tuple(s["op"] for s in first["steps"])}
        for s in first["steps"]:  # alternatives: the best route without each of its operations in turn
            same_op = {e["id"] for e in edges if e["op"] == s["op"]}
            alt = self._route(goal, edges, init, banned | same_op)
            key = tuple(x["op"] for x in alt["steps"]) if alt else None
            if alt and key not in seen:
                seen.add(key)
                routes.append(alt)
        routes.sort(key=lambda r: r["cost"])
        out = dict(routes[0], resolved_as=how)
        if len(routes) > 1:
            out["alternatives"] = routes[1:k + 1]
        return out

    # ============================================================================================ 3. which_operation
    def which_operation(self, intent: str = "", *, entity: str = "", verb: str = "", k: int = 5) -> dict[str, Any]:
        q = toks(f"{intent} {entity}")
        vq = set(toks(f"{intent} {verb}"))
        methods = {v for cls, syn in VERBS.items() for v in syn if (cls in vq or vq & set(syn))}
        scored = []
        for op, o in self.m["operations"].items():
            name, purpose = set(toks(o["label"] + " " + op)), set(toks(o["purpose"]))
            ent = set(toks((self.m["resources"].get(o["resource"]) or {}).get("entity") or ""))
            s = sum(2.0 if t in name else (1.0 if t in purpose else 0.0) for t in set(q))
            s += 1.0 * len(set(q) & ent)
            if s <= 0:
                continue
            if o["kind"] in methods or name & methods:
                s += 1.5
            n = o["ev"]["n_for"] + o["ev"]["n_against"]
            s *= 0.5 + (confidence(o) if n else DOC_P)
            scored.append((round(s, 3), op))
        scored.sort(key=lambda x: (-x[0], x[1]))
        if not scored:
            return {"status": "unknown", "reason": "no operation in the map matches", "candidates": []}
        return {"status": "known", "candidates": [dict(self.op_card(op), score=s) for s, op in scored[:k]]}

    # ============================================================================================ 4. what_happens
    def what_happens(self, op: str, args: Any = None) -> dict[str, Any]:
        o = self.m["operations"].get(op)
        if o is None:
            return {"status": "unknown", "op": op, "reason": "operation not in the map"}
        trs = self.m.transitions_of(op)
        if not trs:
            return {"status": "unverified", "op": op, "reason": "known to exist, never executed: outcome unknown",
                    "purpose": o["purpose"], "params": self.params_of(op)}
        if args:
            names = set(args) if not isinstance(args, str) else {a.strip() for a in args.split(",") if a.strip()}
            short = {n.rsplit(".", 1)[-1] for n in names}

            def dist(t: dict) -> int:
                pat = {x.rsplit(".", 1)[-1] for x in t["pattern"].split(",") if x and not x.startswith("path.")}
                return len(pat ^ {s for s in short if not re.fullmatch(r"p\d+", s)})
            d0 = min(dist(t) for _, t in trs)
            trs = [(k, t) for k, t in trs if dist(t) == d0]
        out = []
        for tkey, t in trs:
            n = t["ev"]["n_for"] + t["ev"]["n_against"]
            d: dict[str, Any] = {"from": t["src"], "arg_pattern": t["pattern"], "observations": n,
                                 "confidence": self.m.conf(t),
                                 "outcomes": [{"outcome": (f"ok -> {oc['dst']}" if oc["ok"] else f"error: {oc['error'][:90]}"),
                                               "n": oc["n"]} for _, oc in sorted(t["outcomes"].items(),
                                                                                key=lambda kv: -kv[1]["n"])]}
            if t["side_effects"]:
                d["side_effects"] = dict(sorted(t["side_effects"].items(), key=lambda kv: -kv[1])[:6])
            sp = self.m.split_of(t)
            if sp:
                d["exceptions"] = {"depends_on": sp[0], "by_value": {v: (c if c == "ok" else c[4:][:80])
                                                                    for v, c in sorted(sp[1].items())}}
                if sp[2]:
                    d["exceptions"]["equally_consistent_flags"] = sp[2][:3]
            if t["regressed"] or t["history"]:
                d["changed"] = {"regressed_now": t["regressed"], "versions": t["ev"]["version"],
                                "history": t["history"][-3:]}
            out.append(d)
        res: dict[str, Any] = {"status": "known", "op": op, "transitions": out}
        fm = {e[:90]: {"n": f["n"], "fixes": dict(sorted(f["fixes"].items(), key=lambda kv: -kv[1])[:3])}
              for e, f in sorted(o["failures"].items(), key=lambda kv: -kv[1]["n"])[:4]}
        if fm:
            res["failure_modes"] = fm
        if o["creates"]:
            res["creates"] = sorted(o["creates"])
        return res

    # ============================================================================================ 5. replan
    def replan(self, goal: str, action: str, args: dict[str, Any] | None, ok: bool, observation: Any, *,
               have: Any = (), session: Session | None = None) -> dict[str, Any]:
        """After an unexpected observation: locate, explain the failure if it is a known one, and plan again from
        here without the edge that just failed."""
        e = self.adapter.parse(action, args or {}, ok, observation)
        return self.replan_event(goal, e, self.where_am_i(action, args, ok, observation, session), have=have,
                                 session=session)

    def replan_event(self, goal: str, e: Any, loc: dict[str, Any], *, have: Any = (),
                     session: Session | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"at": {k: loc.get(k) for k in ("recognized", "state")}}
        banned = []
        if not e.ok and not e.skip:
            src = e.src or (session.state if session else None) or loc.get("resource")
            if e.located and not e.op.endswith(f"@{src}"):
                e.op = f"{e.op}@{src}"
            tkey = f"{src}|{e.op}|{','.join(sorted(e.params))[:200]}"
            banned = [tkey, f"unverified:{e.op}"]
            f = (self.m["operations"].get(e.op) or {}).get("failures", {}).get(e.error)
            out["failure"] = {"op": e.op, "error": e.error[:100], "known": f is not None,
                              "seen": f["n"] if f else 0,
                              "fix": (sorted(f["fixes"].items(), key=lambda kv: -kv[1])[0][0] if f and f["fixes"]
                                      else None)}
        at = loc.get("resource") if (e.located and loc.get("resource") in self.m["resources"]) else None
        flags = loc.get("flags") or {}
        out["route"] = self.how_to_reach(goal, have=have, at=at, flags=flags, banned=banned)
        return out

    # ============================================================================================ 6. describe
    def describe(self, name: str) -> dict[str, Any]:
        """A resource (hierarchy, entity schema, relations, operations) or an entity type, by id."""
        m = self.m
        if name in m["operations"]:
            return {"status": "known", "kind": "operation", **self.op_card(name)}
        ent = name if name in m["entities"] else (m["resources"].get(name) or {}).get("entity")
        out: dict[str, Any] = {"status": "known"}
        if name in m["resources"]:
            r = m["resources"][name]
            out.update(kind="resource", resource=name, type=r["kind"], parent=r.get("parent"),
                       children=sorted(k for k, x in m["resources"].items() if x.get("parent") == name)[:10],
                       visits=r["ev"]["n_for"], operations=m.ops_of(name)[:12])
        elif ent is None:
            return {"status": "unknown", "reason": f"{name!r} is not a resource, operation or entity in the map"}
        if ent in m["entities"]:
            e = m["entities"][ent]
            out["entity"] = {"name": ent, "id_field": e["id_field"], "records_seen": e["ev"]["n_for"],
                             "fields": {k: max(f["types"], key=f["types"].get) +
                                        (f" in {sorted(f['values'])}" if f["values"] and len(f["values"]) <= 6 else "")
                                        for k, f in list(sorted(e["fields"].items()))[:25]},
                             "relations": [f"{r['field']} -> {r['dst']} ({', '.join(f'{b} x{n}' for b, n in sorted(r['basis'].items()))})"
                                           for _, r in sorted(m["relations"].items()) if r["src"] == ent][:8],
                             "referenced_by": [f"{r['src']}.{r['field']}" for _, r in sorted(m["relations"].items())
                                               if r["dst"] == ent][:8],
                             "yielded_by": self.producers(f"have:{ent}.{e['id_field'] or 'id'}")[:5]}
        return out


QUERY_KINDS = ("where_am_i", "how_to_reach", "which_operation", "what_happens", "replan", "describe")

__all__ = ["MapQuery", "QUERY_KINDS", "toks", "DOC_P"]
