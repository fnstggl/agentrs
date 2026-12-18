"""ContinualAgent: one task at a time, under a fixed model budget; experience enters the computation.

    acquire(key, pairs, tests) -> record          (never sees test outputs)
        0. episodic reuse: identical demonstrations seen before -> the stored program (level A, no model call)
        1. composition search over the library's stages, ordered by the recognition prior (sandbox, no model call)
        2. the model writes programs with the prior's top library entries DEFINED in its namespace and listed in its
           prompt; rounds of k samples with repair of the best near-miss; stop at the first demo-verified program
        3. up to 3 predictions per test input: distinct outputs of verified programs (by vote), else best near-misses
    learn(record)                                  (label-free: demos + own verified program only)
        credit assignment -> library statistics and recognition prior
        abstraction discovery -> refactor the verified program into library calls + new general functions
        episodic store -> the (refactored) program under the demonstrations' hash

With an empty library and learn=False the agent is exactly the memoryless baseline (same prompts, same budget).
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from .features import features
from .learn import Prior, abstract, credit, used_names
from .library import Library
from .solve import Budget, ground, llm_stage, search, vote

DEFAULT = dict(k=2, rounds=5, max_calls=10, api=12, beam=40, depth=3, max_ops=40, search_s=25.0, use_search=True,
               use_api=True, use_episodes=True, abstract=True, repairs=1, base=False, api_gate="")


def demo_hash(pairs: list[list[Any]]) -> str:
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()[:16]


class ContinualAgent:
    def __init__(self, chat: Any, *, state: dict[str, Any] | None = None, learn: bool = True,
                 cfg: dict[str, Any] | None = None) -> None:
        s = state or {}
        self.chat = chat
        self.lib = Library.load(s.get("library"))
        self.cfg = {**DEFAULT, **(cfg or {})}
        if self.cfg.get("base") and not any(e["origins"] == ["base"] for e in self.lib.entries.values()):
            from .objrule import base_library
            for n, e in base_library().entries.items():
                self.lib.entries.setdefault(n, e)
        self.prior = Prior(s.get("prior"))
        self.episodes: dict[str, dict[str, Any]] = dict(s.get("episodes", {}))
        self.step = int(s.get("step", 0))
        self.learn_on = learn

    def state(self) -> dict[str, Any]:
        return {"library": self.lib.export(), "prior": self.prior.export(), "episodes": self.episodes, "step": self.step}

    # ------------------------------------------------------------------ acquisition
    def acquire(self, key: str, pairs: list[list[Any]], tests: list[Any]) -> dict[str, Any]:
        t0 = time.time()
        cfg = self.cfg
        toks = features(pairs)
        rec: dict[str, Any] = {"key": key, "step": self.step, "toks": toks, "lib_size": len(self.lib),
                               "path": "none", "verified": False, "calls": 0, "usd": 0.0, "tin": 0, "tout": 0}
        h = demo_hash(pairs)
        if cfg["use_episodes"] and h in self.episodes:
            ep = self.episodes[h]
            from .solve import check
            names = used_names(self.lib, ep["program"])
            res = check(self.lib.source(names), ep["program"], pairs, tests)
            if res["ok"]:
                rec.update(path="episode", verified=True, program=ep["program"], used=names, shown=[],
                           preds=[[g] for g in res["test"]], cands=[res["test"]])
                rec["wall"] = round(time.time() - t0, 1)
                return rec
        order = self.prior.order(self.lib, toks) if len(self.lib) else []
        if cfg["use_search"] and self.lib.stages():
            sr = search(self.lib, order, pairs, tests, beam=cfg["beam"], depth=cfg["depth"], max_ops=cfg["max_ops"],
                        time_s=cfg["search_s"])
            rec["search"] = {"found": sr["found"], "n_ops": len(sr["names"]), "wall": sr["wall"]}
            if sr["found"]:
                steps = sr["sols"][0]["steps"]
                prog = self._pipeline(steps)
                used = self.lib.closure([n for n, _ in steps])
                rec.update(path="search", verified=True, program=prog, used=used, shown=[],
                           cands=[s["test"] for s in sr["sols"]], steps=steps)
                rec["preds"] = vote(rec["cands"], len(tests))
                rec["wall"] = round(time.time() - t0, 1)
                return rec
        if cfg["use_search"] and any(e["kind"] == "predicate" for e in self.lib.entries.values()):
            from .objrule import rule_program, rule_search
            rs = rule_search(self.lib, order, pairs, tests)
            rec["rule_search"] = {"found": rs["found"], "n": rs.get("n"), "wall": rs["wall"]}
            if rs["found"]:
                step = rs["sols"][0]["rule"]
                parts = [step["seg"], step["pred"]] + ([step["act"]] if step["kind"] == "rule" else [])
                rec.update(path="rule", verified=True, program=rule_program(step), used=self.lib.closure(parts),
                           shown=[], cands=[s["test"] for s in rs["sols"]], rule=step)
                rec["preds"] = vote(rec["cands"], len(tests))
                rec["wall"] = round(time.time() - t0, 1)
                return rec
        shown = order[:cfg["api"]] if cfg["use_api"] else []
        if cfg["use_api"] and cfg.get("api_gate") == "ground" and len(self.lib):
            # show only entries with evidence for THIS task: stages that move every demo toward its output, and
            # helpers proven on >= 2 tasks whose prior score beats the median entry's (else: the memoryless prompt)
            rel = ground(self.lib, order, pairs, tests)
            rec["ground"] = {n: v for n, v in rel.items() if v}
            sc = {n: self.prior.score(n, toks) for n in order}
            med = sorted(sc.values())[len(sc) // 2]
            good = sorted((n for n in rel if rel[n] > 0), key=lambda n: -rel[n])
            helpers = [n for n in order if self.lib.entries[n]["kind"] != "stage"
                       and len(self.lib.entries[n]["stats"]["used_tasks"]) >= 2 and sc[n] > med]
            shown = (good + [n for n in helpers if n not in good])[:cfg["api"]]
        b = Budget(cfg["max_calls"])
        out = llm_stage(self.chat, self.lib, shown, pairs, tests, b, k=cfg["k"], rounds=cfg["rounds"])
        tried = out["tried"]
        ver = [t for t in tried if t.get("res", {}).get("ok")]
        rec.update(calls=b.calls, usd=round(b.usd, 6), tin=b.tin, tout=b.tout, shown=shown,
                   rounds=max((t["round"] for t in tried), default=-1) + 1, n_tried=len(tried), n_verified=len(ver),
                   near=[round(t["res"]["score"], 3) for t in tried if t.get("res")])
        if ver:
            ver.sort(key=lambda t: len(t["program"]))
            rec.update(path="llm", verified=True, program=ver[0]["program"],
                       used=used_names(self.lib, ver[0]["program"]) if shown else [],
                       cands=[t["res"]["test"] for t in ver])
        else:
            near = sorted((t for t in tried if t.get("res")), key=lambda t: -t["res"]["score"])
            rec["cands"] = [t["res"]["test"] for t in near[:3]]
            rec["best_near"] = near[0]["program"] if near else None
        rec["preds"] = vote(rec.get("cands", []), len(tests))
        rec["wall"] = round(time.time() - t0, 1)
        return rec

    def _pipeline(self, steps: list[Any]) -> str:
        body = "\n".join(f"    g = {n}(g, **{json.dumps(p)})" for n, p in steps)
        return f"def transform(grid):\n    g = [r[:] for r in grid]\n{body}\n    return g\n"

    # ------------------------------------------------------------------ learning (label-free)
    def learn(self, rec: dict[str, Any], pairs: list[list[Any]], tests: list[Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"calls": 0, "usd": 0.0}
        self.step += 1
        if not self.learn_on:
            return out
        if not rec.get("verified"):
            self.prior.observe(rec["toks"], [])
            return out
        program = rec["program"]
        used = list(rec.get("used", []))
        if self.cfg["abstract"] and rec["path"] == "llm":
            ab = abstract(self.chat, self.lib, self.prior, key=rec["key"], step=self.step, pairs=pairs, tests=tests,
                          program=program, test_outs=rec["cands"][0], toks=rec["toks"], repairs=self.cfg["repairs"])
            out.update(calls=ab["calls"], usd=round(ab["usd"], 6), abstract_ok=ab["ok"], log=ab["log"])
            if ab["ok"]:
                program = ab["transform"]
                out["admitted"] = ab["admitted"]
                used = self.lib.closure(used + [a["name"] for a in ab["admitted"]] + list(ab["uses"]))
        credit(self.lib, self.prior, rec["key"], rec["toks"], rec.get("shown", []), used, rec["path"] in ("search", "rule"))
        out["credited"] = used
        self.episodes[demo_hash(pairs)] = {"key": rec["key"], "program": program, "toks": rec["toks"]}
        return out


__all__ = ["ContinualAgent", "DEFAULT", "demo_hash"]
