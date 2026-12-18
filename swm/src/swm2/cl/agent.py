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
        self.bank: list[dict[str, Any]] = list(s.get("bank", []))  # worked examples: own solved tasks
        self.recognizer = None
        if s.get("recognizer"):
            from .fit import Recognizer
            self.recognizer = Recognizer(s["recognizer"])
        self.step = int(s.get("step", 0))
        self.learn_on = learn

    def state(self) -> dict[str, Any]:
        return {"library": self.lib.export(), "prior": self.prior.export(), "episodes": self.episodes,
                "bank": self.bank, "step": self.step,
                "recognizer": self.recognizer.export() if self.recognizer is not None else None}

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
        if self.recognizer is not None and cfg.get("recognizer", True):
            sc = self.recognizer.scores(pairs)  # learned: which fitted parts this task is likely to need
            order = sorted(order, key=lambda n: -sc.get(n, -1.0))
            rec["recog_top"] = [n for n in order[:5]]
        order = [n for n in order if not self.lib.entries[n].get("retired")]
        if cfg["use_search"] and self.lib.stages():
            sr = search(self.lib, order, pairs, tests, beam=cfg["beam"], depth=cfg["depth"], max_ops=cfg["max_ops"],
                        time_s=cfg["search_s"])
            rec["search"] = {"found": sr["found"], "n_ops": len(sr["names"]), "wall": sr["wall"]}
            if sr["found"]:
                steps = sr["sols"][0]["steps"]
                zc = {"kind": "search", "program": self._pipeline(steps), "parts": [n for n, _ in steps],
                      "cands": [s["test"] for s in sr["sols"]], "steps": steps}
                if self._trusted(zc):
                    return self._accept(rec, zc, tests, t0)
                rec["zc"] = zc
        if cfg["use_search"] and any(e["kind"] == "predicate" for e in self.lib.entries.values()):
            from .objrule import rule_program, rule_search
            rs = rule_search(self.lib, order, pairs, tests)
            rec["rule_search"] = {"found": rs["found"], "n": rs.get("n"), "wall": rs["wall"]}
            if rs["found"] and "zc" not in rec:
                step = rs["sols"][0]["rule"]
                parts = [step["pred"]] + ([step["act"]] if step["kind"] == "rule" else [])
                zc = {"kind": "rule", "program": rule_program(step), "parts": parts,
                      "cands": [s["test"] for s in rs["sols"]], "rule": step, "seg": step["seg"]}
                if self._trusted(zc):
                    return self._accept(rec, zc, tests, t0)
                rec["zc"] = zc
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
        ctx = getattr(self, "context", "") or ""
        if not ctx and cfg.get("examples", 0) and self.bank:
            ctx, rec["retrieved"] = self.worked_examples(pairs, cfg["examples"])
        out = llm_stage(self.chat, self.lib, shown, pairs, tests, b, k=cfg["k"], rounds=cfg["rounds"], context=ctx)
        rec["context_chars"] = len(ctx)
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
        zc = rec.get("zc")
        if zc is not None:
            if rec["verified"]:
                rec["zc_agree"] = zc["cands"][0] == rec["cands"][0]
                rec["cands"] = rec["cands"] + zc["cands"]
            else:
                rec["zc_agree"] = None
                rec.update(path=zc["kind"], verified=True, program=zc["program"],
                           used=self.lib.closure(zc["parts"] + ([zc["seg"]] if zc.get("seg") else [])),
                           cands=zc["cands"] + rec.get("cands", []))
        rec["preds"] = vote(rec.get("cands", []), len(tests))
        rec["wall"] = round(time.time() - t0, 1)
        return rec

    def _trusted(self, zc: dict[str, Any]) -> bool:
        """Accept a zero-call solution without the model only if every learned part has a record of agreeing with
        the model's independent solutions (practice during learning), unless trust checking is off."""
        mode = self.cfg.get("trust", "off")
        if mode == "off":
            return True
        if mode == "never" or (self.learn_on and self.cfg.get("practice", True)):
            return False
        for n in zc["parts"]:
            st = self.lib.entries[n]["stats"]
            a, d = st.get("agree", 0), st.get("disagree", 0)
            if a < self.cfg.get("trust_min", 2) or (a + 1) / (a + d + 2) < self.cfg.get("trust_p", 0.75):
                return False
        return True

    def _accept(self, rec: dict[str, Any], zc: dict[str, Any], tests: list[Any], t0: float) -> dict[str, Any]:
        rec.update(path=zc["kind"], verified=True, program=zc["program"], shown=[], cands=zc["cands"],
                   used=self.lib.closure(zc["parts"] + ([zc["seg"]] if zc.get("seg") else [])))
        for k in ("steps", "rule"):
            if k in zc:
                rec[k] = zc[k]
        rec["preds"] = vote(rec["cands"], len(tests))
        rec["wall"] = round(time.time() - t0, 1)
        return rec

    def learn_batch(self, items: list[tuple[dict[str, Any], list[list[Any]], list[Any]]], workers: int = 8) -> list[dict[str, Any]]:
        """Learn from a batch of attempted tasks: the abstraction calls run in parallel, each against its own copy of
        the current library; their admitted entries are then merged into the shared library one task at a time
        (same behaviour-signature dedupe), followed by credit assignment, episodes and the bank, in task order."""
        from concurrent.futures import ThreadPoolExecutor

        def job(it):
            rec, pairs, tests = it
            if not (self.learn_on and rec.get("verified") and rec["path"] == "llm" and self.cfg["abstract"]):
                return None
            lib = self.lib.copy()
            ab = abstract(self.chat, lib, self.prior, key=rec["key"], step=self.step, pairs=pairs, tests=tests,
                          program=rec["program"], test_outs=rec["cands"][0], toks=rec["toks"], repairs=self.cfg["repairs"])
            if ab["ok"]:
                ab["entries"] = [lib.entries[a["name"]] for a in ab["admitted"] if a["new"]]
            return ab
        with ThreadPoolExecutor(max_workers=workers) as ex:
            abs_ = list(ex.map(job, items))
        outs = []
        for (rec, pairs, tests), ab in zip(items, abs_):
            if ab is None:
                outs.append(self.learn({**rec, "_no_abstract": True}, pairs, tests))
                continue
            out = {"calls": ab["calls"], "usd": round(ab["usd"], 6), "abstract_ok": ab["ok"], "log": ab["log"]}
            self.step += 1
            used = list(rec.get("used", []))
            program = rec["program"]
            if ab["ok"]:
                rename = {}
                for e in ab.get("entries", []):
                    e2 = dict(e)
                    if e2["name"] in self.lib.entries and self.lib.entries[e2["name"]].get("sig") != e2.get("sig"):
                        e2["name"] = self.lib.unique_name(e2["name"])  # a parallel task admitted another entry with this name
                    name, _ = self.lib.admit(e2, origin=rec["key"], step=self.step)
                    rename[e["name"]] = name
                program = ab["transform"]
                for a_, b_ in rename.items():
                    if a_ != b_:
                        import re
                        program = re.sub(rf"\b{a_}\b", b_, program)
                for n in rename.values():
                    self.lib.entries[n]["deps"] = self.lib.deps_of(self.lib.entries[n]["code"], n)
                used = self.lib.closure(used + list(rename.values()) + [n for n in ab["uses"] if n in self.lib.entries])
                out["admitted"] = [{"name": n, "new": True} for n in rename.values()]
            credit(self.lib, self.prior, rec["key"], rec["toks"], rec.get("shown", []), used, False)
            self.episodes[demo_hash(pairs)] = {"key": rec["key"], "program": program, "toks": rec["toks"]}
            from .features import struct_vec
            self.bank.append({"key": rec["key"], "demo": pairs[0], "program": rec["program"], "vec": struct_vec(pairs)})
            outs.append(out)
        return outs

    INTRO = ("Here are puzzles you solved earlier, each with one example pair and your verified program. They are "
             "DIFFERENT puzzles; their rules may or may not be related to the one you must solve now.")

    def worked_examples(self, pairs: list[list[Any]], k: int) -> tuple[str, list[str]]:
        """Retrieve the k structurally closest own solved tasks (one example + verified program each)."""
        from .features import nearest, struct_vec
        from .solve import render, shape
        top = nearest(struct_vec(pairs), [b["vec"] for b in self.bank], k)
        parts, keys = [], []
        for i, (j, _) in enumerate(top):
            b = self.bank[j]
            x, y = b["demo"]
            prog = "\n".join(b["program"].splitlines()[:60])
            parts.append(f"Earlier puzzle {i + 1}: example input ({shape(x)}):\n{render(x)}\nexample output ({shape(y)}):"
                         f"\n{render(y)}\nverified program:\n```python\n{prog}\n```")
            keys.append(b["key"])
        return self.INTRO + "\n\n" + "\n\n".join(parts), keys

    def calibrate(self, items: list[tuple[str, list[list[Any]], list[Any]]]) -> dict[str, Any]:
        """Consolidation (no model call): replay experienced tasks. For each task with a stored verified program,
        run the zero-call channels with every entry that came ONLY from that task removed, and compare the found
        solution's test outputs with the stored program's. Agreement on tasks other than an entry's origin is the
        label-free estimate of how far that entry's zero-call solutions can be trusted."""
        from .objrule import rule_program, rule_search
        from .solve import check
        rep = {"replayed": 0, "found": 0, "agree": 0}
        for key, pairs, tests in items:
            ep = self.episodes.get(demo_hash(pairs))
            if not ep:
                continue
            ref = check(self.lib.source(used_names(self.lib, ep["program"])), ep["program"], pairs, tests)
            if not ref["ok"]:
                continue
            rep["replayed"] += 1
            sub = self.lib.copy()
            own = [n for n, e in sub.entries.items() if e["origins"] == [key]]
            for n in list(sub.entries):
                if n in own or set(sub.closure([n])) & set(own):
                    del sub.entries[n]
            toks = features(pairs)
            order = [n for n in self.prior.order(self.lib, toks) if n in sub.entries]
            parts = None
            got = None
            if sub.stages():
                sr = search(sub, order, pairs, tests, beam=self.cfg["beam"], depth=self.cfg["depth"],
                            max_ops=self.cfg["max_ops"], time_s=self.cfg["search_s"])
                if sr["found"]:
                    parts, got = [n for n, _ in sr["sols"][0]["steps"]], sr["sols"][0]["test"]
            if got is None and any(e["kind"] == "predicate" for e in sub.entries.values()):
                rs = rule_search(sub, order, pairs, tests)
                if rs["found"]:
                    st = rs["sols"][0]["rule"]
                    parts, got = [st["pred"]] + ([st["act"]] if st["kind"] == "rule" else []), rs["sols"][0]["test"]
            if got is None:
                continue
            rep["found"] += 1
            ok = got == ref["test"]
            rep["agree"] += int(ok)
            for n in parts:
                s = self.lib.entries[n]["stats"]
                s["agree" if ok else "disagree"] = s.get("agree" if ok else "disagree", 0) + 1
        return rep

    def _pipeline(self, steps: list[Any]) -> str:
        body = "\n".join(f"    g = {n}(g, **{json.dumps(p)})" for n, p in steps)
        return f"def transform(grid):\n    g = [r[:] for r in grid]\n{body}\n    return g\n"

    # ------------------------------------------------------------------ learning (label-free)
    def learn(self, rec: dict[str, Any], pairs: list[list[Any]], tests: list[Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"calls": 0, "usd": 0.0}
        self.step += 1
        if not self.learn_on:
            return out
        zc = rec.get("zc")
        if zc is not None and rec.get("zc_agree") is not None:
            for n in zc["parts"]:
                st = self.lib.entries[n]["stats"]
                k = "agree" if rec["zc_agree"] else "disagree"
                st[k] = st.get(k, 0) + 1
            out["zc_agree"] = rec["zc_agree"]
        if not rec.get("verified"):
            self.prior.observe(rec["toks"], [])
            return out
        program = rec["program"]
        used = list(rec.get("used", []))
        if self.cfg["abstract"] and rec["path"] == "llm" and not rec.get("_no_abstract"):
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
        if rec["path"] == "llm":
            from .features import struct_vec
            self.bank.append({"key": rec["key"], "demo": pairs[0], "program": rec["program"], "vec": struct_vec(pairs)})
        return out


__all__ = ["ContinualAgent", "DEFAULT", "demo_hash"]
