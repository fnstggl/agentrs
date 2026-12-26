"""WakeSleepLearner: the persistent state and the three learning operations.

State
    library      learned abstractions (with provenance, versions, rollback)
    logw         unconditional PCFG log-weights fitted to the (rewritten) solution corpus
    recog        recognition model (task features -> task-conditioned PCFG)
    ranker       learned generalisation ranker (optional use)
    memory       episodic memory: every task attempted (features, inputs, programs found, verification, costs,
                 failures included)

wake(task)     enumerate with the task-conditioned grammar under a budget -> rank -> record
consolidate()  compression of the solution corpus into new abstractions; refit unconditional weights
sleep()        dreams from the current grammar + retrain recognition from scratch on full replay; retrain ranker

Everything is deterministic given the config seed. No model clients, no network: CPU numpy only.
"""
from __future__ import annotations

import gzip
import math
import pickle
import time
import zlib
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np

from . import dsl
from .dreams import make_dreams
from .features import DIM, task_features
from .grid import EvalError, clear_cache
from .library import Library, ProbeSet, inline
from .program import Grammar, LIT, Registry, enumerate_programs, names, parse, run, run_safe, to_str
from .ranker import Ranker, program_features
from .recognition import Recognizer, counts_of, vocab_of


@dataclass
class Config:
    budget: int = 5000
    sleep_every: int = 8
    use_library: bool = True
    use_recognition: bool = True       # task-conditioned grammar from the recognition model
    learn_prior: bool = True           # unconditional weights fitted to the corpus (else innate prior)
    uniform: bool = False              # all production weights equal (overrides the two above)
    use_dreams: bool = True
    n_dreams: int = 600
    dream_weight: float = 0.3          # total weight of dreams relative to real examples in recognition training
    dream_temp: float = 0.7
    rank: str = "prior"                # prior | learned | random
    eps_mix: float = 0.1
    max_new: int = 3                   # abstractions added per consolidation
    min_tasks: int = 2
    min_score_bits: float = 2.0        # minimum description-length gain (bits) for a new abstraction
    hidden: int = 64
    epochs: int = 400
    alpha: float = 0.5                 # pseudo-count scale of the innate prior
    verify_k: int = 40                 # consistent programs checked against alternative support sets
    max_found: int = 200
    patience: int | None = None
    time_limit: float | None = 300.0
    seed: int = 0
    portfolio: bool = True             # split the wake budget 50/50: conditioned grammar, then unconditioned one
    cdream: bool = False               # C-DREAM control: recognition trained only on BASE-DSL dreams, no real data
    recog_base: bool = False           # amendment L1: recognition predicts BASE-DSL production use (targets from the
                                       # inlined corpus, dreams from the base-form prior) and conditions a base-DSL
                                       # grammar; library abstractions stay in the unconditioned phase only


def _eq(a, b) -> bool:
    return a is not None and b is not None and a.shape == b.shape and bool((a == b).all())


class WakeSleepLearner:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.library = Library()
        self.logw: dict = dict(dsl.INNATE_LOGW)
        self.logw_base: dict = dict(dsl.INNATE_LOGW)   # base-form prior (recog_base): fitted to the inlined corpus
        self.recog: Recognizer | None = None
        self.ranker = Ranker()
        self.memory: list[dict] = []
        self.history: list[dict] = []
        self.n_sleeps = 0
        self._reg: Registry | None = None

    # ------------------------------------------------------------------------------------------- grammar
    @property
    def reg(self) -> Registry:
        if self._reg is None:
            self._reg = self.library.registry() if self.cfg.use_library else Registry()
        return self._reg

    def base_logw(self) -> dict:
        if self.cfg.uniform:
            return {}
        if not self.cfg.learn_prior or self.cfg.cdream:
            return dict(dsl.INNATE_LOGW)
        return dict(self.logw)

    @property
    def rec_reg(self) -> Registry:
        """Registry the recognition model predicts over: the base DSL under recog_base, else the full registry."""
        if self.cfg.recog_base:
            if getattr(self, "_base_reg", None) is None:
                self._base_reg = Registry()
            return self._base_reg
        return self.reg

    def rec_prior_logw(self) -> dict:
        """Unconditional log-weights over the recognition registry (base-form prior under recog_base)."""
        if self.cfg.recog_base and not self.cfg.uniform and self.cfg.learn_prior and not self.cfg.cdream:
            return dict(self.logw_base)
        return self.base_logw()

    def has_recognizer(self) -> bool:
        return (self.cfg.use_recognition and not self.cfg.uniform and self.recog is not None
                and set(self.recog.vocab) == set(vocab_of(self.rec_reg)[0]))

    def base_logp(self) -> dict:
        """Per-type normalised log-probabilities of the unconditional grammar over the recognition vocabulary."""
        voc, typ = vocab_of(self.rec_reg)
        lw = self.rec_prior_logw()
        by: dict = {}
        for n in voc:
            by.setdefault(typ[n], []).append(n)
        out = {}
        for t, ns in by.items():
            ws = [lw.get(n, 0.0) for n in ns]
            m = max(ws)
            z = m + math.log(sum(math.exp(w - m) for w in ws))
            for n, w in zip(ns, ws):
                out[n] = w - z
        return out

    def grammar_for(self, feats: np.ndarray | None) -> Grammar:
        """Recognition-conditioned grammar if a recognizer is available, else the unconditioned one."""
        lw = self.base_logw()
        if feats is not None and self.has_recognizer():
            lw = self.recog.task_logw(feats, self.base_logp(), self.cfg.eps_mix)
            return Grammar(self.rec_reg, lw)
        return Grammar(self.reg, lw)

    def phases_for(self, feats, budget: int) -> list:
        """[(name, grammar, budget)]. Portfolio: the budget is split 50/50 between the recognition-conditioned grammar
        and the unconditioned learned grammar (in that order). Without a recognizer the two are the same grammar and
        a single search gets the whole budget (running the identical search twice would only waste evaluations)."""
        G_u = Grammar(self.reg, self.base_logw())
        if not self.has_recognizer():
            return [("uncond", G_u, budget)]
        G_c = self.grammar_for(feats)
        if not self.cfg.portfolio:
            return [("cond", G_c, budget)]
        b1 = budget // 2
        return [("cond", G_c, b1), ("uncond", G_u, budget - b1)]

    # ------------------------------------------------------------------------------------------- wake
    def rank_order(self, found, task) -> list:
        if not found:
            return []
        if self.cfg.rank == "random":
            rng = np.random.default_rng(zlib.crc32(task.uid.encode()) + self.cfg.seed)
            return [int(i) for i in rng.permutation(len(found))]
        if self.cfg.rank == "learned" and self.ranker.w is not None:
            X = np.stack([program_features(f, found, task.demo_in, task.demo_out, task.test_in, self.reg)
                          for f in found])
            s = self.ranker.score(X)
            return sorted(range(len(found)), key=lambda i: (-s[i], -found[i].lp, i))
        return sorted(range(len(found)), key=lambda i: (-found[i].lp, i))

    def search(self, task, feats, budget: int) -> tuple:
        """Run the wake phases; returns (found (union, distinct test predictions), phase records, total evals,
        search cpu). Evaluations of later phases are offset by the evaluations already spent, so `evals` of every
        Found counts total evaluations. Selection prior of a program: under a portfolio, the log of the 50/50
        mixture of its probabilities under the two grammars searched; else its log prior under the one grammar."""
        cfg = self.cfg
        colors = task.colors()
        clear_cache()
        phases = self.phases_for(feats, budget)
        union: dict = {}
        found: list = []
        recs = []
        spent, cpu = 0, 0.0
        for name, G, b in phases:
            res = enumerate_programs(task.demo_in, task.demo_out, task.test_in, G, b, colors=colors,
                                     patience=cfg.patience, max_found=cfg.max_found, time_limit=cfg.time_limit,
                                     observe=getattr(self, "_observe", None))
            recs.append({"phase": name, "budget": b, "evals": res.evals, "first": res.first_evals,
                         "n_found": len(res.found), "cpu": res.cpu, "levels": res.levels})
            for f in res.found:
                k = b"".join((p.tobytes() + bytes(p.shape)) if p is not None else b"-" for p in f.preds)
                if k in union:
                    union[k].dup += 1 + f.dup
                    continue
                f.evals += spent
                union[k] = f
                found.append(f)
            spent += res.evals
            cpu += res.cpu
        if len(phases) > 1 and found:
            lps = []
            for _, G, _ in phases:
                pr = G.productions(colors)
                lps.append({n: l for t in pr for n, _, l in pr[t]})
            for f in found:
                ns = names(f.expr)
                a = [sum(lp.get(n, -50.0) for n in ns) for lp in lps]
                m = max(a)
                f.lp = m + math.log(sum(math.exp(v - m) for v in a) / len(a))
        return found, recs, spent, cpu

    @staticmethod
    def needed_budget(phases: list) -> int | None:
        """Smallest wake budget under which the same (deterministic, prefix-consistent) phase schedule would have
        found a consistent program: one phase -> its first; 50/50 portfolio -> 2 * min over phases of the
        phase-local first."""
        firsts = [p["first"] for p in phases if p["first"] is not None]
        if not firsts:
            return None
        return firsts[0] if len(phases) == 1 else 2 * min(firsts)

    def wake(self, task, learn: bool = True, budget: int | None = None) -> dict:
        cfg = self.cfg
        t0 = time.process_time()
        feats = task_features(task.demo_in, task.demo_out)
        found, phases, spent, scpu = self.search(task, feats, budget or cfg.budget)
        first_evals = min((f.evals for f in found), default=None)
        order = self.rank_order(found, task)
        verified: list = [None] * len(found)
        rX, ry = [], []
        if task.alt_demos and found:
            for i in order[:cfg.verify_k]:
                f = found[i]
                ok = True
                for sup in task.alt_demos:
                    for x, y in sup:
                        if not _eq(run_safe(f.expr, x, self.reg), y):
                            ok = False
                            break
                    if not ok:
                        break
                verified[i] = ok
                rX.append(program_features(f, found, task.demo_in, task.demo_out, task.test_in, self.reg))
                ry.append(float(ok))
        corpus = None
        if found:
            if task.alt_demos:
                ver = [i for i in order if verified[i]]
                pick = ver[0] if ver else None
            else:
                pick = order[0]
            if pick is not None:
                corpus = to_str(inline(found[pick].expr, self.library.by_name())) if cfg.use_library else \
                    to_str(found[pick].expr)
        rec = {
            "uid": task.uid, "feats": feats, "demo_in": task.demo_in, "demo_out": task.demo_out,
            "test_in": task.test_in, "solved": bool(found), "n_found": len(found),
            "found": [{"text": f.text, "lp": f.lp, "evals": f.evals, "dup": f.dup, "verified": verified[i]}
                      for i, f in enumerate(found)],
            "order": order, "selected": found[order[0]].text if found else None, "corpus": corpus,
            "evals": spent, "first_evals": first_evals, "search_cpu": scpu, "phases": phases,
            "levels": max(p["levels"] for p in phases), "needed_budget": self.needed_budget(phases),
            "abstractions_used": sorted({n for n in names(found[order[0]].expr)
                                         if n in self.reg.prims and self.reg.prims[n].group == "invented"})
            if found else [],
            "cpu": time.process_time() - t0, "ranker_X": rX, "ranker_y": ry, "lib_size": len(self.library.items),
        }
        if learn:
            self.memory.append(rec)
        rec["_preds"] = [found[i].preds for i in order]
        rec["_found_order"] = [found[i].text for i in order]
        return rec

    # ------------------------------------------------------------------------------------------- consolidate
    def corpus(self) -> list:
        return [(m["uid"], parse(m["corpus"])) for m in self.memory if m.get("corpus")]

    def consolidate(self) -> dict:
        t0 = time.process_time()
        corpus = self.corpus()
        new = []
        if self.cfg.cdream:
            return {"new": [], "corpus": len(corpus), "lib_size": 0, "cpu": time.process_time() - t0}
        if self.cfg.use_library and corpus:
            mem = {m["uid"]: m for m in self.memory}

            def verify(uid, e2, reg):
                m = mem[uid]
                try:
                    return all(_eq(run(e2, x, reg), y) for x, y in zip(m["demo_in"], m["demo_out"]))
                except EvalError:
                    return False
            grids = [m["demo_in"][0] for m in self.memory[:24]]
            bits = {n: -lp / math.log(2) for n, lp in self.base_logp().items()}
            new = self.library.compress(corpus, max_new=self.cfg.max_new, min_tasks=self.cfg.min_tasks,
                                        probes=ProbeSet(grids), verify=verify, bits=bits,
                                        min_score=self.cfg.min_score_bits)
            self._reg = None
        self.refit_prior()
        info = {"new": [a.name + " = " + to_str(a.body) for a in new], "corpus": len(corpus),
                "lib_size": len(self.library.items), "cpu": time.process_time() - t0}
        return info

    def rewritten_corpus(self) -> list:
        c = self.corpus()
        return self.library.rewrite_corpus(c) if self.cfg.use_library else c

    def refit_prior(self) -> None:
        cnt = Counter()
        for _, e in self.rewritten_corpus():
            cnt.update(counts_of(names(e)))
        voc, _ = vocab_of(self.reg)
        a = self.cfg.alpha
        self.logw = {n: math.log(a * math.exp(dsl.INNATE_LOGW.get(n, 0.0)) + cnt.get(n, 0)) for n in voc}
        if self.cfg.recog_base:
            cb = Counter()
            for _, e in self.corpus():                     # stored in base form (inlined)
                cb.update(counts_of(names(e)))
            vb, _ = vocab_of(self.rec_reg)
            self.logw_base = {n: math.log(a * math.exp(dsl.INNATE_LOGW.get(n, 0.0)) + cb.get(n, 0)) for n in vb}

    # ------------------------------------------------------------------------------------------- sleep
    def sleep(self) -> dict:
        cfg = self.cfg
        t0 = time.process_time()
        self.n_sleeps += 1
        voc, typ = vocab_of(self.rec_reg)
        idx = {n: i for i, n in enumerate(voc)}
        Xr, Cr = [], []
        mem = {mm["uid"]: mm for mm in self.memory}
        targets = self.corpus() if cfg.recog_base else self.rewritten_corpus()
        for uid, e in ([] if cfg.cdream else targets):
            m = mem[uid]
            c = np.zeros(len(voc))
            for n, k in counts_of(names(e)).items():
                if n in idx:
                    c[idx[n]] += k
            Xr.append(m["feats"])
            Cr.append(c)
        dreams_info = {"n": 0, "cpu": 0.0}
        Xd, Cd = [], []
        if cfg.use_dreams and self.memory and cfg.n_dreams > 0:
            td = time.process_time()
            if cfg.cdream:
                G = Grammar(Registry(), dict(dsl.INNATE_LOGW))
            elif cfg.recog_base:
                G = Grammar(self.rec_reg, self.rec_prior_logw())
            else:
                G = Grammar(self.reg, self.base_logw())
            sets = [m["demo_in"] for m in self.memory]
            ds = make_dreams(G, sets, cfg.n_dreams, seed=cfg.seed * 1000 + self.n_sleeps, temp=cfg.dream_temp)
            for e, xs, ys in ds:
                c = np.zeros(len(voc))
                for n, k in counts_of(names(e)).items():
                    if n in idx:
                        c[idx[n]] += k
                Xd.append(task_features(xs, ys))
                Cd.append(c)
            dreams_info = {"n": len(ds), "cpu": time.process_time() - td,
                           "top_prods": Counter(n for e, _, _ in ds for n in set(names(e))).most_common(8)}
        rec_info = None
        if Xr or Xd:
            X = np.array(Xr + Xd)
            C = np.array(Cr + Cd)
            w = np.array([1.0] * len(Xr) + ([cfg.dream_weight * max(1, len(Xr)) / len(Xd)] * len(Xd) if Xd else []))
            self.recog = Recognizer(voc, typ, DIM, cfg.hidden, seed=cfg.seed + self.n_sleeps)
            rec_info = self.recog.fit(X, C, w, epochs=cfg.epochs)
            if Xr:
                rec_info["nll_real"] = self.recog.nll(np.array(Xr), np.array(Cr)) / max(1.0, np.array(Cr).sum() / len(Cr))
        rk = [] if cfg.cdream else [(x, y, m["uid"]) for m in self.memory
                                     for x, y in zip(m.get("ranker_X", []), m.get("ranker_y", []))]
        if rk:
            rinfo = self.ranker.fit(np.array([r[0] for r in rk]), np.array([r[1] for r in rk]),
                                    np.array([r[2] for r in rk]))
        else:
            rinfo = {"n": 0}
        info = {"sleep": self.n_sleeps, "real": len(Xr), "dreams": dreams_info, "recog": rec_info,
                "ranker": rinfo, "cpu": time.process_time() - t0}
        return info

    # ------------------------------------------------------------------------------------------- persistence
    def state(self) -> dict:
        mem = []
        for m in self.memory:
            mem.append({k: v for k, v in m.items() if not k.startswith("_")})
        return {"cfg": asdict(self.cfg), "library": self.library.to_dict(), "logw": self.logw,
                "logw_base": self.logw_base,
                "recog": None if self.recog is None else self.recog.to_dict(), "ranker": self.ranker.to_dict(),
                "memory": mem, "history": self.history, "n_sleeps": self.n_sleeps}

    def save(self, path) -> None:
        with gzip.open(path, "wb") as f:
            pickle.dump(self.state(), f, protocol=4)

    @staticmethod
    def from_state(st: dict, **overrides) -> "WakeSleepLearner":
        cfg = Config(**{**st["cfg"], **overrides})
        L = WakeSleepLearner(cfg)
        L.library = Library.from_dict(st["library"])
        L.logw = dict(st["logw"])
        L.logw_base = dict(st.get("logw_base", dsl.INNATE_LOGW))
        L.recog = None if st["recog"] is None else Recognizer.from_dict(st["recog"])
        L.ranker = Ranker.from_dict(st["ranker"])
        L.memory = list(st["memory"])
        L.history = list(st.get("history", []))
        L.n_sleeps = st.get("n_sleeps", 0)
        return L

    @staticmethod
    def load(path, **overrides) -> "WakeSleepLearner":
        with gzip.open(path, "rb") as f:
            st = pickle.load(f)
        return WakeSleepLearner.from_state(st, **overrides)
