"""What the campaigns compute. Every campaign: ``plan(name)`` (units, arms, budget, question, predictions, all before the first number) and ``job(plan, job)`` -> rows."""
import json
import time

import numpy as np
import torch

from swm2.investigation import meta as M
from swm2.v3cpu import host as H
from swm2.v3cpu import panel as PA
from swm2.v3cpu import practice as PR
from swm2.v3cpu import views as VI
from swm2.v3cpu import work as WO

WRITERS = (1, 2, 3, 4)


def kind_of(name):
    return name.split("-")[0]


class Fork:
    """AR31-01: the trained writers of V45 (main.flat.1-4) on persistent eight-to-32 forks. ``fork-dev``: development salt; ``fork-confirm``: fresh salts, planned after development."""
    KINDS = ("tables", "mech", "newmech")

    @classmethod
    def plan(cls, name):
        salt, B = {"fork-dev": (2001, 64), "fork-dev2": (2002, 64), "fork-confirm": (2101, 192)}[name]
        units, jobs = {}, []
        for k in cls.KINDS:
            h = H.Host(k, B, salt)
            units[k] = [{"family": h.source[i], "task": f"{k} {i}", "seed": s, "query": h.query[i]} for i in range(B) for s in WRITERS if not h.repeats[i]]
            jobs += [f"{k}.{s}" for s in WRITERS] + [f"{k}.conventional"]
        return {"run": name, "mode": "acquisition", "units": units, "jobs": jobs, "budget": PA.CAP, "cost_unit": "microseconds of one core from a frozen price list (WORK.json)", "margin": 0.01, "salt": salt, "B": B,
                "variants": PA.VARIANTS, "writers": [f"main.flat.{s}" for s in WRITERS], "baseline": "mixture of all conventional learners, members and shares chosen on practice problems per number of rows (V45)",
                "fixed": "tuned ordinary network, settings chosen on practice problems at 32 rows, four members, refitted from scratch",
                "transform": "mean, scale, imputation and clipping of rows 1 to 8 in every arm; arms named refit use all their rows",
                "question": "How much does one persistent state gain from 24 further rows, and which part of the process limits it?",
                "predictions": {"beliefs fixed too early": "variant exact beats variant built at 32 rows by at least 0.01", "one fresh reading is what the writer was trained for": "restart32 beats active32 of every variant by at least 0.01",
                                "coordinates move the curve": "restart32 refit beats restart32 by at least 0.01, and conventional learners gain as much", "children cannot express it": "even the best mixture of the children on the judging rows "
                                "does not beat baseline32", "more computation is enough": "compute32 is as good as active32"}}

    @staticmethod
    def job(plan, job):
        kind, who = job.split(".")
        h, work, rows = H.Host(kind, plan["B"], plan["salt"]), WO.Table(), []
        ok = [i for i in range(h.B) if not h.repeats[i]]
        if who == "conventional":
            for i in ok:
                rows += PA.ordinary(h, i, work)
        else:
            m = M.load(f"main.flat.{who}")
            for i in ok:
                rows += PA.learned(h, i, m, work, int(who)) + PA.fresh(h, i, m, work, int(who))
        return [dict(r, run=plan["run"]) for r in rows]


class Axes:
    """Review R000032/F78: is the lead of forests at 32 rows owed to the axes of the inputs? The same forks in original, permuted and rotated coordinates."""
    KINDS = ("tables", "mech", "newmech")

    @classmethod
    def plan(cls, name):
        salt, B = {"axes-dev": (2003, 64)}[name]
        units, jobs = {}, []
        for k in cls.KINDS:
            h = H.Host(k, B, salt)
            units[k] = [{"family": h.source[i], "task": f"{k} {i}", "seed": s, "query": h.query[i]} for i in range(B) for s in WRITERS if not h.repeats[i]]
            jobs += [f"{k}.{s}" for s in WRITERS] + [f"{k}.conventional"]
        return {"run": name, "mode": "acquisition", "units": units, "jobs": jobs, "budget": PA.CAP, "cost_unit": "microseconds of one core from a frozen price list (WORK.json)", "margin": 0.01, "salt": salt, "B": B, "views": list(VI.VIEWS),
                "writers": [f"main.flat.{s}" for s in WRITERS], "transform": "coordinates of rows 1 to 8, then a rotation or permutation of the inputs with at least 6 different values among them; the same for every learner",
                "question": "Does the lead of the forest over the writer at 32 rows live in the axes of the inputs?",
                "screen": "If rotation takes at least 0.01 from the lead of the forest over the writer (fresh start, 32 rows) with an interval over sources and writers above zero and permutation does not, coordinate-sensitive structure comes "
                          "first. A weaker forest alone earns no gain. Else, if a fresh start beats the carried state by 0.01 with a positive lower end, stale beliefs and moments are separated. If neither: room of the best child first.",
                "predictions": {"missing axis structure": "the forest loses, writer and network do not; the lead of the forest over the writer shrinks by 0.01 or more", "poor updating": "the lead of the forest stays under rotation"}}

    @staticmethod
    def job(plan, job):
        kind, who = job.split(".")
        h, work, rows = H.Host(kind, plan["B"], plan["salt"]), WO.Table(), []
        m = None if who == "conventional" else M.load(f"main.flat.{who}")
        for v in plan["views"]:
            w = VI.View(h, v)
            for i in range(h.B):
                if not h.repeats[i]:
                    rows += PA.axes_ordinary(w, i, work) if m is None else PA.axes(w, i, m, work, int(who))
        return [dict(r, run=plan["run"]) for r in rows]


class Relate:
    """The sequential learner over relations and its controls on persistent forks. ``relate-dev``: the very problems of ``fork-dev``, whose conventional learners are taken from its checked records."""
    KINDS = ("tables", "mech", "newmech")
    CUTS = ("beliefs", "swap", "pool", "flip", "forget", "silent")

    @classmethod
    def plan(cls, name):
        salt, B, borrow, seeds = {"relate-dev": (2001, 64, "fork-dev", (1, 2, 3, 4)), "relate-confirm": (2102, 192, None, (1, 2, 3, 4))}[name]
        models = {f"{r}.{s}": f"rel.{r}.{s}" for r in ("learned", "descent", "none", "blind") for s in seeds}
        units, jobs = {}, []
        for k in cls.KINDS:
            h = H.Host(k, B, salt)
            units[k] = [{"family": h.source[i], "task": f"{k} {i}", "seed": s, "query": h.query[i]} for i in range(B) for s in seeds if not h.repeats[i]]
            jobs += [f"{k}.{m}" for m in models] + ([] if borrow else [f"{k}.conventional", f"{k}.scaled"])
        return {"run": name, "mode": "acquisition", "units": units, "jobs": jobs, "budget": PA.CAP, "cost_unit": "microseconds of one core from frozen price lists (WORK.json, WORK_RELATE.json)", "margin": 0.01, "salt": salt, "B": B,
                "models": {m: dict(name=n, sha256=digest_of(n), info={k: v for k, v in torch.load(PR.path(n), weights_only=True)["info"].items()}) for m, n in models.items()}, "borrow": borrow, "cuts": list(cls.CUTS),
                "transform": "mean, scale, imputation and clipping of rows 1 to 8 in every arm; restart32 refit uses all 32",
                "question": "Does a learner that revises competing similarities by their own failures gain as much from 24 further rows as conventional learners, and does its trained revision matter beyond trained first expectations?",
                "predictions": {"representation was the limit": "learned: lead at 32 at least as large as at 8 (extra progress not below -0.01), best mixture of its hypotheses beats baseline32",
                                "trained revision matters": "learned beats descent and none at 32 rows by at least 0.01; cutting the failure signal (silent) or swapping it between hypotheses costs at least 0.01",
                                "only the family of similarities matters": "none or descent does as well as learned"},
                "late feedback": {"asked by": "R000034/F80", "arms": "one intact state after eight rows, the same bytes in every arm; messages about failures (derivatives and summaries together) after row 8 are its own, those of the most similar "
                                  "problem of another source, those of the next hypothesis, or none; beliefs locked; rival trained without such messages: blind",
                                  "passes if": "learned beats the stronger of none and descent at 32 rows by at least 0.01 with the interval above zero, and late donor is worse than late own with the interval above zero",
                                  "credit for investigation only if": "learned beats blind as well"}}

    @staticmethod
    def job(plan, job):
        kind, who = job.split(".", 1)
        h, work, rows = H.Host(kind, plan["B"], plan["salt"]), WO.Table(), []
        ok = [i for i in range(h.B) if not h.repeats[i]]
        if who == "conventional":
            for i in ok:
                rows += PA.ordinary(h, i, work)
        elif who == "scaled":
            for i in ok:
                rows += PA.opponents(h, i)
        else:
            q = plan["models"][who]
            if digest_of(q["name"]) != q["sha256"]:
                raise SystemExit(f"{q['name']} is not the network of the plan")
            m, (rule, s) = PR.load(q["name"]), who.rsplit(".", 1)
            for i in ok:
                rows += PA.related(h, i, m, work, int(s), rule, plan["cuts"] if rule == "learned" else ())
        return [dict(r, run=plan["run"]) for r in rows]


class Lives:
    """Parts 5 and 6: twelve problems of one origin after another. What does a problem cost less because of the earlier ones, and whose doing is it?"""
    KINDS = {"straight": dict(turned=False), "turned": dict(turned=True), "return": dict(turned=False, order=(0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0)), "same": dict(same=True), "other": dict(same=False),
             "one operation": dict(steps=1), "two operations": dict(steps=2), "unknown operation": dict(steps=1, unknown=True)}
    ARMS = ("none", "memory", "inputs", "directions", "programs", "invented", "unwritten", "untracked", "fixed", "shuffled", "misleading", "sir", "told")
    T, CUTS, AT = 12, (8, 16, 32), (0, 1, 3, 7, 11)

    @classmethod
    def draw(cls, kind, salt, B):
        from swm2.investigation import episodes as E
        from swm2.v3cpu import lives as LI
        k = dict(cls.KINDS[kind])
        return LI.real_life(("lives", salt, kind), B, cls.T, "held", **k) if "same" in k else LI.life(("lives", salt, kind), B, cls.T, fams=E.HELD_FAM, **k)

    @classmethod
    def plan(cls, name):
        salt, B, seeds = {"lives-dev": (3001, 24, (1, 2, 3, 4)), "lives-confirm": (3102, 64, (1, 2, 3, 4))}[name]
        models = {f"{q}.{s}": n for s in seeds for q, n in (("relations", f"rel.learned.{s}"), ("origins", f"org.{s}"))} | {"space": "space.0"}
        units = {}
        for k in cls.KINDS:
            _, D, _ = cls.draw(k, salt, B)
            units[k] = [{"life": b, "source": d.get("table") or f"domain {b}", "kind of function": d.get("fam", "")} for b, d in enumerate(D)]
        return {"run": name, "salt": salt, "B": B, "problems": cls.T, "cuts": list(cls.CUTS), "seeds": list(seeds), "arms": list(cls.ARMS), "units": units, "jobs": [f"{k}.{s}" for k in cls.KINDS for s in seeds] + [f"{k}.conventional" for k in cls.KINDS],
                "models": {m: dict(name=n, sha256=digest_of(n)) for m, n in models.items()},
                "question": "Does experience with earlier problems of an origin make the next one cheaper, in inputs and in coordinates the learner had to find itself, and does a memory that does not apply do harm?",
                "worlds": "kinds of functions never used in any training; new domains; straight: few of the given inputs matter; turned: few directions, no single input; return: a second origin from problem 6 to 9; same and other: tables never "
                          "used in training, always the same column asked for, or another one every time; one and two operations: problems depend on two hidden quantities computed from the inputs, which come in units of their own; unknown operation: one the learner has no word for. programs: from the operations it was given; invented, memory and its variants: also with an operation of its own for the origin, a point of a space learned from random functions (space.py)",
                "predictions": {"the record of inputs carries over": "straight: memory over none at least 0.02 at 32 rows in problems 7 to 12, memory over shuffled and misleading above zero",
                                "coordinates are found": "turned: memory over inputs and over fixed above zero at 32 rows in problems 7 to 12, directions over sir above zero; growing from problem 2 to 12",
                                "quantities are found": "one and two operations: programs over inputs and over shuffled at least 0.05 at 32 rows in problems 7 to 12, growing; memory not more than 0.02 behind programs; unknown operation: smaller but above zero",
                                "operations are invented": "unknown operation: invented over programs above zero at 32 rows in problems 7 to 12; one and two operations: invented not more than 0.01 behind programs",
                                "trust is learned": "memory over untracked above zero in turned; other: memory not worse than none by more than 0.005",
                                "nothing but more hypotheses": "shuffled and misleading, which cost the same, gain as much as memory"},
                "margin": 0.01}

    @classmethod
    def job(cls, plan, job):
        from swm2.v3cpu import factors as FA
        from swm2.v3cpu import origins as OR
        from swm2.v3cpu import programs as PG
        from swm2.v3cpu import remember as RM
        from swm2.v3cpu import rivals as RI
        from swm2.v3cpu import space as SP
        from swm2.investigation import episodes as E
        kind, who = job.split(".")
        P, D, home = cls.draw(kind, plan["salt"], plan["B"])
        base = [dict(run=plan["run"], kind=kind, life=b) for b in range(plan["B"])]
        if who == "conventional":
            rows = []
            for b in range(plan["B"]):
                r = RI.life(P, b, "tables" if "same" in cls.KINDS[kind] else "mech", cls.AT)
                rows += [dict(base[b], arm=f"conventional {a}", at=list(cls.AT), loss=[r[a][t] for t in cls.AT]) for a in r]
            return rows
        for q in (f"relations.{who}", f"origins.{who}", "space"):
            if digest_of(plan["models"][q]["name"]) != plan["models"][q]["sha256"]:
                raise SystemExit("not the network of the plan")
        m, o = PR.load(plan["models"][f"relations.{who}"]["name"]), RM.load_origins(plan["models"][f"origins.{who}"]["name"])
        worlds = "same" not in cls.KINDS[kind]
        truth, rows = FA.true_directions(D, E.D) if worlds else None, []
        t0 = time.process_time()
        maps = OR.rests(m, P)
        rest_s, t0 = (time.process_time() - t0) / plan["B"] / cls.T, time.process_time()
        given = PG.written(m, P, E.D, others=False)
        give_s, t0 = (time.process_time() - t0) / plan["B"] / cls.T, time.process_time()
        written = PG.written(m, P, E.D, space=SP.load(plan["models"]["space"]["name"]))
        write_s = (time.process_time() - t0) / plan["B"] / cls.T
        hit = [[[float(np.mean([PG.tidy(p) in w["kept"][b] for p in D[b]["made"]])) for w in given[1:]] for b in range(plan["B"])] if "steps" in cls.KINDS[kind] else None][0]
        found = np.array([FA.caught(g, D) for g in maps]).T if worlds else None              # [B, T - 1]
        for arm in plan["arms"]:
            if arm == "told" and not worlds:
                continue
            t0 = time.process_time()
            with torch.no_grad():
                L, S, _ = OR.live_through(m, o, P, cls.CUTS, arm="programs" if arm == "invented" else arm, truth=truth, maps=maps, written=given if arm == "programs" else written)
            cost = (time.process_time() - t0) / plan["B"] / cls.T + rest_s * (arm not in ("none", "inputs", "programs", "invented", "sir", "told")) + (give_s if arm == "programs" else write_s) * (arm not in ("none", "inputs", "directions", "unwritten", "sir", "told"))
            L = torch.stack([torch.stack(x, 1) for x in L], 1).numpy()
            share = {k: np.array([[x[0].get(k, torch.zeros(1)).expand(plan["B"]).numpy(), x[-1].get(k, torch.zeros(1)).expand(plan["B"]).numpy()] for x in S]) for k in ("inputs", "directions", "programs")}
            for b in range(plan["B"]):
                rows.append(dict(base[b], seed=int(who), arm=arm, loss=L[b].round(5).tolist(), share={k: v[:, :, b].round(3).tolist() for k, v in share.items()}, seconds=round(cost, 4),
                                 **({"found": found[b].round(4).tolist()} if arm == "memory" and worlds else {}), **({"exact": hit[b]} if arm == "memory" and hit else {}),
                                 **({"kept": [[repr(p) for p in w["kept"][b]] for w in (given if arm == "programs" else written)[1:]]} if arm in ("programs", "invented") else {})))
        for b in range(plan["B"]):
            r = RI.on_quantities(P, given, b, "mech" if worlds else "tables", cls.AT)
            rows.append(dict(base[b], seed=int(who), arm="conventional on the kept quantities", at=list(cls.AT[1:]), late=[r[t] for t in cls.AT[1:]]))
        return rows


class Cultures:
    """Is an operation nobody gave the learner invented, kept, told from others and used, and does the next origin cost less because of it?"""
    SETS = {"cultures-dev": (3301, 8, 8), "cultures-confirm": (3402, 16, 8)}
    T = 9

    @classmethod
    def plan(cls, name):
        from swm2.v3cpu import cultures as CU
        from swm2.v3cpu import lives as LI
        salt, W, N = cls.SETS[name]
        models = {f"relations.{s}": f"rel.learned.{s}" for s in (1, 2, 3, 4)} | {"space": "space.0"}
        return {"run": name, "salt": salt, "worlds": W, "origins": N, "problems": cls.T, "cuts": list(CU.CUTS), "operations": list(LI.UNKNOWN), "arms": list(CU.ARMS), "jobs": [f"world.{w}" for w in range(W)], "learner": [1 + w % 4 for w in range(W)],
                "models": {m: dict(name=n, sha256=digest_of(n)) for m, n in models.items()},
                "question": "In a part of the world whose origins share one operation the learner has no word for: is it invented, validated, retained, told from others, and does the next origin cost less because of it?",
                "unit": "a culture (one operation in one world); intervals over cultures, each learner seed serves two worlds",
                "arms mean": CU.__doc__,
                "predictions": {"an operation is invented within an origin": "within over given above zero at 32 rows after 4 to 8 problems of an origin",
                                "experience of other origins makes the next one cheaper": "carried over within at least 0.02 at 32 rows in origins 5 to 8, lower bound above zero, and larger than in origins 2 and 3; also after the first three problems of an origin",
                                "it is what was invented here": "carried over others above zero in origins 5 to 8; others not worse than within by more than 0.01",
                                "the right word is found again": "bank not worse than carried by more than 0.01, better than others",
                                "against it": "carried and others gain alike (more functions, no knowledge), or nothing passes validation"},
                "margin": 0.02}

    @classmethod
    def job(cls, plan, job):
        from swm2.investigation import episodes as E
        from swm2.v3cpu import cultures as CU
        from swm2.v3cpu import space as SP
        w = int(job.split(".")[1])
        s = plan["learner"][w]
        for q in (f"relations.{s}", "space"):
            if digest_of(plan["models"][q]["name"]) != plan["models"][q]["sha256"]:
                raise SystemExit("not the network of the plan")
        t = time.process_time()
        rows, log = CU.live(PR.load(plan["models"][f"relations.{s}"]["name"]), SP.load(plan["models"]["space"]["name"]), ("cultures", plan["salt"], w), plan["operations"], N=plan["origins"], T=plan["problems"], fams=E.HELD_FAM, D=E.D)
        return [dict(r, run=plan["run"], world=w, seed=s) for r in rows] + [dict(run=plan["run"], world=w, seed=s, culture=c, log=l) for c, l in enumerate(log)] + [dict(run=plan["run"], world=w, seconds=round(time.process_time() - t))]


class Stream:
    """One unlabelled stream of origins made with several unknown operations: is experience sorted by prediction alone, and does the next origin cost less because of it? (DESIGN_STREAM.md, R000041/F88)"""
    SETS = {"stream-dev": (3601, 16, 16), "stream-confirm": (3402, 24, 16)}
    T = 9

    @classmethod
    def plan(cls, name):
        from swm2.v3cpu import stream as ST
        salt, W, N = cls.SETS[name]
        if name.endswith("confirm"):
            return cls.confirm(name, salt, W, N)
        models = {f"relations.{s}": f"rel.learned.{s}" for s in (1, 2, 3, 4)} | {"space": "space.0"}
        return {"run": name, "salt": salt, "worlds": W, "origins": N, "problems": cls.T, "cuts": [8, 16, 32], "streams": [[list(o) for o in ST.PAIRS[w % 2]] for w in range(W)], "arms": list(ST.ARMS), "jobs": [f"world.{w}" for w in range(W)],
                "learner": [1 + (w // 2) % 4 for w in range(W)], "models": {m: dict(name=n, sha256=digest_of(n)) for m, n in models.items()},
                "question": "Without labels: which origins share an operation, is it kept, revised and told from others by prediction, and does the next origin cost less because of it?",
                "unit": "a stream; two partner streams a world, four worlds a training; intervals nested (READING_RULES_LIVES_CULTURES.md, 2)", "arms mean": ST.__doc__,
                "predictions": {"reuse without labels": "stream over within at least 0.01 at 32 rows, problems 5 to 9 of origins 9 to 16, lower bound above zero, and stream over swap with a lower bound above zero",
                                "sorting by prediction is enough": "stream not worse than grouped by more than 0.01",
                                "judging is worth its price": "stream over pooled and stream over recent, lower bounds above zero",
                                "against it": "stream like within while grouped is better: the host's sorting carried V56; swap does no harm: more functions, no knowledge; recent as good: keep the simpler rule"},
                "margin": 0.01}

    @classmethod
    def confirm(cls, name, salt, W, N):
        """PREREG_STREAM_CONFIRM.md: the same mechanism on operations nobody developed with"""
        import hashlib
        import os
        from swm2.v3cpu import stream as ST
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "v3cpu")
        text = {f: hashlib.sha256(open(os.path.join(here, f), "rb").read()).hexdigest() for f in ("PREREG_STREAM_CONFIRM.md", "FRESH_OPERATIONS.json")}
        models = {f"relations.{s}": f"rel.learned.{s}" for s in (1, 2, 3, 4)} | {"space": "space.0"}
        return {"run": name, "salt": salt, "worlds": W, "origins": N, "problems": cls.T, "cuts": [8, 16, 32], "streams": [[list(o) for o in ST.FRESH_PAIRS[w % 6]] for w in range(W)], "arms": list(ST.CONFIRM), "jobs": [f"world.{w}" for w in range(W)],
                "learner": [1 + w // 6 for w in range(W)], "models": {m: dict(name=n, sha256=digest_of(n)) for m, n in models.items()}, "fresh operations": list(ST.FRESH), "texts": text,
                "question": "Does reuse without labels hold for operations that were never used in development?", "unit": "a stream; two partner streams a world, six worlds a training", "arms mean": ST.__doc__,
                "predictions": {"reuse without labels, fresh operations": "stream over within at least 0.01 at 32 rows, problems 5 to 9 of origins 9 to 16, and stream over swap; both intervals (nested; trainings as units) above zero",
                                "a longer search helps": "long over stream, both intervals above zero", "growth": "stream over within, second minus first half of the origins, both intervals above zero",
                                "judging is worth its price": "stream over recent, both intervals above zero"}, "margin": 0.01}

    @classmethod
    def job(cls, plan, job):
        from swm2.investigation import episodes as E
        from swm2.v3cpu import lives as LI
        from swm2.v3cpu import space as SP
        from swm2.v3cpu import stream as ST
        for o in plan.get("fresh operations", []):                                           # known by name in this process only
            LI.UNKNOWN[o] = ST.FRESH[o]
        w = int(job.split(".")[1])
        s = plan["learner"][w]
        for q in (f"relations.{s}", "space"):
            if digest_of(plan["models"][q]["name"]) != plan["models"][q]["sha256"]:
                raise SystemExit("not the network of the plan")
        t = time.process_time()
        rows, log, _ = ST.live(PR.load(plan["models"][f"relations.{s}"]["name"]), SP.load(plan["models"]["space"]["name"]), ("stream", plan["salt"], w), [tuple(o) for o in plan["streams"][w]], N=plan["origins"], T=plan["problems"],
                               fams=E.HELD_FAM, arms=tuple(plan["arms"]), D=E.D)
        return [dict(r, run=plan["run"], world=w, seed=s) for r in rows] + [dict(run=plan["run"], world=w, seed=s, stream=i, **l) for i, l in enumerate(log)] + [dict(run=plan["run"], world=w, seconds=round(time.process_time() - t))]


class Bodies:
    """One state, only the operation in the slot exchanged: is a learned proposal worth anything to the next problem? (DESIGN_BODIES.md, R000042/F89)"""
    SETS = {"bodies-dev": 3701}
    OTHER = {"length": "wave", "wave": "length", "angle": "nearer", "nearer": "angle"}

    @classmethod
    def plan(cls, name):
        models = {f"relations.{s}": f"rel.learned.{s}" for s in (1, 2, 3, 4)} | {"space": "space.waves12", "learned": "ask.space.waves12", "blind": "askfree.space.waves12"}
        return {"run": name, "salt": cls.SETS[name], "operations": list(cls.OTHER), "histories": 3, "origins of a history": 4, "recipients": 6, "problems": [4, 5, 6, 7, 8], "arms": ["learned", "blind", "random", "random, long", "learned, again", "random, again"],
                "once": ["unchanged", "unchanged, other name", "empty", "true", "wrong operation"], "graphs": ["true pairs", "found"], "jobs": [f"{o}.{s}" for s in (1, 2, 3, 4) for o in cls.OTHER],
                "models": {m: dict(name=n, sha256=digest_of(n)) for m, n in models.items()},
                "question": "With state, graph, prices and keys the same: does an operation found by a learned proposer save loss in the next problems, against a blind prior and random starts at the same seconds?",
                "unit": "a cell (operation x training) of 3 histories crossed with 6 recipient origins; t interval over the 16 cells with the operations as fixed, or over the crossed samples within cells, whichever is wider",
                "predictions": {"learned proposals serve the next problem": "learned over blind and learned over random at least 0.01 at 32 rows (new), graph with the true pairs, lower bounds above zero",
                                "searching again is worth its seconds": "random, again over random, long at least 0.01, same measure, lower bound above zero",
                                "the proposer is still needed then": "learned, again over random, again above zero; if not it is dropped",
                                "the body matters": "wrong operation over learned below zero, true over learned at least zero; unchanged under two names identical",
                                "against it": "blind as good as learned (a prior, no reading), or no difference to random (nats of a rough score)"},
                "margin": 0.01}

    @classmethod
    def job(cls, plan, job):
        from swm2.investigation import episodes as E
        from swm2.v3cpu import bodies as BO
        from swm2.v3cpu import propose as PO
        from swm2.v3cpu import space as SP
        op, s = job.split(".")
        for q in (f"relations.{s}", "space", "learned", "blind"):
            if digest_of(plan["models"][q]["name"]) != plan["models"][q]["sha256"]:
                raise SystemExit("not the network of the plan")
        n, t = {m: v["name"] for m, v in plan["models"].items()}, time.process_time()
        rows, log = BO.experiment(PR.load(n[f"relations.{s}"]), SP.load(n["space"]), PO.load(n["learned"]), PO.load(n["blind"]), ("bodies", plan["salt"], int(s)), op, cls.OTHER[op], E.HELD_FAM,
                                  H=plan["histories"], N=plan["origins of a history"], B=plan["recipients"], T=max(plan["problems"]) + 1, before=min(plan["problems"]), D=E.D)
        return [dict(r, run=plan["run"], seed=int(s)) for r in rows] + [dict(r, run=plan["run"], seed=int(s), search=True) for r in log] + [dict(run=plan["run"], seconds=round(time.process_time() - t))]


class Precision:
    """Does an invented operation become more precise with every further origin, and faster than an ordinary network would? (DESIGN_PRECISION.md)"""
    SETS = {"precision-dev": 3801}

    @classmethod
    def plan(cls, name):
        from swm2.v3cpu import lives as LI
        from swm2.v3cpu import loosen as LO
        models = {f"relations.{s}": f"rel.learned.{s}" for s in (1, 2, 3, 4)} | {"space": "space.waves12"}
        return {"run": name, "salt": cls.SETS[name], "operations": list(LI.UNKNOWN), "origins": list(LO.AT), "recipients": 6, "problems": [4, 5, 6, 7, 8], "arms": list(LO.ARMS), "once": ["unchanged", "unchanged, other name", "empty", "true"],
                "graphs": ["true pairs", "found"], "jobs": [f"{o}.{s}" for s in (1, 2, 3, 4) for o in LI.UNKNOWN], "models": {m: dict(name=n, sha256=digest_of(n)) for m, n in models.items()},
                "question": "Does an invented operation become more precise with every further origin, does that lower the loss of the next problems, and is it more than ordinary training of a network on the same evidence?",
                "unit": "a training of the learner with the four operations averaged (t over four); one history an operation and training",
                "predictions": {"experience makes the operation better": "loosened at 1 origin minus loosened at 16 at least 0.02 at 32 rows (new), true pairs, lower bound above zero",
                                "searching again and leaving the space beat climbing": "loosened over climbed at 16 origins at least 0.01, lower bound above zero",
                                "better than ordinary training": "loosened over network above zero at 2 and at 4 origins (the network is given the true pairs)",
                                "against it": "nothing changes after the first origin, or the network is as good from 4 origins on"},
                "margin": 0.01}

    @classmethod
    def job(cls, plan, job):
        from swm2.investigation import episodes as E
        from swm2.v3cpu import loosen as LO
        from swm2.v3cpu import space as SP
        op, s = job.split(".")
        for q in (f"relations.{s}", "space"):
            if digest_of(plan["models"][q]["name"]) != plan["models"][q]["sha256"]:
                raise SystemExit("not the network of the plan")
        n, t = {m: v["name"] for m, v in plan["models"].items()}, time.process_time()
        rows, log = LO.experiment(PR.load(n[f"relations.{s}"]), SP.load(n["space"]), ("precision", plan["salt"], int(s)), op, E.HELD_FAM, at=tuple(plan["origins"]), B=plan["recipients"], T=max(plan["problems"]) + 1,
                                  before=min(plan["problems"]), D=E.D)
        return [dict(r, run=plan["run"], seed=int(s)) for r in rows] + [dict(r, run=plan["run"], seed=int(s), search=True) for r in log] + [dict(run=plan["run"], seconds=round(time.process_time() - t))]


def digest_of(name):
    import hashlib
    return hashlib.sha256(open(PR.path(name), "rb").read()).hexdigest()


class Wiring:
    """Two made-up units, to show that launcher and reader stop when the contract does not hold. Evidence of nothing."""

    @staticmethod
    def plan(name):
        return {"run": name, "mode": "acquisition", "jobs": ["made.1"], "units": {"made": [{"family": f, "task": "made", "seed": 1, "query": "q" + f} for f in "ab"]}, "budget": 100, "cost_unit": "made up", "margin": 0.01}

    @staticmethod
    def job(plan, job):
        L = {"active8": .5, "active32": .4, "replay32": .5, "noedit32": .4, "restart32": .45, "fixed32": .45, "baseline8": .5, "baseline32": .45}
        return [dict(u, run=plan["run"], variant="made", arm=a, loss=l, cost=10 if "8" in a else 20, distinct=8 if a in ("active8", "replay32", "baseline8") else 32, start="s" + u["family"], end="") for u in plan["units"]["made"]
                for a, l in L.items()]


CAMPAIGNS = {"fork": Fork, "axes": Axes, "relate": Relate, "lives": Lives, "cultures": Cultures, "stream": Stream, "bodies": Bodies, "precision": Precision, "wiring": Wiring}


def calibrate(f):
    """Processor time of every operation at batch one, as it is used, in microseconds: the 10% quantile of many repetitions, because other runs share the machine and only ever add time"""
    import os
    if os.path.exists(f):
        raise SystemExit("the price list exists and is not replaced")
    from swm2.v3cpu import writer as W
    one = WO.Table({o: {"8": 1} for o in ("write", "study", "predict", "believe")})
    m, h, t = M.load("main.flat.1"), H.Host("mech", 12, 2000), {}

    def clock(g, times=9):
        L = []
        for i in range(times):
            c = time.process_time_ns()
            g(i % h.B)
            L.append((time.process_time_ns() - c) / 1000)
        return float(np.quantile(L, 0.1))
    a = [W.Writer(m, h.k[i], h.d[i], one) for i in range(h.B)]
    pub = {(i, n): PA.packed(h, i, n, "frozen") for i in range(h.B) for n in (8, 16, 24, 32, 64, 128)}
    X = lambda i, n: (pub[i, n][0]["X"][0].numpy(), pub[i, n][0]["y"][0].numpy())
    w = [a[i].write(*X(i, 8)) for i in range(h.B)]
    z = [[np.zeros_like(p) for p in w[i][0]] for i in range(h.B)]
    S = (8, 16, 24, 32, 64, 128)
    t["write"] = {n: clock(lambda i: a[i].write(*X(i, n)), 120) for n in S}
    t["study"] = {n: clock(lambda i: a[i].study(w[i][0], z[i], z[i], 0, w[i][2], *X(i, n), 8), 80) / 8 for n in S}
    t["predict"] = {n: clock(lambda i: a[i].forecast(w[i][0], pub[i, 128][0]["X"][0].numpy()[:n]), 200) for n in S}
    t["believe"] = {8: 5.0}
    for origin in ("tables", "mech"):
        for n in (8, 32, 128):
            crowd, net = PA.chosen(origin, n)
            t.setdefault(f"crowd {origin}", {})[n] = clock(lambda i: PA.conventional(h, i, n, "frozen", crowd), 12)
            t.setdefault(f"network {origin}", {})[n] = clock(lambda i: PA.fixed(h, i, n, "frozen", net), 12)
    json.dump({k: {str(n): max(1, round(v)) for n, v in q.items()} for k, q in t.items()}, open(f, "w"), indent=1, sort_keys=True)
    print(open(f).read())


def calibrate_relate(f):
    """The operations of the sequential learner, measured like the others; a forecast is priced for 128 questions whatever their number"""
    import os
    if os.path.exists(f):
        raise SystemExit("the price list exists and is not replaced")
    from swm2.v3cpu import learner as LE
    from swm2.v3cpu import relations as RE
    h, t, one = H.Host("mech", 12, 2000), {}, WO.Table({"relate": {"8": 1}, "relate ahead": {"8": 1}})

    def clock(g, times):
        L = []
        for i in range(times):
            c = time.process_time_ns()
            g(i % h.B)
            L.append((time.process_time_ns() - c) / 1000)
        return float(np.quantile(L, 0.1))
    for K in (6, 32):
        m = RE.Relations(K=K).eval()
        a = [LE.Sequential(m, h.k[i], h.d[i], one) for i in range(h.B)]
        name = "relate" + ("" if K == 6 else f" {K}")
        for n in (8, 16, 24, 32, 64, 128):
            b = [a[i].start([(x, y) for _, x, y in h.rows(i, n)], 0, 8, 1)[0] for i in range(h.B)]
            t.setdefault(name, {})[n] = clock(lambda i: a[i].compute(b[i], 4), 24) / 4 if K == 6 else 1
            t.setdefault(name + " ahead", {})[n] = clock(lambda i: a[i].predict(b[i], h.questions(i)[1]), 36)
    json.dump({k: {str(n): max(1, round(v)) for n, v in q.items()} for k, q in t.items()}, open(f, "w"), indent=1, sort_keys=True)
    print(open(f).read())
