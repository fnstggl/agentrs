"""Freeze first, then draw the confirmation worlds.   python -m swm2.discovery2.freeze  rehearse | freeze | draw

freeze   writes FREEZE.json: hashes of all code, of every checkpoint the confirmation reads, package versions, the plan of the confirmation (what is run, on how many worlds, which arms and controls), thresholds and rules
draw     only afterwards: one random number moves every world, task and problem of the plan to places nobody has looked at; then EXPERIMENT_CONTRACT.json with exact jobs is sealed. A second draw is refused
rehearse the same plan on development worlds with small numbers, jobs ``R.*``: does it run? says nothing about results
"""
from __future__ import annotations

import os
import secrets
import subprocess
import sys
import time

from . import jobs as J
from . import rec as R

FREEZE, DRAW = os.path.join(R.ROOT, "FREEZE.json"), os.path.join(R.ROOT, "DRAW.json")
CONTRACT = os.path.join(R.ROOT, "EXPERIMENT_CONTRACT.json")
S3 = (0, 1, 2)
QUESTIONS = {
    "A0": "Rebuild and re-examine the findings of the first cycle", "E1": "Corrected first-cycle learner: credit at every number of runs, revision of beliefs, growth that preserves the learner", "E2": "Learned policy for several experiments, from counterfactual branches",
    "E3": "Programs invented from one surprise and used in another world", "E4": "Recurrent learner against closed-form learner and fixed libraries", "E5": "Structural variety apart from amount of data and steps", "E6": "What physics practice is worth for real training: parts carried over one at a time",
    "E7": "Cost of reaching a fixed quality in real training, everything charged", "E8": "Structural improvement of learners in an open graph language", "E9": "Improvers of improvers on the same fresh targets", "E10": "Cost of the next unfamiliar mechanism after more and more experience",
    "G": "Common worlds", "C1": "Confirmation: knowledge from the same observations", "C2": "Confirmation: choice of experiments", "C3": "Confirmation: one surprise, another world", "C4": "Confirmation: experience and cost of new mechanisms", "C5": "Confirmation: physics to real training curves",
    "C6": "Confirmation: cost of a fixed quality in real training", "C7": "Confirmation: improved learners and improved improvers"}


def plan(start, dry=False):
    """{job: entry}. ``dry``: development worlds, tiny numbers."""
    P = "R." if dry else ""
    con, sur = ("dev", "surprise") if dry else ("confirm", "surprise_confirm")
    out, meta = {}, dict(split="dev" if dry else "confirm")
    few = lambda n, m=1: m if dry else n

    def add(name, fn, modules, kw, needs=(), reads=(), writes=(), category="evaluation", prio=5, mem=1.0):
        out[P + name] = dict(fn=fn, modules=tuple(modules), kw=kw, needs=tuple(needs), reads=tuple(reads), writes=tuple(writes), category=category, prio=prio, mem=mem, experiment=(P and "R") + name.split(".")[0].rstrip("gh"), **meta)
    from . import labs as L
    G = J.GEN + ("nets", "fixed", "kernel", "attend", "confirm")
    pack = lambda x: f"{P}{x}"
    # ---- C1
    add("C1.pack.new", "confirm.pack", G, dict(name=pack("c_new"), start=start, per=few(6), split=con), writes=(f"g_{pack('c_new')}.pkl",), category="data", prio=0, mem=2)
    add("C1.pack.missing", "confirm.pack", G, dict(name=pack("c_missing"), start=start, per=few(8), split=sur), writes=(f"g_{pack('c_missing')}.pkl",), category="data", prio=0, mem=2)
    sets = (pack("c_new"), pack("c_missing"))
    n1 = (P + "C1.pack.new", P + "C1.pack.missing")
    kinds = ("basis", "kernel", "slots", "attend", "both", "cont", "hand", "frozen", "gp_raw")
    for k in kinds:
        T = ("E4.gp_raw",) if k == "gp_raw" else tuple(f"E4.{k}.s{s}" for s in S3)
        for ev in ("own", "other") if k in ("basis", "kernel", "slots", "attend") else ("own",):
            add(f"C1.{k}.{ev}", "confirm.errors", G, dict(tags=T, sets=sets, evidence=ev), needs=n1, reads=tuple(f"P_{t}.pkl" for t in T) + tuple(f"g_{s}.pkl" for s in sets), prio=1, mem=2)
    old = ("fix",) + J.OLD
    W = ("known", "laws", "simulators")
    for w in W:
        add(f"C1.build.{w}", "confirm.old_build", old + ("confirm",), dict(name=pack(f"c_{w}"), what=w, start=start, n=few({"known": 66, "laws": 80, "simulators": 45}[w], 5)), writes=(f"h_{pack(f'c_{w}')}.pkl",), category="data", prio=0, mem=2)
    for a in ("old", "credit", "runs", "full"):
        for s in S3:
            t = f"E1.{a}.s{s}"
            add(f"C1.old.{a}.s{s}", "fix.measure", old, dict(tag=t, sets=tuple(pack(f"c_{w}") for w in W), futures=()), needs=tuple(f"{P}C1.build.{w}" for w in W), reads=(f"N_{t}.pkl",) + tuple(f"h_{pack(f'c_{w}')}.pkl" for w in W), prio=2, mem=2)
    for q, (sp, n) in enumerate(((sur, 3), (con, 2))):                                       # does more evidence still help? 24 experiments
        for t in ("basis", "kernel", "hand"):
            add(f"C1.limits.{t}.{q}", "limits.study", G + ("limits",), dict(tags=(f"E4.{t}.s0",), split=sp, per=few(n), first=start, runs=24, ks=(1, 4, 12, 24), sensors=False), reads=(f"P_E4.{t}.s0.pkl",), prio=2, mem=3)
    for t in ("basis", "kernel"):                                                             # how well the learner knows what it does not know; one control never touched
        for s in S3:
            add(f"C1.doubt.{t}.s{s}", "doubt.study", G + ("hybrid", "scholar", "grown", "doubt"), dict(net=f"E4.{t}.s{s}", split=con, per=few(3), first=start), reads=(f"P_E4.{t}.s{s}.pkl",), prio=2, mem=1)
    qs = [(sur, f) for f in L.families(sur)] + [(con, f) for f in L.families(con)]             # small Transformer and GRU trained from scratch in every world
    for sp, f in qs[::7] if dry else qs:
        add(f"C1.sequence.{f}", "sequence.study", J.LIFE + ("nets", "growth", "sequence"), dict(family=f, split=sp, first=start, n=1, net=J.NET, **(dict(sizes=(2, 8), kinds=("gru",)) if dry else {})), reads=(f"P_{J.NET}.pkl",), category="real training", prio=8)
    # ---- C2
    m = J.POL + ("confirm",)
    Q = lambda *t: tuple(f"Q:E2.{x}.s{s}" for x in t for s in S3)
    rd = lambda q: tuple(f"Q_{x[2:]}.pkl" for x in q if x[:2] == "Q:")
    names = ("focus", "random", "info", "info_price", "focus_price", "script", "plan1") + Q("p.boot1", "p.one", "p.stale1", "p.scratch1")
    for k in ("puzzle2", "puzzle3", "puzzle3g5"):
        add(f"C2.{k}", "confirm.compare", m, dict(start=start, kind=k, names=names, n=few(400, 3), split=con), reads=rd(names), prio=3)
    names = ("focus", "random", "info", "fill") + Q("w.boot1", "w.one")
    for c in range(few(6, 2)):
        add(f"C2.physical.{c}", "confirm.compare", m, dict(start=start, kind="physical", names=names, n=few(7, 2), first=7 * c, net=J.PNET, split=con), reads=rd(names) + (f"P_{J.PNET}.pkl",), prio=3)
    # ---- C3
    m = J.LIFE + ("confirm", "sustain", "probe")
    fams = [(sur, f, p) for f in L.families(sur) for p in range(8)] + [(con, f, p) for f in L.families(con) for p in range(2)]
    for sp, f, p in fams[::11] if dry else fams:
        b = f"E4.basis.s{p % 3}"
        add(f"C3.{f}.{p}", "confirm.surprise", m, dict(start=start, split=sp, family=f, pair=p, net=b), reads=(f"P_{b}.pkl",), prio=4)
    for sp, f, n in [(sur, f, 4) for f in L.families(sur)] + [(con, f, 1) for f in L.families(con)][::few(1, 5)]:
        add(f"C3.growth.{f}", "growth.study", J.LIFE + ("revise", "growth"), dict(net=J.NET, family=f, split=sp, worlds=few(n), first=start, tries=1000, numbers="E1.revision.tune.0"), reads=(f"P_{J.NET}.pkl",), prio=5)
    m2 = m + ("nets", "growth", "kernel", "grown")
    for f, p in [(f, p) for f in L.families(sur) for p in range(few(8))][::few(1, 2)]:
        k = f"E4.kernel.s{p % 3}"
        for g, how in (("C3g", "after"), ("C3h", "grown")):
            add(f"{g}.{f}.{p}", "confirm.grown_surprise", m2, dict(start=start, split=sur, family=f, pair=p, net=k, how=how), reads=(f"P_{k}.pkl",), prio=6)
    # ---- C4
    per = dict(sets=((con, 1),) if dry else ((con, 2), (sur, 4)))
    add("C4.base", "confirm.exam", m, dict(per, start=start, kind="base"), prio=4)
    add("C4.rich", "confirm.exam", m, dict(per, start=start, kind="rich"), prio=5)
    for k in ("base", "rich"):                                                               # the strongest learner before any practice, with four building blocks or with a generous library written by a person
        add(f"C4.after_raw_{k}", "confirm.grown", m2, dict(per, start=start, kind=k, net="E4.gp_raw"), reads=("P_E4.gp_raw.pkl",), prio=5)
    for s in S3:
        add(f"C4.after_lived.s{s}", "confirm.grown", m2, dict(per, start=start, kind="lib", tag=f"E3.full.s{s}", net=f"E4.kernel.s{s}"), reads=(f"P_E4.kernel.s{s}.pkl", f"S_E3.full.s{s}.pkl"), prio=5)
        add(f"C4.believe.s{s}", "confirm.grown", m2 + ("credence",), dict(per, start=start, kind="lib", tag=f"E3.full.s{s}", net=f"E4.kernel.s{s}", weights=f"E10.credence.s{s}"), reads=(f"P_E4.kernel.s{s}.pkl", f"S_E3.full.s{s}.pkl", f"K_E10.credence.s{s}.pkl"), prio=5)
        add(f"C4.quiet.s{s}", "confirm.quiet", m + ("growth", "revise"), dict(per, start=start, net=f"E4.basis.s{s}"), reads=(f"P_E4.basis.s{s}.pkl",), prio=5)
        for k in ("none", "base"):
            add(f"C4.grown_{k}.s{s}", "confirm.grown", m2, dict(per, start=start, kind=k, net=f"E4.kernel.s{s}"), reads=(f"P_E4.kernel.s{s}.pkl",), prio=5)
        for n, w in ((15, 1), (60, 2), (None, 7)):
            t = f"E3.full.s{s}" + (f".{n}" if n else "")
            add(f"C4.library.s{s}.w{n or 240}", "confirm.exam", m, dict(per, start=start, tag=t), reads=(f"S_{t}.pkl",), prio=5)
            d = f"E10.data.w{w}.s{s}"
            add(f"C4.both.s{s}.w{n or 240}", "confirm.exam", m, dict(per, start=start, tag=t, net=d), reads=(f"S_{t}.pkl", f"P_{d}.pkl"), prio=6)
        for w in (1, 3, 7, 15):
            d = f"E10.data.w{w}.s{s}"
            add(f"C4.net.s{s}.w{40 * w}", "confirm.exam", m, dict(per, start=start, kind="base", net=d), reads=(f"P_{d}.pkl",), prio=5)
        for n in (0, 60, 960):
            t = f"E10.mem.s{s}.{n}"
            for k, kind in (("counts", "lib"), ("episodes", "episodes")):
                if n:
                    add(f"C4.{k}.s{s}.w{n}", "confirm.exam", m, dict(per, start=start, kind=kind, tag=t), reads=(f"S_{t}.pkl",), prio=6)
    # ---- C5
    m = J.MLP + ("confirm",)
    add("C5.pack", "transfer.build", J.MLM, dict(name=pack("c_ml"), split=con, first=start, n=few(56, 4)), writes=(f"g_{pack('c_ml')}.pkl",), category="data", prio=0)
    arms = [f"{a}{n}.s{s}" for a in ("none", "all", "updater", "features", "shuffled") for n in (20, 360) for s in S3] + [f"{a}.s{s}" for a in ("matched", "mixed") for s in S3]
    for a in arms:
        add(f"C5.{a}", "nets.measure", J.MLM, dict(tag=f"E6.{a}", sets=(pack("c_ml"),)), needs=(P + "C5.pack",), reads=(f"P_E6.{a}.pkl", f"g_{pack('c_ml')}.pkl"), prio=3)
    for s in S3:
        add(f"C5.physics.s{s}", "nets.measure", J.MLM, dict(tag=f"E4.basis.s{s}", sets=(pack("c_ml"),)), needs=(P + "C5.pack",), reads=(f"P_E4.basis.s{s}.pkl", f"g_{pack('c_ml')}.pkl"), prio=3)
    pol = tuple(f"Q:{x}.s{s}" for x in ("E6.pol", "E2.w.boot1") for s in S3)
    for t, net in (("fresh", "E6.none360.s0"), ("physics", "E6.all360.s0"), ("fresh20", "E6.none20.s0"), ("physics20", "E6.all20.s0")):
        for c in range(few(3)):
            add(f"C5.square.{t}.{c}", "confirm.compare", m, dict(start=start, kind="ml", names=("focus", "random", "info") + pol, n=few(14, 2), first=14 * c, net=net, split=con), reads=(f"P_{net}.pkl",) + rd(pol), prio=6)
    # ---- C6
    m = J.MLM + ("targets", "rules")
    tr = tuple(f"tr{c}" for c in range(8))
    cf = tuple(pack(f"cf{c}") for c in range(few(8, 2)))
    for c, x in enumerate(cf):
        add(f"C6.problems.{c}", "transfer.problems", J.MLM, dict(name=x, split=con, first=start + 4 * c, n=few(4, 2)), writes=(f"e7_{x}.pkl",), category="real training", prio=3)
        add(f"C6.race.{c}", "rules.race", m, dict(name="race_" + x, problems=(x,), jobs=J.RACERS), needs=(f"{P}C6.problems.{c}",), reads=(f"e7_{x}.pkl",), writes=(f"e7_race_{x}.pkl",), category="real training", prio=6)
        for t, net in (("physics", "E4.basis.s0"), ("fresh", "E6.none360.s0"), ("both", "E6.all360.s0"), ("mixed", "E6.mixed.s0")):
            for arm, kw in (("plain", {}), ("list2", dict(lists=2))):
                add(f"C6.learner.{t}.{arm}.{c}", "transfer.learners", J.MLP, dict(kw, policies=(None,), train=tr, test=(x,), net=net), needs=(f"{P}C6.problems.{c}",), reads=tuple(f"e7_{y}.pkl" for y in tr + (x,)) + (f"P_{net}.pkl",), prio=6)
        nq = ("E6.all360.s0", "E6.none360.s0", "E4.basis.s0")                                # the same at three goals, with the share solved within every budget
        add(f"C6.quality.{c}", "curves.quality", J.MLP + ("curves",), dict(train=tr, test=(x,), nets=nq), needs=(f"{P}C6.problems.{c}",), reads=tuple(f"e7_{y}.pkl" for y in tr + (x,)) + tuple(f"P_{t}.pkl" for t in nq), prio=8)
    pn = tuple(f"{P}C6.problems.{c}" for c in range(len(cf)))
    add("C6.base", "transfer.baselines", J.MLM, dict(train=tr, test=cf), needs=pn, reads=tuple(f"e7_{x}.pkl" for x in tr + cf), prio=5)
    rt = tuple(f"race2_tr{c}" for c in range(4))
    add("C6.league", "rules.league", m, dict(train=rt, test=tuple("race_" + x for x in cf)), needs=tuple(f"{P}C6.race.{c}" for c in range(len(cf))), reads=tuple(f"e7_{x}.pkl" for x in rt) + tuple(f"e7_race_{x}.pkl" for x in cf), prio=7)
    # ---- C7
    g = ("g_train.pkl", "g_fresh.pkl", "g_dev.pkl")
    from .targets import CONFIRM
    # practice only | practice and work on its own programs | the same two from a beginning that ignores its own expectations | experience with exchanged results (control)
    arms = ("prac1", "prac3", "self1", "self2", "self3", "raw_prac1", "raw_prac3", "raw_self1", "raw_self2", "raw_self3", "mixed_up")
    for t, n in (("echo", 2), ("tracer", 2)) if dry else ((CONFIRM[0], 14), (CONFIRM[1], 14), (CONFIRM[2], 8)):
        for s in S3:
            for kind in ("damaged", "healthy"):                                              # the same learners with something to repair, and as a person left them
                kw = dict(problems=n, budget=8 if dry else 40) if kind == "damaged" else dict(problems=2 if dry else 6, budget=8 if dry else 60, undamaged=True)
                add(f"C7.{kind}.{t}.s{s}", "repair.exam", J.IMP + ("repair",), dict(kw, improvers={"I0": "I0"} | {a: f"E9.{a}.s{s}" for a in arms}, bases=(t,), first=1000000 + start * 100 + 50 * s, n=2 if dry else 8, tag=f"C7 {start} {s}"), reads=g + tuple(f"I_E9.{a}.s{s}.pkl" for a in arms), category="search", prio=7)
    for q in range(few(4, 2)):                                                               # learners the improver changed, on mechanisms neither it nor its search has met
        for a in ("taught", "improver", "uniform"):
            for t in ("programs", "hybrid"):
                j = f"E8.trial.{a}.{t}.{q}"
                add(f"C7.learner.{a}.{t}.{q}", "confirm.improved", J.IMP + ("confirm", "sustain", "probe"), dict(per, start=start, job=j, net=J.NET if t == "hybrid" else None, tag="E3.full.s0" if t == "hybrid" else None), reads=(f"P_{J.NET}.pkl", "S_E3.full.s0.pkl") if t == "hybrid" else (), prio=6)
    return out


def packages():
    import importlib.metadata as M
    import platform
    v = {"python": platform.python_version()}
    for p in ("numpy", "scipy", "torch", "scikit-learn", "statsmodels", "pandas"):
        try:
            v[p] = M.version(p)
        except M.PackageNotFoundError:
            v[p] = None
    return v


def table():
    T = {}
    J.define(lambda name, fn, modules, kw=None, needs=(), **m: T.__setitem__(name, dict(fn=fn, modules=tuple(modules), kw=kw or {}, needs=tuple(needs), **m)))
    return T


def borrowed(P, dev):
    """Development records whose results the confirmation uses (found programs, tuned numbers): every name of a development job among the arguments."""
    out = set()

    def walk(x):
        if isinstance(x, str):
            out.update({x} & dev.keys())
        elif isinstance(x, dict):
            walk(list(x.items()))
        elif isinstance(x, (list, tuple)):
            for q in x:
                walk(q)
    walk([v["kw"] for v in P.values()])
    return sorted(out)


def modules():
    """Everything except ``report``, which only prints what ``claims`` and ``views`` say."""
    return sorted(f[:-3] for f in os.listdir(R.HERE) if f.endswith(".py") and f != "report.py") + ["d1." + m for m in ("neural", "worlds", "episodes", "learner", "reference", "core")]


def freeze():
    from . import claims
    if os.path.exists(DRAW):
        raise SystemExit("confirmation worlds are already drawn; a change now needs a new confirmation set under another name")
    dev = table()
    miss = [k for k, v in dev.items() if not R.done(k)]
    P = plan(0)
    own = {w for v in P.values() for w in v["writes"]}
    arts = sorted({a for v in P.values() for a in v["reads"]} - own)
    gone = [a for a in arts if not os.path.exists(R.art(a))]
    if gone:
        raise SystemExit(f"checkpoints missing: {gone[:8]}")
    used = borrowed(P, dev)
    gone = [j for j in used if not R.done(j)]
    if gone:
        raise SystemExit(f"development records missing: {gone[:8]}")
    git = subprocess.run(["git", "status", "--porcelain", "--", "src"], capture_output=True, text=True, cwd=os.path.join(R.HERE, "../../.."), check=False)
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=R.HERE, check=False).stdout.strip()
    if git.stdout.strip():
        raise SystemExit("commit the code first:\n" + git.stdout)
    f = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "commit": head, "code": {m: R.code_hash(m) for m in modules()}, "artifacts": {a: R.file_hash(R.art(a)) for a in arts}, "records": {j: R.file_hash(R.path(j)) for j in used}, "packages": packages(),
         "plan": R.digest({k: {a: b for a, b in v.items()} for k, v in P.items()}), "jobs": len(P), "claims": claims.CLAIMS, "development jobs without a valid record": miss}
    f["seal"] = R.digest(f)
    R.write_json(FREEZE, f)
    print(f"frozen at {f['at']}: {len(f['code'])} modules, {len(arts)} artifacts, {len(used)} development records, {len(P)} jobs; {len(miss)} development jobs open")


def draw():
    if os.path.exists(DRAW):
        raise SystemExit("already drawn")
    f = R.read_json(FREEZE)
    if f["seal"] != R.digest({k: v for k, v in f.items() if k != "seal"}):
        raise SystemExit("the freeze was changed")
    bad = [m for m, h in f["code"].items() if R.code_hash(m) != h] + [a for a, h in f["artifacts"].items() if R.file_hash(R.art(a)) != h] + [j for j, h in f.get("records", {}).items() if R.file_hash(R.path(j)) != h]
    if bad:
        raise SystemExit(f"not the frozen state: {bad[:6]}")
    d = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "freeze": f["seal"], "start": 10 ** 6 + secrets.randbelow(10 ** 9)}
    R.write_json(DRAW, d)
    contract()
    print("drawn", d)


def contract():
    """Exact jobs, sealed. Before the draw only the development jobs are known: the confirmation is then open by definition and no conclusion can be tested."""
    from . import claims
    drawn = os.path.exists(DRAW)
    f, d = (R.read_json(FREEZE), R.read_json(DRAW)) if drawn else ({"claims": claims.CLAIMS, "at": None, "code": {}, "artifacts": {}, "packages": packages()}, {"start": None, "at": None})
    ex = {k: [] for k in QUESTIONS}
    for k, v in {**table(), **(plan(d["start"]) if drawn else {})}.items():
        ex.setdefault(v["experiment"], []).append({"job": k, "fn": v["fn"], "kw": v["kw"], "split": v.get("split", "dev"), "modules": list(v["modules"])})
    c = {"experiments": {e: {"question": QUESTIONS.get(e, e), "jobs": j} for e, j in ex.items()}, "claims": f["claims"], "frozen": {"at": f["at"], "code": f["code"], "artifacts": f["artifacts"], "records": f.get("records", {}), "packages": f["packages"], "start": d["start"], "drawn": d["at"]},
         "repeat": REPEAT, "tolerance": 1e-4, "matrix": {"policy": "E2.p.boot1.s0"}}
    c["seal"] = R.digest(c)
    R.write_json(CONTRACT, c, indent=None)


REPEAT = ["E4.test.basis.s0", "E3.surprise.longecho.0", "E8.identity", "C3.lateproduct.0", "C4.net.s0.w600", "C5.all360.s0", "C6.league", "C2.puzzle2"]


def define(add):
    """Confirmation jobs exist for the scheduler only after the draw; rehearsal jobs always."""
    jobs = dict(plan(990000, dry=True))
    if os.path.exists(DRAW):
        jobs.update(plan(R.read_json(DRAW)["start"]))
    for k, v in jobs.items():
        v = dict(v)
        add(k, v.pop("fn"), v.pop("modules"), v.pop("kw"), needs=v.pop("needs"), **v)


if __name__ == "__main__":
    {"freeze": freeze, "draw": draw, "contract": contract}[sys.argv[1]]()
