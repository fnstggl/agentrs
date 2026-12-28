"""Experiments registered after the freeze of the cycle. They change nothing that is frozen, decide none of the 18 frozen verdicts and are reported apart.

E11  Why does invention from one surprise fail so often, and does learned recognition of what is missing repair it? (``seer``)
     Registered 2026-12-27, before its first job; informed by the confirmation of claim 6, so anything it claims needs worlds of kinds that did not exist when its method was fixed (E12).
     Rule for choosing the method that goes on to E12: the arm without a person's help with the lowest mean error in the next world over all development pairs, strongest learner (``how`` = after).

E12  Is there anything to win by choosing experiments? (``ceiling``)
E13  Beliefs that do not get worse with more evidence (``steady``)
E14  Second confirmation, on kinds written after everything above was fixed (``second``)
E15  What does practice teach: numbers, what smooth systems have in common, or more? (``fields``)
E16  Repair of E15: numbers, textbook functions, or something practice alone gives? (``origins``)
E17  Upper bound for practice: what would it be worth to know the kind of mechanism? (``known``)
E18  A learner that keeps mechanisms: spaces of laws, one per kind met, and learned trust in recognition (``laws``, ``recall``); kinds found without names (``sorting``); confirmation ``encounters``
E19  A new sequence rule learned with little computation: practised closed-form learner against small networks trained from scratch and against itself without practice (``bridge``)
E21  Kinds never met that are new arrangements of parts that were met: laws kept channel by channel, openness learned from the own past (``mixes``, ``parts``, ``arrangements``)
E20  Kinds never met: cheaper with 69 other kinds in memory than with 0, 10, 20, 40? (``crowd``)

python -m swm2.discovery2.later       writes LATER_CONTRACT.json (exact jobs, sealed) and checks all records of these experiments
"""
from __future__ import annotations

import os

from . import rec as R

CONTRACT = os.path.join(R.ROOT, "LATER_CONTRACT.json")
M = ("families", "engines", "extras", "labs", "graph", "scholar", "hybrid", "kernel", "grown", "induce", "lives", "seer")
DEV = [("dev", f) for f in ("gate3", "allee", "vardelay", "fuse", "melt", "burst", "rootfinder", "controller")] + [("surprise", f) for f in ("longecho", "switchyard", "tripwire")]
NET, OLD = "E4.kernel.s0", "E4.basis.s0"


def define(add):
    for q in range(4):
        add(f"E11.night.{q}", "seer.night", M, dict(net=NET, part=q, parts=4, worlds=6, each=400, name=f"D_E11.night.{q}.pkl"), reads=(f"P_{NET}.pkl",), writes=(f"D_E11.night.{q}.pkl",), experiment="E11", prio=1, mem=1, split="train", category="practice")
    D = tuple(f"D_E11.night.{q}.pkl" for q in range(4))
    N = tuple(f"E11.night.{q}" for q in range(4))

    def wake(n, **kw):
        add(f"E11.wake.{n}", "seer.wake", M, dict(tag=f"E11.{n}", parts=D, **kw), needs=N, reads=D, writes=(f"Y_E11.{n}.pkl",), experiment="E11", prio=2, mem=2, split="train", category="training")
    for s in range(3):
        wake(f"s{s}", seed=s)
        wake(f"exchanged.s{s}", seed=s, exchanged=True)
    for n, kw in (("w32", dict(width=32)), ("w512", dict(width=512)), ("fast", dict(rate=3e-3)), ("slow", dict(rate=3e-4))):
        wake(n, seed=0, **kw)
    for sp, f in DEV:
        for p in range(6):
            s = p % 3
            for how, net, last in (("after", NET, 6), (None, OLD, 4)):
                if p < last:
                    Y = {"real": f"E11.s{s}", "exchanged": f"E11.exchanged.s{s}"}
                    add(f"E11.pair.{how or 'fixed'}.{f}.{p}", "seer.pair", M, dict(family=f, pair=p, net=net, how=how, seers=Y, split=sp, tries=2000), needs=(f"E11.wake.s{s}", f"E11.wake.exchanged.s{s}"),
                        reads=(f"P_{net}.pkl", f"Y_E11.s{s}.pkl", f"Y_E11.exchanged.s{s}.pkl"), experiment="E11", prio=3, mem=1, split="dev")
    # Second step (16:27, after the first 99 pairs): neither more search nor recognition helps, and in 31 of 60 worlds even a person's program, offered as the only candidate, finds too little evidence.
    # Two replacements: three times the evidence; the same number of experiments, chosen to test the learner's own suspicions.
    for sp, f in DEV:
        for p in range(6):
            s = p % 3
            Y = {"real": f"E11.s{s}", "exchanged": f"E11.exchanged.s{s}"}
            if p < 4:
                add(f"E11.more.{f}.{p}", "seer.pair", M, dict(family=f, pair=p, net=NET, how="after", seers=Y, split=sp, tries=2000, runs=36, arms=("as confirmed", "three inputs", "seer", "seer, climbing", "offered")), needs=(f"E11.wake.s{s}", f"E11.wake.exchanged.s{s}"),
                    reads=(f"P_{NET}.pkl", f"Y_E11.s{s}.pkl", f"Y_E11.exchanged.s{s}.pkl"), experiment="E11", prio=3, mem=1, split="dev")
            add(f"E11.testing.{f}.{p}", "seer.testing", M, dict(family=f, pair=p, net=NET, seers=Y, split=sp, tries=2000), needs=(f"E11.wake.s{s}",), reads=(f"P_{NET}.pkl", f"Y_E11.s{s}.pkl"), experiment="E11", prio=3, mem=1, split="dev")
            # Third step: with 36 experiments the learner adopts something in 80 % of worlds instead of 39 %, worth nothing more in the next world. One world cannot tell a general idea from an explanation of that world.
            add(f"E11.carry.{f}.{p}", "seer.carry", M, dict(family=f, pair=p, net=NET, split=sp), needs=("E4.train.kernel.s0",), reads=(f"P_{NET}.pkl",), experiment="E11", prio=3, mem=1, split="dev")

        # E12 (17:25): precondition of the next decisive experiment proposed in REPORT.md, section 8. Rule, written before the first job: the privileged planner needs at most a third of the experiments of random choice for the
        # goal of 12.5 % (mean over kinds of the log ratio, capped at 24 experiments, at least log 3). Otherwise these worlds cannot show the value of learned choice, and no policy is trained for them.
        # "plan elsewhere" better than "random elsewhere" (interval above 0) is needed for the claim that something about good experiments can be known before a world is seen.
        for q in range(2):
            add(f"E12.room.{f}.{q}", "ceiling.room", (*M, "ceiling"), dict(family=f, net=NET, split=sp, first=5000 + 500 * q), needs=("E4.train.kernel.s0",), reads=(f"P_{NET}.pkl",), experiment="E12", prio=1, mem=1, split="dev")

    # E13 (17:53). E12 failed its precondition (factor 1.7 instead of 3), and the planner's lead is lost again when random experiments follow. Beliefs get worse with more evidence (``steady``). Rule, written before the first job of the
    # series: mean over 4 to 12 experiments, fresh worlds of the 14 development kinds. The learned trust ("cut", mean of three trainings) goes on to a confirmation on newly written kinds if it beats the present belief and the
    # median of the beliefs, both intervals above 0. If only the median beats the present belief, the median goes on, as a known technique, and the learned trust is given up. If neither does, nothing goes on.
    from . import labs
    F, Q = labs.families("train"), 4
    for t in ("cut", "same", "world"):
        for q in range(Q):
            add(f"E13.harvest.{t}.{q}", "steady.harvest", (*M, "ceiling", "steady"), dict(families=list(F[q::Q]), net=NET, name=f"D_E13.{t}.{q}.pkl", teacher=t), needs=("E4.train.kernel.s0",), reads=(f"P_{NET}.pkl",), writes=(f"D_E13.{t}.{q}.pkl",),
                experiment="E13", prio=1, mem=1, split="train", category="practice")
    fits = {f"{t}.s{s}": (t, dict(seed=s)) for t in ("cut", "same", "world") for s in range(3)} | {f"exchanged.s{s}": ("cut", dict(seed=s, exchanged=True)) for s in range(3)}
    fits |= {"cut_w4": ("cut", dict(width=4)), "cut_w64": ("cut", dict(width=64)), "cut_long": ("cut", dict(epochs=240)), "cut_slow": ("cut", dict(rate=6e-4)), "cut_half": ("cut", dict(half=True))}
    for n, (t, kw) in fits.items():
        D = tuple(f"D_E13.{t}.{q}.pkl" for q in range(Q))
        add(f"E13.fit.{n}", "steady.fit", (*M, "ceiling", "steady"), dict(parts=D, name=f"T_E13.{n}.pkl", **kw), needs=tuple(f"E13.harvest.{t}.{q}" for q in range(Q)), reads=D, writes=(f"T_E13.{n}.pkl",), experiment="E13", prio=2, mem=2, split="train", category="training")
    T = {n: f"T_E13.{n}.pkl" for n in fits}
    for sp, f in [*DEV, *(("dev", f) for f in ("old_nlperm", "old_store", "old_power"))]:
        for n, kw, tr in (("main", dict(net=NET), T), ("half", dict(net=NET, share=0.5, parts=9), {}), ("fixed", dict(net=OLD, how=None), {}), ("raw", dict(net="E4.gp_raw"), {})):
            add(f"E13.exam.{n}.{f}", "steady.exam", (*M, "ceiling", "steady"), dict(family=f, split=sp, trusts=tr, **kw), needs=(*(f"E13.fit.{q}" for q in tr), "E4.train.kernel.s0"), reads=(f"P_{kw['net']}.pkl", *tr.values()), experiment="E13", prio=3, mem=1, split="dev")

    from . import second
    second.define(lambda *a, **k: add(*a, **{**k, "split": "confirm"}), M)                  # E14, only after its draw. ``rec`` knows no split "fresh"; ``second`` is frozen, so the label of the record is set here

    # E15 (rules in ``fields.RULE``, written before its first job). E14 and conclusion 9 compare with a learner that never saw data. Is the advantage more than about 50 well-chosen numbers, and does it need mechanisms at all?
    if os.path.exists(second.DRAWN):
        from . import fields                                                                 # noqa: F401
        G = ("families", "engines", "extras", "labs", "packs", "nets", "kernel", "fields")
        add("E15.build", "fields.build", G, dict(name="fields"), writes=("g_fields.pkl",), experiment="E15", prio=0, mem=3, split="train", category="data")
        ker = dict(steps=800, bs=6, lr=2e-3)
        arms = {"full": {f"s{s}": f"E4.kernel.s{s}" for s in (1, 2)}, "plain": {"s0": "E4.kernel_plain.s0"}, "fields": {}, "plain_fields": {}}
        for s in range(3):
            add(f"E15.train.basis.s{s}", "nets.fit", G, dict(tag=f"E15.basis.s{s}", dataset="fields", cfg=dict(kind="basis"), steps=1500, seed=s), needs=("E15.build",), reads=("g_fields.pkl",), writes=(f"P_E15.basis.s{s}.pkl",), experiment="E15", prio=1, mem=1.5, split="train", category="training")
            add(f"E15.train.fields.s{s}", "fields.fit", G, dict(tag=f"E15.fields.s{s}", donor=f"E15.basis.s{s}", cfg=dict(kind="kernel"), dataset="fields", seed=10 + s, **ker), needs=(f"E15.train.basis.s{s}",), reads=("g_fields.pkl", f"P_E15.basis.s{s}.pkl"), writes=(f"P_E15.fields.s{s}.pkl",),
                experiment="E15", prio=1, mem=3, split="train", category="training")
            add(f"E15.train.plain_fields.s{s}", "kernel.fit", G, dict(tag=f"E15.plain_fields.s{s}", cfg=dict(kind="kernel", plain=True), dataset="fields", seed=10 + s, **ker), needs=("E15.build",), reads=("g_fields.pkl",), writes=(f"P_E15.plain_fields.s{s}.pkl",), experiment="E15", prio=2, mem=3,
                split="train", category="training")
            if s:
                add(f"E15.train.plain.s{s}", "kernel.fit", G, dict(tag=f"E15.plain.s{s}", cfg=dict(kind="kernel", plain=True), seed=10 + s, **ker), needs=("G.build.train",), reads=("g_train.pkl",), writes=(f"P_E15.plain.s{s}.pkl",), experiment="E15", prio=2, mem=3, split="train", category="training")
                arms["plain"][f"s{s}"] = f"E15.plain.s{s}"
            arms["fields"][f"s{s}"], arms["plain_fields"][f"s{s}"] = f"E15.fields.s{s}", f"E15.plain_fields.s{s}"
        d = R.read_json(second.DRAWN)
        for f in d["kinds"]:
            for a, N in arms.items():
                add(f"E15.exam.{a}.{f}", "fields.exam", (*M, "ceiling", "newkinds", "fields"), dict(family=f, nets=N, first=d["first"]), needs=tuple((f"E15.train.{t[4:]}" if t[:3] == "E15" else f"E4.train.{t[3:]}") for t in N.values()), reads=tuple(f"P_{t}.pkl" for t in N.values()),
                    experiment="E15", prio=3, mem=1, split="confirm")

        # E16 (rules in ``origins.RULE``, written before its first job): repair of E15. Its arm "plain" had learned functions after all.
        from . import origins                                                                # noqa: F401
        O = (*G, "origins")
        N = {a: {} for a in origins.ARMS}
        for s in range(3):
            for a, fn, kw, need, rd in (("numbers", "numbers", dict(seed=10 + s), ("G.build.train",), ("g_train.pkl",)), ("textbook", "textbook", dict(seed=s), (), ()),
                                        *((f"moved_{w}", "moved", dict(source=f"E4.kernel.s{s}", what=w), (f"E4.train.kernel.s{s}", "E4.train.gp_raw"), (f"P_E4.kernel.s{s}.pkl", "P_E4.gp_raw.pkl")) for w in ("numbers", "functions"))):
                t = f"E16.{a}.s{s}"
                add(f"E16.make.{a}.s{s}", f"origins.{fn}", O, dict(tag=t, **kw), needs=need, reads=rd, writes=(f"P_{t}.pkl",), experiment="E16", prio=0 if a != "numbers" else 1, mem=3 if a == "numbers" else 1, split="train", category="training")
                N[a][f"s{s}"] = t
        # Written before the first job: if the slow rate is better on the development pack (validation error at the end), the arm "numbers" is repeated with it before the exam is judged.
        add("E16.make.numbers_slow", "origins.numbers", O, dict(tag="E16.numbers_slow", seed=10, lr=2e-3), needs=("G.build.train",), reads=("g_train.pkl",), writes=("P_E16.numbers_slow.pkl",), experiment="E16", prio=1, mem=3, split="train", category="training")
        for f in d["kinds"]:
            for a, T in N.items():
                add(f"E16.exam.{a}.{f}", "fields.exam", (*M, "ceiling", "newkinds", "fields", "origins"), dict(family=f, nets=T, first=d["first"]), needs=tuple(f"E16.make.{t[4:]}" for t in T.values()), reads=tuple(f"P_{t}.pkl" for t in T.values()), experiment="E16", prio=3, mem=1, split="confirm")

        # E17 (rule in ``known.RULE``, written before its first job): an upper bound for what practice could give. A privileged learner is told the kind of mechanism and searches only its numbers.
        nets = {"practised": NET, "no practice": "E4.gp_raw", "random worlds": "E15.fields.s0"}
        for sp, K in (("train", labs.families("train")), ("fresh", d["kinds"])):
            for f in K:
                add(f"E17.exam.{sp}.{f}", "known.exam", (*M, "ceiling", "newkinds", "known"), dict(family=f, split=sp, first=12000 if sp == "train" else d["first"], nets=nets), needs=("E4.train.kernel.s0", "E4.train.gp_raw", "E15.train.fields.s0"), reads=tuple(f"P_{t}.pkl" for t in nets.values()),
                    experiment="E17", prio=2, mem=1, split="dev" if sp == "train" else "confirm")

        # E15.more (written after E15 and E16 had ended undecided with +0.12 [-0.004, 0.23] and +0.16 [-0.04, 0.35]): the same two comparisons, same rules, on new worlds of 21 of the 24 kinds of the first confirmation (split "confirm"), judged on these alone.
        arms = {"full": {f"s{s}": f"E4.kernel.s{s}" for s in range(3)}, "fields": {f"s{s}": f"E15.fields.s{s}" for s in range(3)}, "numbers": {f"s{s}": f"E16.numbers.s{s}" for s in range(3)}, "raw": {"s0": "E4.gp_raw"}}
        for f in labs.families("confirm"):
            for a, T in arms.items():
                add(f"E15.more.{a}.{f}", "fields.exam", (*M, "ceiling", "newkinds", "fields"), dict(family=f, nets=T, first=40000, split="confirm", n=6), needs=tuple({"E15": "E15.train.", "E16": "E16.make."}.get(t[:3], "E4.train.") + t.split(".", 1)[1] for t in T.values()),
                    reads=tuple(f"P_{t}.pkl" for t in T.values()), experiment="E15", prio=4, mem=1, split="confirm")

        # E18, development (2026-12-28; follows from the rule of E17). Practice kinds and development kinds only; the confirmation is registered by ``recall`` after its own freeze.
        Q = (*M, "ceiling", "steady", "laws", "recall")
        big = dict(R=12, h=64, steps=100)
        school, parts = tuple(f"L_E18.school.{q}.pkl" for q in range(12)), 12
        for q in range(parts):
            add(f"E18.school.{q}", "recall.school", Q, dict(name=school[q], part=q, parts=parts, **big), needs=("G.build.train",), reads=("g_train.pkl",), writes=(school[q],), experiment="E18", prio=1, mem=1, split="train", category="training")
        # First version of this job took all development kinds with the 12 worlds of the pack "dev" and never ended: ``old_power`` has 8 channels, 322560 assignments of roles. It is left out (limit ``encounters.ROLES``), the others get 16 worlds of their own.
        E = [f for f in labs.families("dev") if f != "old_power"]
        add("E18.pack.dev", "encounters.pack", ("families", "engines", "extras", "labs", "packs", "newkinds", "encounters"), dict(name="e18_dev", split="dev", kinds=E, per=16, first=20000), writes=("g_e18_dev.pkl",), experiment="E18", prio=1, mem=1, split="dev", category="environment")
        dev = tuple(f"L_E18.school.dev.{q}.pkl" for q in range(5))
        for q in range(5):
            add(f"E18.school.dev.{q}", "recall.school", Q, dict(name=dev[q], part=q, parts=5, levels=(1, 2, 4, 8, 16), dataset="e18_dev", **big), needs=("E18.pack.dev",), reads=("g_e18_dev.pkl",), writes=(dev[q],), experiment="E18", prio=1, mem=1, split="dev", category="training")
        # Second step: the 160 worlds as one heap without names of kinds; the learner sorts them itself (``sorting``).
        SIZES, heaps = ((2, 2), (3, 1), (3, 2), (4, 2)), {}
        for a in ("sorted", "exchanged"):
            heaps[a] = tuple(f"L_E18.{a}.dev.{x}{y}.pkl" for x, y in SIZES)
            for (x, y), h in zip(SIZES, heaps[a]):
                add(f"E18.sleep.dev.{a}.{x}{y}", "sorting.sleep", (*Q, "packs", "newkinds", "sorting"), dict(dataset="e18_dev", size=(x, y), name=h, exchanged=a == "exchanged", **big), needs=("E18.pack.dev",), reads=("g_e18_dev.pkl",), writes=(h,), experiment="E18", prio=2, mem=1, split="dev", category="training")
        K = labs.families("train")
        for q in range(8):
            add(f"E18.harvest.{q}", "recall.harvest", Q, dict(families=K[q::8], net=NET, memory=school, name=f"D_E18.harvest.{q}.pkl"), needs=("E4.train.kernel.s0", *(f"E18.school.{z}" for z in range(parts))), reads=(f"P_{NET}.pkl", *school), writes=(f"D_E18.harvest.{q}.pkl",),
                experiment="E18", prio=2, mem=2, split="train", category="practice")
        H, T = tuple(f"D_E18.harvest.{q}.pkl" for q in range(8)), {}
        for s in range(3):
            for a, kw in (("trust", {}), ("exchanged", dict(exchanged=True))):
                T[f"{a}{s}"] = f"T_E18.{a}.s{s}.pkl"
                add(f"E18.{a}.s{s}", "recall.fit", Q, dict(parts=H, name=T[f"{a}{s}"], seed=s, **kw), needs=tuple(f"E18.harvest.{q}" for q in range(8)), reads=H, writes=(T[f"{a}{s}"],), experiment="E18", prio=3, mem=3, split="train", category="training")
        need = ("E4.train.kernel.s0", *(f"E18.{a}.s{s}" for s in range(3) for a in ("trust", "exchanged")))
        for f in K:
            add(f"E18.dev.known.{f}", "recall.exam", Q, dict(family=f, split="train", net=NET, memory=school, trusts=T, first=12000), needs=need, reads=(f"P_{NET}.pkl", *school, *T.values()), experiment="E18", prio=4, mem=1, split="dev")
        for f in labs.families("dev"):
            for a, kw in (("a", {}), ("b", dict(lr=2e-3)), ("c", dict(steps=1000))) if f in ("gate3", "allee", "vardelay", "melt", "burst") else ():    # 25 to 80 minutes each: five kinds are enough to choose a setting
                if a == "c" and f not in ("gate3", "melt"):
                    continue
                add(f"E18.tune.{a}.{f}", "encounters.tune", (*Q, "newkinds", "nets", "encounters"), dict(tag=f"E18.tune.{a}.{f}", family=f, dataset="e18_dev", worlds=16, **kw), needs=("E18.pack.dev", "G.build.dev", "E4.train.kernel.s0"), reads=("g_e18_dev.pkl", "g_dev.pkl", f"P_{NET}.pkl"),
                    writes=(f"P_E18.tune.{a}.{f}.pkl",), experiment="E18", prio=3, mem=2, split="dev", category="training")
                add(f"E18.dev.tuned.{a}.{f}", "fields.exam", (*Q, "newkinds", "fields"), dict(family=f, nets={"tuned": f"E18.tune.{a}.{f}", "practised": NET}, first=7000, split="dev", n=3), needs=(f"E18.tune.{a}.{f}",), reads=(f"P_E18.tune.{a}.{f}.pkl", f"P_{NET}.pkl"), experiment="E18", prio=4, mem=1, split="dev")
            if f in E:
                for a in ("sorted", "exchanged"):
                    add(f"E18.dev.{a}.{f}", "recall.exam", Q, dict(family=f, split="dev", net=NET, memory=(*school, *heaps[a]), trusts=T, first=7000, n=3, levels=(0,)), needs=(*need, *(f"E18.sleep.dev.{a}.{x}{y}" for x, y in SIZES)), reads=(f"P_{NET}.pkl", *heaps[a], *school, *T.values()),
                        experiment="E18", prio=4, mem=1, split="dev")
                add(f"E18.dev.new.{f}", "recall.exam", Q, dict(family=f, split="dev", net=NET, memory=(*school, *dev), trusts=T, first=7000, n=3, levels=(0, 1, 2, 4, 8, 16)), needs=(*need, *(f"E18.school.dev.{q}" for q in range(5))), reads=(f"P_{NET}.pkl", *dev, *school, *T.values()),
                    experiment="E18", prio=4, mem=1, split="dev")

        # E18, confirmation (rules and freeze in ``encounters``)
        from . import encounters, mend
        encounters.define(mend.through(add), Q, "E4.train.kernel.s0", need[1:])

        # E19 (rules in ``bridge.RULES``, written before its first job): worlds of the 30 kinds of E18, but others
        if os.path.exists(encounters.DRAWN):
            from . import bridge
            d = R.read_json(encounters.DRAWN)
            for f, sp in d["kinds"].items():
                add(f"E19.study.{f}", "bridge.study", (*M, "ceiling", "fields", "sequence", "newkinds", "newerkinds", "bridge"), dict(family=f, split=sp, first=d["first"] + 3000, learners=bridge.LEARNERS), needs=("E4.train.kernel.s0", "E4.train.gp_raw", "E15.train.fields.s0"),
                    reads=tuple(f"P_{t}.pkl" for t in bridge.LEARNERS.values()), experiment="E19", prio=4, mem=1, split="confirm")

            # E20 (rule in ``crowd.RULE``, written before its first job)
            from . import crowd
            mem = (*encounters.SCHOOL, *(f"L_E18.c.school.{q}.pkl" for q in range(10)))
            for f, sp in d["kinds"].items():
                add(f"E20.study.{f}", "crowd.study", (*Q, "fields", "newkinds", "newerkinds", "encounters", "crowd"), dict(family=f, split=sp, first=d["first"] + 6000, memory=mem, trusts=encounters.TRUSTS), needs=(*need, *(f"E18.c.school.{q}" for q in range(10))),
                    reads=(f"P_{NET}.pkl", *mem, *encounters.TRUSTS.values()), experiment="E20", prio=4, mem=1, split="confirm")

            # E21: rehearsal on the alphabet of development, confirmation on alphabets written after FREEZE_E21.json
            from . import arrangements
            arrangements.define(add, Q, need, {"a": dict(steps=300, lr=2e-3), "b": dict(steps=1000, lr=2e-3)})


def main():
    from . import audit
    T = {}
    define(lambda name, fn, modules, kw=None, needs=(), **m: T.__setitem__(name, dict(job=name, fn=fn, kw=kw or {}, split=m.get("split", "dev"), modules=list(modules), experiment=m["experiment"])))
    c = {"jobs": list(T.values())}
    c["seal"] = R.digest(c)
    R.write_json(CONTRACT, c, indent=None)
    out = {}
    for e in sorted({j["experiment"] for j in T.values()}):
        J = [j for j in T.values() if j["experiment"] == e]
        bad = {j["job"]: v for j in J if (v := audit.verify(j))}
        out[e] = {"required": len(J), "valid": len(J) - len(bad), "wrong": {k: v for k, v in bad.items() if v != ["missing"]}}
        print(e, out[e])
    return out


if __name__ == "__main__":
    main()
