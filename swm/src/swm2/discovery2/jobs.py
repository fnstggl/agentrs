"""All jobs of the cycle, grouped by experiment. Definition only; nothing runs on import."""

OLD = ("d1.neural", "d1.worlds", "d1.episodes")


def e1(add):
    m = ("fix",) + OLD
    kw = dict(experiment="E1", split="dev")
    for name, what, n, K in (("train16", "train", 1100, 16), ("known", "known", 110, 32), ("laws", "laws", 100, 32), ("combos", "combos", 40, 32), ("simulators", "simulators", 45, 32), ("crucible", "crucible", 40, 32)):
        add(f"E1.build.{name}", "fix.build", m, dict(name=name, what=what, n=n, K=K, nproc=2), writes=(f"h_{name}.pkl",), category="data", prio=0, mem=4, **dict(kw, split="train" if what == "train" else "dev"))
    built = tuple(f"E1.build.{x}" for x in ("known", "laws", "combos", "simulators", "crucible"))
    sets = tuple(f"h_{x}.pkl" for x in ("known", "combos", "laws", "simulators", "crucible"))
    for tag in ("main.law.s0", "main.calm.s0", "main.solve.s0"):
        add(f"E1.long.{tag}", "fix.measure", m, dict(tag=tag), needs=built, reads=sets + (f"N_{tag}.pkl",), prio=1, **kw)
    for tag in ("net", "eb"):
        add(f"E1.long.eng_{tag}", "fix.measure", m, dict(tag=tag, engineered=True), needs=built, reads=sets, prio=1, **kw)
    arms = {"old": dict(how="old", K=(4, 8), T_query=24, horizon=24), "credit": dict(how="strata", K=(4, 8), T_query=24, horizon=24), "runs": dict(how="strata", K=(1, 16), T_query=24, horizon=24),
            "full": dict(how="strata", K=(1, 16), T_query=None, horizon=36)}
    for s in (0, 1, 2):
        for a, k in arms.items():
            t = f"E1.{a}.s{s}"
            add(f"E1.train.{a}.s{s}", "fix.train", m, dict(k, tag=t, seed=s, steps=1500), needs=("E1.build.train16",), reads=("h_train16.pkl",), writes=(f"N_{t}.pkl",), category="training", prio=2 + s, mem=3.5, experiment="E1", split="train")
            add(f"E1.long.{a}.s{s}", "fix.measure", m, dict(tag=t), needs=built + (f"E1.train.{a}.s{s}",), reads=sets + (f"N_{t}.pkl",), prio=2 + s, **kw)
    for a in ("old", "full"):                                                                # the declared learner's own checkpoint practised further, with the old or the corrected scheme
        t = f"E1.more_{a}"
        add(f"E1.train.more_{a}", "fix.train", m, dict(arms[a], tag=t, seed=5, steps=900, lr=7e-4, init="main.law.s0"), needs=("E1.build.train16",), reads=("h_train16.pkl", "N_main.law.s0.pkl"), writes=(f"N_{t}.pkl",),
            category="training", prio=4, mem=3.5, experiment="E1", split="train")
        add(f"E1.long.more_{a}", "fix.measure", m, dict(tag=t), needs=built + (f"E1.train.more_{a}",), reads=sets + (f"N_{t}.pkl",), prio=4, **kw)


GEN = ("families", "engines", "extras", "labs", "packs")


def data(add):
    for n in ("train", "fresh", "dev"):
        add(f"G.build.{n}", "packs.standard", GEN, dict(name=n), writes=(f"g_{n}.pkl",), category="data", split="train" if n != "dev" else "dev", experiment="G", prio=0, mem=3)


def net(add, tag, exp="E4", prio=5, sets=("fresh", "dev"), init=None, **kw):
    """Train a neural learner on the generic worlds and measure it at every number of runs."""
    m = GEN + ("nets",)
    add(f"{exp}.train.{tag}", "nets.fit", m, dict(kw, tag=f"{exp}.{tag}", init=f"{exp}.{init}" if init else None), needs=("G.build.train", "G.build.dev") + ((f"{exp}.train.{init}",) if init else ()),
        reads=("g_train.pkl",) + ((f"P_{exp}.{init}.pkl",) if init else ()), writes=(f"P_{exp}.{tag}.pkl",), category="training", split="train", experiment=exp, prio=prio, mem=2)
    add(f"{exp}.test.{tag}", "nets.measure", m, dict(tag=f"{exp}.{tag}", sets=sets), needs=(f"{exp}.train.{tag}",) + tuple(f"G.build.{q}" for q in sets), reads=tuple(f"g_{q}.pkl" for q in sets) + (f"P_{exp}.{tag}.pkl",), experiment=exp, prio=prio, mem=2, split="dev")


def e4(add):
    B, R, I = dict(kind="basis"), dict(kind="slots"), dict(kind="slots", mode="iterated")
    for s in (0, 1, 2):
        net(add, f"basis.s{s}", cfg=B, steps=1500, seed=s, prio=5 if s == 0 else 7)
        net(add, f"slots.s{s}", cfg=R, steps=3000, seed=s, prio=7 + s)
        # matched start: the same trained Basis practises on, alone or with a recurrent correction that starts at zero
        net(add, f"cont.s{s}", init=f"basis.s{s}", steps=1500, seed=10 + s, lr=1e-3, prio=8 + s)
        net(add, f"both.s{s}", init=f"basis.s{s}", cfg=dict(kind="both"), steps=1500, seed=10 + s, lr=1e-3, prio=8 + s)
    # is training adequate? budgets (the validation curve gives the shorter ones), capacities, learning rates
    net(add, "basis_small", cfg=dict(kind="basis", k=4, h=24), steps=1500, prio=9)
    net(add, "basis_big", cfg=dict(kind="basis", k=16, h=96), steps=1500, prio=9)
    net(add, "basis_long", cfg=B, steps=4500, prio=9)
    net(add, "basis_lr", cfg=B, steps=1500, lr=6e-3, prio=9)
    net(add, "slots_small", cfg=dict(kind="slots", d=20, h=32), steps=3000, prio=10)
    net(add, "slots_lr", cfg=R, steps=3000, lr=6e-4, prio=10)
    net(add, "slots_long", cfg=R, steps=7000, prio=11)
    net(add, "iter.s0", cfg=I, steps=1500, seed=0, prio=11)
    net(add, "jepa.s0", cfg=R, steps=3000, seed=0, jepa=0.3, prio=10)
    net(add, "jepa.s1", cfg=R, steps=3000, seed=1, jepa=0.3, prio=10)
    # does it use the evidence? the same training with the runs of another world, or with one run only
    net(add, "slots_shuffled", cfg=R, steps=1500, evidence="shuffled", prio=11)


def define(add):
    e1(add)
    data(add)
    e4(add)


LIFE = ("families", "engines", "extras", "labs", "graph", "scholar", "hybrid", "induce", "lives")
NET = "E4.basis.s0"


def life(add, tag, exp="E3", prio=8, exam=True, net=NET, **kw):
    snap = tuple(kw.get("snap", ()))
    pre, rd = ("E4.train.basis.s0",) if net else (), (f"P_{net}.pkl",) if net else ()
    add(f"{exp}.life.{tag}", "lives.life", LIFE, dict(kw, tag=f"{exp}.{tag}", net=net), needs=pre, reads=rd, writes=(f"S_{exp}.{tag}.pkl",) + tuple(f"S_{exp}.{tag}.{n}.pkl" for n in snap), category="training", split="train", experiment=exp, prio=prio, mem=1)
    for t in ((tag,) if exam else ()) + tuple(f"{tag}.{n}" for n in snap):
        add(f"{exp}.exam.{t}", "lives.exam", LIFE, dict(tag=f"{exp}.{t}", net=net), needs=(f"{exp}.life.{tag}",), reads=rd + (f"S_{exp}.{t}.pkl",), experiment=exp, prio=prio, mem=1, split="dev")


def e3(add):
    for t in ("none", "base", "rich"):                                                       # the net alone, with three given programs, with a generous hand-written library
        add(f"E3.exam.{t}", "lives.exam", LIFE, dict(tag=t, net=NET), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="E3", prio=6, mem=1, split="dev")
    for t in ("base", "rich"):
        add(f"E3.exam.{t}.nonet", "lives.exam", LIFE, dict(tag=t), experiment="E3", prio=6, mem=1, split="dev")
    for s in (0, 1, 2):
        life(add, f"full.s{s}", seed=s, snap=(15, 60, 120), prio=6 + s)
        for m in ("noinvent", "shuffled", "nomemory", "macros", "flatsearch"):
            life(add, f"{m}.s{s}", seed=s, mode=m, prio=9 + s)
    for p in range(8):
        for f in ("longecho", "switchyard", "tripwire")[:: 2 if p > 5 else 1]:              # switchyard: only 14 of the 60 worlds looked at are eligible, enough for six pairs
            add(f"E3.surprise.{f}.{p}", "lives.surprise", LIFE, dict(tag="base", family=f, pair=p, net=NET), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="E3", prio=6, mem=1, split="dev")
            if p < 4:
                add(f"E3.surprise_after_life.{f}.{p}", "lives.surprise", LIFE, dict(tag="E3.full.s0", family=f, pair=p, net=NET), needs=("E3.life.full.s0",), reads=(f"P_{NET}.pkl", "S_E3.full.s0.pkl"), experiment="E3", prio=8, mem=1, split="dev")
    add("E3.gating", "lives.gatings", LIFE, {}, experiment="E3", prio=7, mem=1, split="dev")


def e5(add):
    for s in (0, 1, 2):
        for n in (3, 8, 16):                                                               # kinds of worlds, at the same number of worlds, runs and candidates
            life(add, f"kinds{n}.s{s}", exp="E5", seed=s, nfam=n, prio=10 + s)
        life(add, f"few.s{s}", exp="E5", seed=s, worlds=3, prio=10 + s)                      # all kinds, but only three different laws of each
        # the same question for gradient learners: kinds of worlds against number of worlds, at the same number of training steps
        net(add, f"kinds5.s{s}", exp="E5", cfg=dict(kind="basis"), steps=1000, seed=s, kinds=5, prio=12 + s)
        net(add, f"kinds10.s{s}", exp="E5", cfg=dict(kind="basis"), steps=1000, seed=s, kinds=10, prio=12 + s)
        net(add, f"kinds20.s{s}", exp="E5", cfg=dict(kind="basis"), steps=1000, seed=s, kinds=20, prio=12 + s)
        net(add, f"kinds40.s{s}", exp="E5", cfg=dict(kind="basis"), steps=1000, seed=s, kinds=40, prio=12 + s)
        net(add, f"laws7.s{s}", exp="E5", cfg=dict(kind="basis"), steps=1000, seed=s, worlds=7, prio=12 + s)


_define = define


def define(add):
    _define(add)
    e3(add)
    e5(add)


POL = GEN + ("graph", "scholar", "hybrid", "policy", "probe")
PNET = "E4.basis.s0"


def e2(add):
    def harvest(tag, kind, n, needs=(), q=(), chunks=1, prio=6, **kw):
        """States and counterfactual returns; ``q``: value networks used while collecting."""
        ph = kind == "physical"
        for c in range(chunks):
            t = f"E2.{tag}.{c}"
            add(f"E2.harvest.{tag}.{c}", "probe.harvest", POL, dict(kw, tag=t, kind=kind, first=c * n, n=n, net=PNET if ph else None), needs=tuple(needs) + (("E4.train.basis.s0",) if ph else ()),
                reads=((f"P_{PNET}.pkl",) if ph else ()) + tuple(f"Q_{x}.pkl" for x in q), writes=(f"q_{t}.pkl",), category="counterfactual", split="train", experiment="E2", prio=prio, mem=1)
        return tuple(f"E2.{tag}.{c}" for c in range(chunks)), tuple(f"E2.harvest.{tag}.{c}" for c in range(chunks))

    def fit(tag, src, jobs, init=None, prio=7, **kw):
        t = f"E2.{tag}"
        kw.setdefault("epochs", 12 if tag.startswith("p.") else 30)
        add(f"E2.fit.{tag}", "probe.fit", POL, dict(kw, tag=t, sources=src, init=f"E2.{init}" if init else None), needs=tuple(jobs) + ((f"E2.fit.{init}",) if init else ()), reads=tuple(f"q_{s}.pkl" for s in src) + ((f"Q_E2.{init}.pkl",) if init else ()),
            writes=(f"Q_{t}.pkl",), category="training", split="train", experiment="E2", prio=prio, mem=1)
    done = {}
    for kind, short, n, m, ch in (("puzzle", "p", 3000, 3000, 1), ("physical", "w", 140, 110, 4)):
        base = 6 if short == "p" else 7
        s0, j0 = harvest(f"{short}.r0", kind, n, chunks=ch, behave=("random",), follow=("random", "focus") if short == "w" else ("random", "plan1"), prio=base)      # stage one: competent follow-up; last entry = the follow-up normally learned from
        for s in (0, 1, 2):
            fit(f"{short}.boot0.s{s}", s0, j0, seed=s, prio=base)
            fit(f"{short}.one.s{s}", s0, j0, seed=s, target=0, prio=base)                      # the same states, but only the immediate gain
            fit(f"{short}.scratch0.s{s}", s0, j0, seed=s, follow=0, prio=base)                 # from scratch: value of an action when everything after it is chosen blindly
        for line in ("boot", "scratch"):
            for rd in (1, 2):
                if short == "w" and (line == "scratch" or rd == 2):
                    continue
                prev = f"{line}{rd - 1}.s0"
                q = f"E2.{short}.{prev}"
                s1, j1 = harvest(f"{short}.{line}{rd}", kind, m, needs=(f"E2.fit.{short}.{prev}",), q=(q,), chunks=ch, behave=("random", f"Q:{q}", f"Q:{q}"), follow=("focus" if short == "w" else "random", f"Q:{q}"), seed=rd, prio=base + rd)
                for s in (0, 1, 2):
                    fit(f"{short}.{line}{rd}.s{s}", s1, j1, init=f"{short}.{line}{rd - 1}.s{s}", seed=10 + s, prio=base + rd)
                    if line == "boot" and rd == 1:
                        fit(f"{short}.stale1.s{s}", s1, j1, init=f"{short}.{line}{rd - 1}.s{s}", seed=10 + s, follow=0, prio=base + rd)      # the same new states with returns of an outdated follow-up policy
                done[short, line, rd] = (s1, j1)
    both = done["p", "boot", 1], done["w", "boot", 1]
    for s in (0, 1, 2):
        fit(f"joint.s{s}", both[0][0] + both[1][0], both[0][1] + both[1][1], seed=s, prio=9)

    def ev(name, kind, names, n, chunks=1, prio=9, **kw):
        ph = kind == "physical"
        tags = [q[2:] for q in names if q.startswith("Q:")]
        for c in range(chunks):
            add(f"E2.eval.{name}.{c}", "probe.compare", POL, dict(kw, kind=kind, names=names, n=n, first=c * n, net=PNET if ph else None), needs=tuple("E2.fit." + t[3:] for t in tags) + (("E4.train.basis.s0",) if ph else ()),
                reads=((f"P_{PNET}.pkl",) if ph else ()) + tuple(f"Q_{t}.pkl" for t in tags), experiment="E2", prio=prio, mem=1, split="dev")
    rules = ("focus", "random", "cheap", "info", "info_price", "focus_price")
    Q3 = lambda *t: tuple(f"Q:E2.{x}.s{s}" for x in t for s in (0, 1, 2))
    for k in ("puzzle2", "puzzle3", "puzzle2g5", "puzzle3g5"):
        ev(k, k, rules + ("script", "plan1") + Q3("p.boot0", "p.boot1", "p.boot2", "p.one", "p.stale1", "p.scratch0", "p.scratch1", "p.scratch2", "joint", "w.boot1"), 300, prio=9)
    w = tuple(x for x in rules if x != "cheap") + ("fill",)
    ev("physical", "physical", w + ("plan1",) + Q3("w.boot0", "w.boot1", "w.one", "w.stale1", "w.scratch0"), 11, chunks=8, prio=9)
    ev("physical_far", "physical", ("focus",) + Q3("joint", "p.boot2"), 11, chunks=8, prio=10)
    ev("physical_planN", "physical", ("focus", "planN"), 11, chunks=4, prio=10)
    ev("own", "physical", ("focus",) + Q3("w.boot1"), 11, chunks=8, prio=10, propose=3)
    ev("wide", "physical", ("focus",) + Q3("w.boot1"), 11, chunks=8, prio=10, cand=32)


_define2 = define


def define(add):
    _define2(add)
    e2(add)


MLM = GEN + ("ml", "nets", "transfer")
MLP = POL + ("ml", "nets", "transfer")


def e6(add):
    for c in range(6):
        add(f"E6.pack.train.{c}", "transfer.build", MLM, dict(name=f"ml_tr{c}", split="train", first=60 * c, n=60), writes=(f"g_ml_tr{c}.pkl",), category="data", split="train", experiment="E6", prio=6, mem=1)
    for c in range(2):
        add(f"E6.pack.dev.{c}", "transfer.build", MLM, dict(name=f"ml_dv{c}", split="dev", first=30 * c, n=30), writes=(f"g_ml_dv{c}.pkl",), category="data", split="dev", experiment="E6", prio=6, mem=1)
    tr, nt = tuple(f"ml_tr{c}" for c in range(6)), tuple(f"E6.pack.train.{c}" for c in range(6))
    gp = lambda *n: tuple(f"g_{x}.pkl" for x in n)
    add("E6.join.dev", "transfer.join", MLM, dict(name="ml_dev", parts=("ml_dv0", "ml_dv1")), needs=("E6.pack.dev.0", "E6.pack.dev.1"), reads=gp("ml_dv0", "ml_dv1"), writes=gp("ml_dev"), category="data", split="dev", experiment="E6", prio=6, mem=1)
    for n in (20, 360):
        add(f"E6.join.{n}", "transfer.join", MLM, dict(name=f"ml{n}", parts=tr, limit=n), needs=nt, reads=gp(*tr), writes=gp(f"ml{n}"), category="data", split="train", experiment="E6", prio=6, mem=1)
    add("E6.join.mixed", "transfer.join", MLM, dict(name="mixed", parts=tr, extra=("train",)), needs=nt + ("G.build.train",), reads=gp("train", *tr), writes=gp("mixed"), category="data", split="train", experiment="E6", prio=6, mem=2)

    def fitm(tag, data, init=None, need=(), **kw):
        t = f"E6.{tag}"
        add(f"E6.train.{tag}", "nets.fit", MLM, dict(kw, tag=t, dataset=data, init=init, valid="ml_dev"), needs=(f"E6.join.{data[2:] if data != 'mixed' else 'mixed'}", "E6.join.dev") + tuple(need), reads=gp(data) + ((f"P_{init}.pkl",) if init else ()), writes=(f"P_{t}.pkl",),
            category="training", split="train", experiment="E6", prio=8, mem=2)
        add(f"E6.test.{tag}", "nets.measure", MLM, dict(tag=t, sets=("ml_dev", "dev")), needs=(f"E6.train.{tag}", "E6.join.dev", "G.build.dev"), reads=gp("ml_dev", "dev") + (f"P_{t}.pkl",), experiment="E6", prio=8, mem=1, split="dev")
    for s in (0, 1, 2):
        add(f"E6.test.physics.s{s}", "nets.measure", MLM, dict(tag=f"E4.basis.s{s}", sets=("ml_dev",)), needs=(f"E4.train.basis.s{s}", "E6.join.dev"), reads=gp("ml_dev") + (f"P_E4.basis.s{s}.pkl",), experiment="E6", prio=8, mem=1, split="dev")
        for part in ("none", "all", "updater", "features", "shuffled"):
            g = f"E6.start.{part}.s{s}"
            add(f"E6.graft.{part}.s{s}", "transfer.graft", MLM, dict(tag=g, donor=f"E4.basis.s{s}", part=part, seed=s), needs=(f"E4.train.basis.s{s}",), reads=(f"P_E4.basis.s{s}.pkl",), writes=(f"P_{g}.pkl",), category="data", split="train", experiment="E6", prio=7, mem=1)
            for n in (20, 360):
                fitm(f"{part}{n}.s{s}", f"ml{n}", init=g, need=(f"E6.graft.{part}.s{s}",), steps=600, seed=s)
        fitm(f"matched.s{s}", "ml360", cfg=dict(kind="basis"), steps=2100, seed=s)             # ML only, with the steps the physics practice cost added
        fitm(f"mixed.s{s}", "mixed", cfg=dict(kind="basis"), steps=2100, seed=s)

    # experiment policies: harvested on ML problems with an ML-only predictor
    h = []
    for c in range(3):
        h.append(f"E6.harvest.{c}")
        add(h[-1], "probe.harvest", MLP, dict(tag=f"E6.ml.{c}", kind="ml", first=60 * c, n=60, behave=("random",), follow=("random", "focus"), net="E6.none360.s0"), needs=("E6.train.none360.s0",), reads=("P_E6.none360.s0.pkl",), writes=(f"q_E6.ml.{c}.pkl",),
            category="counterfactual", split="train", experiment="E6", prio=9, mem=1)
    src = tuple(f"E6.ml.{c}" for c in range(3))
    for s in (0, 1, 2):
        add(f"E6.fit.policy.s{s}", "probe.fit", MLP, dict(tag=f"E6.pol.s{s}", sources=src, seed=s), needs=tuple(h), reads=tuple(f"q_{x}.pkl" for x in src), writes=(f"Q_E6.pol.s{s}.pkl",), category="training", split="train", experiment="E6", prio=9, mem=1)
        add(f"E6.fit.adapted.s{s}", "probe.fit", MLP, dict(tag=f"E6.adapted.s{s}", sources=src[:1], seed=s, limit=60, init=f"E2.w.boot1.s{s}", lr=3e-4), needs=tuple(h) + (f"E2.fit.w.boot1.s{s}",), reads=(f"q_{src[0]}.pkl", f"Q_E2.w.boot1.s{s}.pkl"), writes=(f"Q_E6.adapted.s{s}.pkl",),
            category="training", split="train", experiment="E6", prio=9, mem=1)
    pol = tuple(f"{x}.s{s}" for x in ("E6.pol", "E2.w.boot1", "E6.adapted") for s in (0, 1, 2))
    for tag, net_ in (("fresh", "E6.none360.s0"), ("physics", "E6.all360.s0"), ("fresh20", "E6.none20.s0"), ("physics20", "E6.all20.s0"), ("zero", "E4.basis.s0")):
        for c in range(3):
            add(f"E6.square.{tag}.{c}", "probe.compare", MLP, dict(kind="ml", names=("focus", "random", "info", "plan1") + tuple(f"Q:{t}" for t in pol), n=20, first=20 * c, net=net_),
                needs=((f"E6.train.{net_[3:]}",) if net_.startswith("E6") else ("E4.train.basis.s0",)) + tuple(f"E6.fit.policy.s{s}" for s in (0, 1, 2)) + tuple(f"E6.fit.adapted.s{s}" for s in (0, 1, 2)) + tuple(f"E2.fit.w.boot1.s{s}" for s in (0, 1, 2)),
                reads=(f"P_{net_}.pkl",) + tuple(f"Q_{t}.pkl" for t in pol), experiment="E6", prio=10, mem=1, split="dev")
    for c in range(3):
        add(f"E6.library.{c}", "transfer.library_exam", MLP + ("induce", "lives"), dict(net="E6.all360.s0", libs=("none", "base", "E3.full.s0"), n=20, first=20 * c), needs=("E6.train.all360.s0", "E3.life.full.s0"), reads=("P_E6.all360.s0.pkl", "S_E3.full.s0.pkl"), experiment="E6", prio=10, mem=1, split="dev")


def e7(add):
    W = {"train": [f"tr{c}" for c in range(8)], "dev": [f"dv{c}" for c in range(8)], "wide": ["wide0", "wide1"]}
    for c in range(8):
        add(f"E7.problems.train.{c}", "transfer.problems", MLM, dict(name=f"tr{c}", split="train", first=6 * c, n=6), writes=(f"e7_tr{c}.pkl",), category="real training", split="train", experiment="E7", prio=6, mem=1)
        add(f"E7.problems.dev.{c}", "transfer.problems", MLM, dict(name=f"dv{c}", split="dev", first=4 * c, n=4), writes=(f"e7_dv{c}.pkl",), category="real training", split="dev", experiment="E7", prio=6, mem=1)
    for c in range(2):
        add(f"E7.problems.wide.{c}", "transfer.problems", MLM, dict(name=f"wide{c}", split="dev", first=100 + 3 * c, n=3, width=192), writes=(f"e7_wide{c}.pkl",), category="real training", split="dev", experiment="E7", prio=8, mem=1)
    need = {k: tuple(f"E7.problems.{k}.{c}" for c in range(len(v))) for k, v in W.items()}
    rd = {k: tuple(f"e7_{x}.pkl" for x in v) for k, v in W.items()}
    for k in ("dev", "wide"):
        add(f"E7.base.{k}", "transfer.baselines", MLM, dict(train=W["train"], test=W[k]), needs=need["train"] + need[k], reads=rd["train"] + rd[k], experiment="E7", prio=8, mem=1, split="dev")
    pols = (None, "focus", "Q:E2.w.boot1.s0", "Q:E6.pol.s0")
    for tag, net_ in (("physics", "E4.basis.s0"), ("fresh", "E6.none360.s0"), ("both", "E6.all360.s0"), ("mixed", "E6.mixed.s0")):
        for c in range(4):
            for arm, kw in (("plain", dict(policies=(None,))), ("probes", dict(policies=pols, probes=2)), ("list1", dict(policies=(None,), lists=1)), ("list2", dict(policies=(None,), lists=2))):
                q = [x[2:] for x in kw["policies"] if x and x.startswith("Q:")]
                add(f"E7.learner.{tag}.{arm}.{c}", "transfer.learners", MLP, dict(kw, train=W["train"], test=W["dev"][2 * c: 2 * c + 2], net=net_),
                    needs=need["train"] + need["dev"] + ((f"E6.train.{net_[3:]}",) if net_.startswith("E6") else ("E4.train.basis.s0",)) + (("E2.fit.w.boot1.s0", "E6.fit.policy.s0") if q else ()),
                    reads=rd["train"] + rd["dev"][2 * c: 2 * c + 2] + (f"P_{net_}.pkl",) + tuple(f"Q_{x}.pkl" for x in q), experiment="E7", prio=10, mem=1, split="dev")


_define3 = define


def define(add):
    _define3(add)
    e6(add)
    e7(add)


IMP = LIFE + ("packs", "ml", "targets", "improve")
TPACK = ("G.build.train", "G.build.fresh", "G.build.dev")


def e8(add):
    rd = ("g_train.pkl", "g_fresh.pkl", "g_dev.pkl")
    add("E8.identity", "improve.identity", IMP, {}, needs=TPACK, reads=rd, experiment="E8", prio=5, mem=1)

    def trial(exp, tag, target, needs=(), reads=(), prio=9, reps=(0, 1, 2, 3), split_reps=1, **kw):
        for q in reps[::split_reps]:
            hy = target == "hybrid"
            add(f"{exp}.trial.{tag}.{target}.{q}", "improve.trial", IMP, dict(kw, target=target, reps=tuple(range(q, q + split_reps))), needs=TPACK + tuple(needs) + (("E4.train.basis.s0", "E3.life.full.s0") if hy else ()), reads=rd + tuple(reads) + ((f"P_{NET}.pkl", "S_E3.full.s0.pkl") if hy else ()), category="search", experiment=exp, prio=prio, mem=1, split="dev")
    # E8: can an improver change learners at all? the third already contains the learned law
    for t, b, n in (("fast", 150, 12), ("tracer", 150, 12), ("echo", 150, 12), ("training", 100, 8), ("training_res", 60, 6), ("programs", 40, 4), ("hybrid", 60, 6)):
        for tag, kw in (("improver", {}), ("shuffled", dict(shuffled=True)), ("uniform", dict(style="uniform")), ("evolve", dict(style="evolve")), ("menu", dict(style="menu"))):
            if t in ("programs", "hybrid") and tag in ("evolve", "menu"):
                continue
            trial("E8", tag, t, prio=9 if tag in ("improver", "uniform") else 11, budget=b, n=n, name="E8", **kw)
    # E9, first attempt: improvers of improvers that practise on healthy learners. Kept as the documented failure (two lineages, last generation); ``e9b`` says why it failed, ``e9c`` holds the lineages that replace it
    for s in (0, 1):
        for g in (1, 2, 3):
            for line, kw in (("rec", dict(outer=40, lives=2)), ("fix", dict(outer=0, lives=12))):
                tag, par = f"E9.{line}{g}.s{s}", "I0" if g == 1 else f"E9.{line}{g - 1}.s{s}"
                add(f"E9.make.{line}{g}.s{s}", "improve.generation", IMP, dict(kw, tag=tag, parent=par, seed=s), needs=TPACK + (() if g == 1 else (f"E9.make.{line}{g - 1}.s{s}",)), reads=rd + (() if g == 1 else (f"I_{par}.pkl",)), writes=(f"I_{tag}.pkl",), category="search", split="train", experiment="E9", prio=7 + g, mem=1)
    for t, b, n in (("echo", 60, 12), ("training_res", 40, 6)):
        trial("E9", "I0", t, prio=11, budget=b, n=n, name="E9", reps=(0, 1, 2, 3, 4, 5), split_reps=3)
        for s in (0, 1):
            for line in ("rec", "fix"):
                x = f"E9.{line}3.s{s}"
                trial("E9", f"{line}3.s{s}.native", t, needs=(f"E9.make.{line}3.s{s}",), reads=(f"I_{x}.pkl",), prio=12, budget=b, n=n, name="E9", reps=(0, 1, 2, 3, 4, 5), split_reps=3, improver=x, archive="native")


_define4 = define


def define(add):
    _define4(add)
    e8(add)


def a0(add):
    old = ("review", "d1.neural", "d1.planner", "d1.grow", "d1.compare", "d1.confirm", "d1.records", "d1.rsi", "d1.engine_train")
    for f in ("advantage", "revision", "improvement_per_run", "prefixes", "planner", "growth", "comparison", "eligibility", "text_overlap", "cost_of_batch", "rsi_seeds", "optimizer", "no_ops"):
        add(f"A0.{f}", f"review.{f}", old + (("ml",) if f == "text_overlap" else ()), {}, needs=tuple(f"E1.build.{s}" for s in ("train16", "known", "combos", "laws", "simulators", "crucible")) if f == "eligibility" else (), experiment="A0", prio=1, mem=2, split="diagnostic")
    for c in range(3):
        add(f"A0.eligibility_again.{c}", "review.eligibility_again", old + ("fix", "d1.worlds"), dict(n=200, first=200 * c), experiment="A0", prio=2, mem=2, split="diagnostic")


_define5 = define


def define(add):
    _define5(add)
    a0(add)


def e1b(add):
    m = GEN + ("hybrid", "revise")
    for c in range(3):
        add(f"E1.revision.tune.{c}", "revise.tune", m, dict(net=NET, seed=c), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), category="training", split="train", experiment="E1", prio=6, mem=1)
        for q in range(3):
            add(f"E1.revision.study.{c}.{q}", "revise.study", m, dict(net=NET, numbers=f"E1.revision.tune.{c}", per=1, first=q), needs=(f"E1.revision.tune.{c}",), reads=(f"P_{NET}.pkl",), experiment="E1", prio=7, mem=1, split="dev")


_define6 = define


def define(add):
    _define6(add)
    e1b(add)


def e1c(add):
    """§12 growth without touching the learner; and the control "no programs" made strict."""
    m = LIFE + ("revise", "growth")
    n = (("dev", "gate3"), ("dev", "vardelay"), ("dev", "fuse"), ("dev", "burst"), ("dev", "melt"), ("surprise", "longecho"), ("surprise", "tripwire"), ("surprise", "switchyard"))
    for s, f in n:
        for c in range(3):
            add(f"E1.growth.{f}.{c}", "growth.study", m, dict(net=NET, family=f, split=s, worlds=2, first=6000 + 40 * c, tries=1000), needs=("E1.revision.tune.0",), reads=(f"P_{NET}.pkl",), experiment="E1", prio=7 + c, mem=1, split="dev")
    add("E3.exam.quiet", "growth.exam_quiet", m, dict(net=NET), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="E3", prio=6, mem=1, split="dev")


def e10(add):
    m = LIFE + ("sustain",)

    def exam(name, kind, tag=None, net=None, needs=(), prio=8, shards=1, **kw):
        rd = ((f"S_{tag}.pkl",) if tag else ()) + ((f"P_{net}.pkl",) if net else ())
        for c in range(shards):
            add(f"E10.exam.{name}.{c}", "sustain.exam", m, dict(kw, kind=kind, tag=tag, net=net, shard=(c, shards)), needs=tuple(needs), reads=rd, experiment="E10", prio=prio, mem=1, split="dev")
    exam("base", "base", prio=6)
    exam("rich", "rich", prio=7)
    for s in (0, 1, 2):
        # D executable abstractions: the lives of E3, and longer ones
        for n in (15, 60, 120, None):
            t = f"E3.full.s{s}" + (f".{n}" if n else "")
            exam(f"library.s{s}.w{n or 240}", "lib", t, needs=(f"E3.life.full.s{s}",), prio=8 + s)
            exam(f"both.s{s}.w{n or 240}", "lib", t, net=f"E10.data.w{ {15: 1, 60: 2, 120: 3, None: 7}[n]}.s{s}", needs=(f"E3.life.full.s{s}", f"E10.train.data.w{ {15: 1, 60: 2, 120: 3, None: 7}[n]}.s{s}"), prio=9 + s)
        # A ordinary training on the same number of worlds: so many laws of each of 40 kinds
        for w in (1, 2, 3, 7, 15):
            net(add, f"data.w{w}.s{s}", exp="E10", cfg=dict(kind="basis"), steps=1000, seed=s, worlds=w, prio=8 + s)
            exam(f"net.s{s}.w{w * 40}", "base", None, net=f"E10.data.w{w}.s{s}", needs=(f"E10.train.data.w{w}.s{s}",), prio=8 + s)
        # B raw episodes and C counts, from one and the same life
        sn = (0, 15, 60, 240, 960)
        add(f"E10.remember.s{s}", "sustain.remember", m, dict(tag=f"E10.mem.s{s}", seed=s, snap=sn), writes=tuple(f"S_E10.mem.s{s}.{n}.pkl" for n in sn), category="training", split="train", experiment="E10", prio=8 + s, mem=1)
        for n in sn:
            for k, kind in (("counts", "lib"), ("episodes", "episodes")):
                if n or k == "counts":
                    exam(f"{k}.s{s}.w{n}", kind, f"E10.mem.s{s}.{n}", needs=(f"E10.remember.s{s}",), prio=9 + s)
        # E learned investigation: the same value network after more and more recorded investigations
        for n in (100, 400, 1600):
            add(f"E10.policy.fit.n{n}.s{s}", "probe.fit", POL, dict(tag=f"E10.p{n}.s{s}", sources=("E2.p.r0.0",), seed=s, epochs=max(12, 20000 // n // 4), limit=n), needs=("E2.harvest.p.r0.0",), reads=("q_E2.p.r0.0.pkl",), writes=(f"Q_E10.p{n}.s{s}.pkl",), category="training", split="train", experiment="E10", prio=9 + s, mem=1)
        for st in ("uniform", "difficulty", "error", "progress", "transfer", "counter"):
            add(f"E10.life.{st}.s{s}", "sustain.curriculum", m, dict(tag=f"E10.{st}.s{s}", style=st, seed=s), writes=(f"S_E10.{st}.s{s}.pkl",), category="training", split="train", experiment="E10", prio=10 + s, mem=1)
            exam(f"{st}.s{s}", "lib", f"E10.{st}.s{s}", needs=(f"E10.life.{st}.s{s}",), prio=10 + s)
    names = ("focus",) + tuple(f"Q:E10.p{n}.s{s}" for n in (100, 400, 1600) for s in (0, 1, 2)) + tuple(f"Q:E2.p.boot0.s{s}" for s in (0, 1, 2))
    for k in ("puzzle2", "puzzle3g5"):
        add(f"E10.policy.eval.{k}", "probe.compare", POL, dict(kind=k, names=names, n=300, net=None), needs=tuple(f"E10.policy.fit.n{n}.s{s}" for n in (100, 400, 1600) for s in (0, 1, 2)) + tuple(f"E2.fit.p.boot0.s{s}" for s in (0, 1, 2)),
            reads=tuple(f"Q_{q[2:]}.pkl" for q in names if q[:2] == "Q:"), experiment="E10", prio=11, mem=1, split="dev")


_define7 = define


def define(add):
    _define7(add)
    e1c(add)
    e10(add)


def e7b(add):
    """Rules found by E8 in real training, with every rule's step sizes tuned on the same practice problems."""
    J = tuple(f"E8.trial.{a}.training.{q}" for a in ("improver", "uniform") for q in range(4))
    m = MLM + ("targets", "rules")
    P = {"train": [(f"race_tr{c}", (f"tr{2 * c}", f"tr{2 * c + 1}")) for c in range(4)], "dev": [(f"race_dv{c}", (f"dv{2 * c}", f"dv{2 * c + 1}")) for c in range(4)]}
    for k, v in P.items():
        for n, p in v:
            add(f"E7.race.{n[5:]}", "rules.race", m, dict(name=n, problems=p, jobs=J), needs=J + tuple(f"E7.problems.{k}.{x[2:]}" for x in p), reads=tuple(f"e7_{x}.pkl" for x in p), writes=(f"e7_{n}.pkl",), category="real training", split=k, experiment="E7", prio=9, mem=1)
    a, b = tuple(n for n, _ in P["train"]), tuple(n for n, _ in P["dev"])
    add("E7.league.dev", "rules.league", m, dict(train=a, test=b), needs=tuple(f"E7.race.{x[5:]}" for x in a + b), reads=tuple(f"e7_{x}.pkl" for x in a + b), experiment="E7", prio=9, mem=1, split="dev")
    # second race: rules scored at their own best step size while they are searched, and a search that keeps learning over its rounds
    rd = ("g_train.pkl", "g_fresh.pkl", "g_dev.pkl")
    for q in range(4):
        for arm, kw in (("learn", {}), ("fixed", dict(learn=False)), ("uniform", dict(style="uniform")), ("taught", dict(improver="E9.prac1.s0"))):
            tg = arm == "taught"
            add(f"E8.trial.search_{arm}.tuned.{q}", "repair.discover", IMP + ("repair",), dict(kw, rounds=20, budget=60, seed=q), needs=TPACK + (("E9.make.prac1.s0",) if tg else ()), reads=rd + (("I_E9.prac1.s0.pkl",) if tg else ()), category="search", experiment="E8", prio=8, mem=1, split="dev")
        add(f"E8.trial.search_long.tuned_full.{q}", "repair.discover", IMP + ("repair",), dict(target="tuned_full", rounds=50, budget=60, seed=q), needs=TPACK, reads=rd, category="search", experiment="E8", prio=8, mem=1, split="dev")          # as long as the real runs
    for k, v in P.items():
        for n, p in v:
            n = n.replace("race", "race2")
            add(f"E7.{n.replace('_', '.')}", "rules.race", m, dict(name=n, problems=p, jobs=RACERS), needs=RACERS + tuple(f"E7.problems.{k}.{x[2:]}" for x in p), reads=tuple(f"e7_{x}.pkl" for x in p), writes=(f"e7_{n}.pkl",), category="real training", split=k, experiment="E7", prio=9, mem=1)
    a, b = tuple(x.replace("race", "race2") for x in a), tuple(x.replace("race", "race2") for x in b)
    add("E7.league2.dev", "rules.league", m, dict(train=a, test=b), needs=tuple(f"E7.{x.replace('_', '.')}" for x in a + b), reads=tuple(f"e7_{x}.pkl" for x in a + b), experiment="E7", prio=9, mem=1, split="dev")


RACERS = tuple(f"E8.trial.{a}.training.{q}" for a in ("improver", "uniform") for q in range(4)) + tuple(f"E8.trial.search_{a}.tuned.{q}" for a in ("learn", "taught", "fixed", "uniform") for q in range(4)) + tuple(f"E8.trial.search_long.tuned_full.{q}" for q in range(4))


_define8 = define


def define(add):
    _define8(add)
    e7b(add)


def e4b(add):
    """Strong fixed baselines for "more knowledge from the same observations": hand-written terms with trained weighing, random terms with trained weighing."""
    m = GEN + ("nets", "fixed")
    for s in (0, 1, 2):
        for k, st in (("hand", 1500), ("frozen", 1500)):
            t = f"E4.{k}.s{s}"
            add(f"E4.train.{k}.s{s}", "fixed.fit", m, dict(tag=t, cfg=dict(kind=k), steps=st, seed=s), needs=("G.build.train", "G.build.dev"), reads=("g_train.pkl",), writes=(f"P_{t}.pkl",), category="training", split="train", experiment="E4", prio=6 + s, mem=2)
            add(f"E4.test.{k}.s{s}", "fixed.measure", m, dict(tag=t, sets=("fresh", "dev")), needs=(f"E4.train.{k}.s{s}", "G.build.fresh", "G.build.dev"), reads=("g_fresh.pkl", "g_dev.pkl", f"P_{t}.pkl"), experiment="E4", prio=6 + s, mem=2, split="dev")


_define9 = define


def define(add):
    _define9(add)
    e4b(add)


def e3b(add):
    """How little evidence is enough for a transferable idea: the first world gives 2 or 4 experiments instead of 12."""
    for n in (2, 4):
        for f in ("longecho", "switchyard", "tripwire"):
            for p in range(6 if f == "switchyard" else 8):
                add(f"E3.surprise_few.{n}.{f}.{p}", "lives.surprise", LIFE, dict(tag="base", family=f, pair=p, net=NET, runs=n), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="E3", prio=7, mem=1, split="dev")


_define10 = define


def define(add):
    _define10(add)
    e3b(add)


def traces(add):
    m = LIFE + ("learner", "probe", "policy", "ml", "transfer", "rules", "trace")
    for f, s, i in (("longecho", "surprise", 12000), ("tripwire", "surprise", 12000), ("switchyard", "surprise", 12000), ("rootfinder", "dev", 12000)):
        add(f"TRACE.physical.{f}", "trace.physical", m, dict(split=s, family=f, first=i), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="TRACE", prio=20, mem=1, split="dev")
    for q in range(2):
        add(f"TRACE.training.{q}", "trace.training", m, dict(name="dv0", which=q, rules="E8.trial.search_learn.tuned.0"), needs=("E7.problems.dev.0", "E6.train.all360.s0", "E8.trial.search_learn.tuned.0"), reads=("e7_dv0.pkl", "P_E6.all360.s0.pkl"), experiment="TRACE", prio=20, mem=1, split="dev")
    for t in ("echo", "training_res"):
        add(f"TRACE.rework.{t}", "trace.rework", IMP + ("trace", "learner"), dict(target=t, improvers=("I0", "E9.self1.s0", "E9.self3.s0", "E9.prac3.s0"), budget=60), needs=TPACK + ("E9.make.self3.s0", "E9.make.prac3.s0"), reads=("g_train.pkl", "g_fresh.pkl", "g_dev.pkl") + tuple(f"I_E9.{x}.s0.pkl" for x in ("self1", "self3", "prac3")), experiment="TRACE", prio=20, mem=1, split="dev")


_define11 = define


def define(add):
    _define11(add)
    traces(add)


def e4c(add):
    """The conventional in-context learner (a Transformer over the raw evidence) on the same worlds, prefixes, questions and loss; and conventional training from scratch on one world's demonstrations."""
    m = GEN + ("nets", "attend")
    for t, st, s, lr, c in (("attend.s0", 4000, 0, 1e-3, {}), ("attend.s1", 4000, 1, 1e-3, {}), ("attend.s2", 4000, 2, 1e-3, {}), ("attend_long", 12000, 0, 1e-3, {}), ("attend_lr", 4000, 0, 3e-3, {}), ("attend_big", 4000, 0, 1e-3, dict(d=128))):
        g = f"E4.{t}"
        add(f"E4.train.{t}", "attend.fit", m, dict(tag=g, cfg=dict(kind="attend", **c), steps=st, seed=s, lr=lr), needs=("G.build.train", "G.build.dev"), reads=("g_train.pkl",), writes=(f"P_{g}.pkl",), category="training", split="train", experiment="E4", prio=7 + s, mem=2)
        add(f"E4.test.{t}", "attend.measure", m, dict(tag=g, sets=("fresh", "dev")), needs=(f"E4.train.{t}", "G.build.fresh", "G.build.dev"), reads=("g_fresh.pkl", "g_dev.pkl", f"P_{g}.pkl"), experiment="E4", prio=7 + s, mem=2, split="dev")
    m = LIFE + ("revise", "growth", "sequence")
    for sp, F in (("dev", ("gate3", "allee", "vardelay", "fuse", "melt", "burst", "rootfinder", "controller")), ("surprise", ("longecho", "switchyard", "tripwire"))):
        for f in F:
            add(f"E4.sequence.{f}", "sequence.study", m, dict(family=f, split=sp), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="E4", prio=9, mem=1, split="dev", category="real training")


_define12 = define


def define(add):
    _define12(add)
    e4c(add)


def e4d(add):
    """What binds the learner, and the answer to it: a belief whose capacity grows with the evidence (``kernel``). Ablations: only the noise is adapted; one fixed alternative; no practised functions; no practice at all."""
    m = GEN + ("nets", "kernel")

    def test(tag, need):
        add(f"E4.test.{tag}", "kernel.measure", m, dict(tag=f"E4.{tag}", sets=("fresh", "dev")), needs=(need, "G.build.fresh", "G.build.dev"), reads=("g_fresh.pkl", "g_dev.pkl", f"P_E4.{tag}.pkl"), experiment="E4", prio=6, mem=2, split="dev")
    arms = [(f"kernel.s{s}", f"E4.basis.s{s}", {}, s) for s in (0, 1, 2)] + [("kernel_noise.s0", "E4.basis.s0", dict(only=(0, 1)), 0), ("kernel_fixed.s0", "E4.basis.s0", dict(only=(3,)), 0), ("kernel_plain.s0", None, dict(plain=True), 0), ("kernel_scratch.s0", None, {}, 0)]
    for t, d, c, s in arms:
        add(f"E4.train.{t}", "kernel.fit", m, dict(tag=f"E4.{t}", donor=d, cfg=dict(kind="kernel", **c), steps=800, bs=6, lr=2e-3, seed=10 + s), needs=("G.build.train", "G.build.dev") + ((f"E4.train.{d[3:]}",) if d else ()), reads=("g_train.pkl",) + ((f"P_{d}.pkl",) if d else ()),
            writes=(f"P_E4.{t}.pkl",), category="training", split="train", experiment="E4", prio=5 + s, mem=3)
        test(t, f"E4.train.{t}")
    add("E4.train.gp_raw", "kernel.raw", m, dict(tag="E4.gp_raw"), writes=("P_E4.gp_raw.pkl",), category="data", split="train", experiment="E4", prio=5, mem=1)
    test("gp_raw", "E4.train.gp_raw")
    m = m + ("attend", "fixed", "limits")
    for t in ("basis.s0", "hand.s0", "cont.s0", "slots.s0", "attend.s0", "gp_raw", "kernel_noise.s0", "kernel_fixed.s0", "kernel_plain.s0") + tuple(f"kernel.s{s}" for s in (0, 1, 2)):
        for p in range(2):
            add(f"E4.limits.{t}.{p}", "limits.study", m, dict(tags=(f"E4.{t}",), per=2, first=21000 + 500 * p, sensors=t in ("basis.s0", "hand.s0", "kernel.s0")), needs=(f"E4.train.{t}",), reads=(f"P_E4.{t}.pkl",), experiment="E4", prio=8, mem=3, split="dev")


_define13 = define


def define(add):
    _define13(add)
    e4d(add)


def e10b(add):
    """The integrated learner with functions that grow with the evidence, in the same exams as every other learner (its network alone; with programs) and in the experiment of one surprise."""
    m = LIFE + ("nets", "sustain", "growth", "kernel", "grown")
    for s in range(3):
        n = f"E4.kernel.s{s}"
        for kind in ("none", "base"):
            add(f"E10.exam.grown_{kind}.s{s}", "grown.exam", m, dict(how="grown", kind=kind, net=n), needs=(f"E4.train.kernel.s{s}",), reads=(f"P_{n}.pkl",), experiment="E10", prio=6 + s, mem=1, split="dev")
            if s == 0:
                add(f"E10.exam.fixed_{kind}.s{s}", "grown.exam", m, dict(how="steady", kind=kind, net=NET), needs=("E4.train.basis.s0",), reads=(f"P_{NET}.pkl",), experiment="E10", prio=6, mem=1, split="dev")
    for f in ("longecho", "switchyard", "tripwire"):
        for p in range(6 if f == "switchyard" else 8):
            add(f"E3.surprise_grown.{f}.{p}", "grown.surprise", m, dict(tag="base", family=f, pair=p, net="E4.kernel.s0"), needs=("E4.train.kernel.s0",), reads=("P_E4.kernel.s0.pkl",), experiment="E3", prio=7, mem=1, split="dev")


_define14 = define


def define(add):
    _define14(add)
    e10b(add)


def e7c(add):
    """Costs at three goals and share of problems solved within a budget."""
    tr, dv = tuple(f"tr{c}" for c in range(8)), tuple(f"dv{c}" for c in range(8))
    N_ = ("E6.all360.s0", "E6.none360.s0", "E4.basis.s0")
    for c in range(4):
        x = dv[2 * c: 2 * c + 2]
        add(f"E7.quality.{c}", "curves.quality", MLP + ("curves",), dict(train=tr, test=x, nets=N_), needs=tuple(f"E7.problems.train.{q}" for q in range(8)) + tuple(f"E7.problems.dev.{q}" for q in (2 * c, 2 * c + 1)) + ("E6.train.all360.s0", "E6.train.none360.s0", "E4.train.basis.s0"),
            reads=tuple(f"e7_{y}.pkl" for y in tr + x) + tuple(f"P_{t}.pkl" for t in N_), experiment="E7", prio=10, mem=1, split="dev")


_define15 = define


def define(add):
    _define15(add)
    e7c(add)


def e10c(add):
    """The same learner with the order turned round: programs first, flexible functions only for what they leave over (``grown.After``)."""
    m = LIFE + ("nets", "sustain", "growth", "kernel", "grown")
    for s in range(3):
        n = f"E4.kernel.s{s}"
        add(f"E10.exam.after_lived.s{s}", "grown.exam", m, dict(how="after", kind="lib", tag=f"E3.full.s{s}", net=n), needs=(f"E4.train.kernel.s{s}", f"E3.life.full.s{s}"), reads=(f"P_{n}.pkl", f"S_E3.full.s{s}.pkl"), experiment="E10", prio=6 + s, mem=1, split="dev")          # practised network and practised programs
        c = m + ("credence",)
        life = dict(needs=(f"E4.train.kernel.s{s}", f"E3.life.full.s{s}"), reads=(f"P_{n}.pkl", f"S_E3.full.s{s}.pkl"))
        for x in ("", ".exchanged") if not s else ("",):                                     # how far an explanation may be believed, learned from the experiments that followed it
            w = f"E10.credence.s{s}{x}"
            add(w, "credence.learn", c, dict(name=w, net=n, tag=f"E3.full.s{s}", exchanged=bool(x)), needs=life["needs"], reads=life["reads"], writes=(f"K_{w}.pkl",), category="training", split="train", experiment="E10", prio=6 + s, mem=2)
        for x in (f"E10.credence.s{s}", "person") + ((f"E10.credence.s{s}.exchanged",) if not s else ()):
            a = "learned" if x[-1] == str(s) else x.split(".")[-1]
            add(f"E10.exam.believe_{a}.s{s}", "grown.exam", c, dict(how="after", kind="lib", tag=f"E3.full.s{s}", net=n, weights=x), needs=life["needs"] + ((x,) if x != "person" else ()), reads=life["reads"] + ((f"K_{x}.pkl",) if x != "person" else ()),
                experiment="E10", prio=6 + s, mem=1, split="dev")
        if not s:
            for k in ("base", "rich"):                                                       # the same learner without any practice, also with a generous library written by a person
                add(f"E10.exam.after_raw_{k}", "grown.exam", m, dict(how="after", kind=k, net="E4.gp_raw"), needs=("E4.train.gp_raw",), reads=("P_E4.gp_raw.pkl",), experiment="E10", prio=6, mem=1, split="dev")
        add(f"E10.exam.after_base.s{s}", "grown.exam", m, dict(how="after", kind="base", net=n), needs=(f"E4.train.kernel.s{s}",), reads=(f"P_{n}.pkl",), experiment="E10", prio=6 + s, mem=1, split="dev")
    for f in ("longecho", "switchyard", "tripwire"):
        for p in range(6 if f == "switchyard" else 8):
            add(f"E3.surprise_later.{f}.{p}", "grown.surprise", m, dict(how="after", tag="base", family=f, pair=p, net="E4.kernel.s0"), needs=("E4.train.kernel.s0",), reads=("P_E4.kernel.s0.pkl",), experiment="E3", prio=7, mem=1, split="dev")


_define16 = define


def define(add):
    _define16(add)
    e10c(add)


def e9b(add):
    """Failure diagnosis of self-editing: is there a better improver within one or three edits, and how many measurements would show it?"""
    for slots in (0, 1, 3):
        for q in range({0: 3, 1: 3, 3: 1}[slots]):
            m = 4 if slots == 0 else 8
            if slots < 3:
                add(f"E9.terrain.damaged.{slots}.{q}", "terrain.survey", IMP + ("terrain", "repair"), dict(n=m, first=m * q, slots=slots, practice="damaged"), reads=("g_train.pkl", "g_fresh.pkl", "g_dev.pkl"), experiment="E9", category="search", prio=6, mem=1, split="dev")
            add(f"E9.terrain.{slots}.{q}", "terrain.survey", IMP + ("terrain",), dict(n=m, first=m * q, slots=slots), reads=("g_train.pkl", "g_fresh.pkl", "g_dev.pkl"), experiment="E9", category="search", prio=6, mem=1, split="dev")
    for q in range(3):                                                                       # the same edits by hand for an improver that has learned what changes are worth
        add(f"E9.terrain.taught.0.{q}", "terrain.survey", IMP + ("terrain", "repair"), dict(n=4, first=4 * q, slots=0, practice="damaged", improver="E9.prac1.s0"), needs=("E9.make.prac1.s0",), reads=("g_train.pkl", "g_fresh.pkl", "g_dev.pkl", "I_E9.prac1.s0.pkl"), experiment="E9", category="search", prio=6, mem=1, split="dev")
    for t in ("fast", "ridge", "tracer", "training"):
        add(f"E9.ceiling.damaged.{t}", "repair.ceiling", IMP + ("repair",), dict(base=t, budgets=(20, 40, 80, 160) if t != "training" else (20, 40, 80)), reads=("g_train.pkl", "g_fresh.pkl", "g_dev.pkl"), experiment="E9", category="search", prio=6, mem=1, split="dev")
    for t, big in (("fast", 640), ("tracer", 640), ("training", 160)):
        for st in ("improver", "uniform", "menu"):
            add(f"E9.ceiling.{t}.{st}", "terrain.ceiling", IMP + ("terrain",), dict(target=t, budgets=[b for b in (20, 40, 80, 160, 320, 640) if b <= big], styles=(st,), reps=8 if t != "training" else 6), reads=("g_train.pkl", "g_fresh.pkl", "g_dev.pkl"), experiment="E9", category="search", prio=6, mem=1, split="dev")


def e9c(add):
    """Improvers that practise on damaged learners, where there is something to win, and learn what a change is worth. prac: ordinary learning, fixed structure; self: the same loop with work on the improver's own programs;
    prac practises with the evaluations self spends on itself (80 measurements of 3 problems and an independent test of 30 problems, 40 evaluations each: 12000 = 300 problems)."""
    g = ("g_train.pkl", "g_fresh.pkl", "g_dev.pkl")
    m = IMP + ("repair",)

    def make(tag, parent, prio, s, **kw):
        add(f"E9.make.{tag}.s{s}", "improve.generation", m, dict(kw, tag=f"E9.{tag}.s{s}", parent=parent, seed=s, practice="damaged"), needs=TPACK + (() if parent == "I0" else ("E9.make." + parent[3:],)), reads=g + (() if parent == "I0" else (f"I_{parent}.pkl",)), writes=(f"I_E9.{tag}.s{s}.pkl",),
            category="search", split="train", experiment="E9", prio=prio, mem=1)
    for s in (0, 1, 2):
        for k in (1, 2, 3):
            make(f"prac{k}", "I0" if k == 1 else f"E9.prac{k - 1}.s{s}", 6 + k, s, outer=0, lives=360)
            make(f"self{k}", "I0" if k == 1 else f"E9.self{k - 1}.s{s}", 6 + k, s, outer=80, test=30, lives=60)
        for k in (1, 2, 3):                                                                  # the same two lines from a beginning that learns what changes are worth but does not use it: can the improver find that out about itself?
            for line, kw in (("raw_prac", dict(outer=0, lives=360)), ("raw_self", dict(outer=80, test=30, lives=60))):
                make(f"{line}{k}", "I0" if k == 1 else f"E9.{line}{k - 1}.s{s}", 6 + k, s, **kw, **(dict(without="screen") if k == 1 else {}))
        make("n15", "I0", 7, s, outer=0, lives=15)
        make("n60", "I0", 7, s, outer=0, lives=60)
        make("mix", "I0", 8, s, outer=0, lives=360, mix=True)
        make("mixed_up", "I0", 7, s, outer=0, lives=360, shuffle=True)
        for name, arms in (("learn", ("n15", "n60", "prac1", "mix", "mixed_up")), ("lines", ("prac1", "prac2", "prac3", "self1", "self2", "self3")), ("raw", ("raw_prac1", "raw_prac3", "raw_self1", "raw_self2", "raw_self3"))):
            for b, n in (("fast", 14), ("ridge", 14), ("tracer", 14), ("echo", 14), ("training", 8), ("training_res", 8)):
                add(f"E9.exam.{name}.{b}.s{s}", "repair.exam", m, dict(improvers={"I0": "I0"} | {a: f"E9.{a}.s{s}" for a in arms}, bases=(b,), problems=n, first=500000 + 1000 * s), needs=TPACK + tuple(f"E9.make.{a}.s{s}" for a in arms), reads=g + tuple(f"I_E9.{a}.s{s}.pkl" for a in arms), category="search", experiment="E9", prio=9, mem=1, split="dev")
            for b in ("echo", "training_res"):                                                # healthy learners never practised on: is there anything left to win, and is it found?
                add(f"E9.exam.{name}.healthy.{b}.s{s}", "repair.exam", m, dict(improvers={"I0": "I0"} | {a: f"E9.{a}.s{s}" for a in arms}, bases=(b,), problems=8, budget=60, n=8, undamaged=True, tag=f"healthy {s}"), needs=TPACK + tuple(f"E9.make.{a}.s{s}" for a in arms), reads=g + tuple(f"I_E9.{a}.s{s}.pkl" for a in arms), category="search", experiment="E9", prio=9, mem=1, split="dev")


def e8t(add):
    """E8 with an improver that has learned from practice what a change is worth (``repair``), next to the untrained one."""
    rd = ("g_train.pkl", "g_fresh.pkl", "g_dev.pkl", "I_E9.prac1.s0.pkl")
    for t, b, n, k in (("echo", 150, 12, 4), ("training_res", 60, 6, 4), ("programs", 40, 4, 4), ("hybrid", 60, 6, 4)):
        for q in range(k):
            hy = t == "hybrid"
            add(f"E8.trial.taught.{t}.{q}", "improve.trial", IMP + ("repair",), dict(target=t, reps=(q,), budget=b, n=n, name="E8", improver="E9.prac1.s0"), needs=TPACK + ("E9.make.prac1.s0",) + (("E4.train.basis.s0", "E3.life.full.s0") if hy else ()), reads=rd + ((f"P_{NET}.pkl", "S_E3.full.s0.pkl") if hy else ()),
                category="search", experiment="E8", prio=9, mem=1, split="dev")


_define17 = define


def define(add):
    _define17(add)
    e9c(add)
    e8t(add)
    e9b(add)


def e4e(add):
    """Does the learner know what it does not know, also where nobody can know?"""
    m = GEN + ("nets", "hybrid", "scholar", "kernel", "grown", "doubt")
    for k in ("basis", "kernel"):
        for s in range(3):
            add(f"E4.doubt.{k}.s{s}", "doubt.study", m, dict(net=f"E4.{k}.s{s}", split="dev", per=4), needs=(f"E4.train.{k}.s{s}",), reads=(f"P_E4.{k}.s{s}.pkl",), experiment="E4", prio=7 + s, mem=1, split="dev")


_define18 = define


def define(add):
    _define18(add)
    e4e(add)
