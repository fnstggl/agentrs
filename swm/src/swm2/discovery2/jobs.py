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
    for s in (0, 1):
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
        for f in ("longecho", "switchyard", "tripwire"):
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
