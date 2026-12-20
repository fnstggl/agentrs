"""Tests for recognition training, dreams, the ranker, the wake-sleep learner and checkpoint round-trip."""
import numpy as np

from swm2.ws import dsl
from swm2.ws.data import Task
from swm2.ws.dreams import make_dreams
from swm2.ws.features import DIM, task_features
from swm2.ws.learner import Config, WakeSleepLearner
from swm2.ws.program import Grammar, Registry, parse, run
from swm2.ws.ranker import Ranker
from swm2.ws.recognition import Recognizer


def rand_grid(rng, h, w, k=4):
    g = np.zeros((h, w), dtype=np.int8)
    for _ in range(k):
        r, c = rng.integers(h - 2), rng.integers(w - 2)
        g[r:r + rng.integers(1, 3), c:c + rng.integers(1, 3)] = rng.integers(1, 9)
    return g


def synth_task(prog, uid, seed, n_alt=2):
    rng = np.random.default_rng(seed)
    e = parse(prog)
    reg = Registry()
    pairs = []
    while len(pairs) < 6 + 3 * n_alt:
        x = rand_grid(rng, int(rng.integers(6, 10)), int(rng.integers(6, 10)))
        try:
            y = run(e, x, reg)
        except Exception:
            continue
        if not (y.shape == x.shape and (y == x).all()):
            pairs.append((x, y))
    demo, test, rest = pairs[:3], pairs[3:6], pairs[6:]
    alt = [rest[3 * i:3 * i + 3] for i in range(n_alt)]
    t = Task(uid, [a for a, _ in demo], [b for _, b in demo], [a for a, _ in test], alt)
    return t, [b for _, b in test]


def test_features_generic_and_finite():
    t, _ = synth_task("(flip_lr x)", "a", 0)
    f = task_features(t.demo_in, t.demo_out)
    assert f.shape == (DIM,) and np.isfinite(f).all()


def test_recognition_learns_separable_mapping():
    rng = np.random.default_rng(0)
    voc = ["x", "flip_lr", "flip_ud", "apply"]
    typ = {"x": "G", "flip_lr": "G", "flip_ud": "G", "apply": "G"}
    X = rng.normal(size=(200, 5))
    C = np.zeros((200, 4))
    C[:, 0] = 1
    C[X[:, 0] > 0, 1] = 1
    C[X[:, 0] <= 0, 2] = 1
    r = Recognizer(voc, typ, 5, hidden=16, seed=0)
    before = r.nll(X, C)
    info = r.fit(X, C, epochs=300, lr=0.02)
    after = r.nll(X, C)
    assert after < before * 0.7, info
    lp_pos = r.predict_logp(np.array([2.0, 0, 0, 0, 0]))
    lp_neg = r.predict_logp(np.array([-2.0, 0, 0, 0, 0]))
    assert lp_pos["flip_lr"] > lp_pos["flip_ud"] and lp_neg["flip_ud"] > lp_neg["flip_lr"]
    r2 = Recognizer.from_dict(r.to_dict())
    assert r2.predict_logp(np.ones(5)) == r.predict_logp(np.ones(5))


def test_dreams_non_degenerate():
    rng = np.random.default_rng(1)
    sets = [[rand_grid(rng, 8, 8) for _ in range(3)] for _ in range(5)]
    g = Grammar(Registry(), dict(dsl.INNATE_LOGW))
    ds = make_dreams(g, sets, 20, seed=0)
    assert len(ds) >= 10
    for e, xs, ys in ds:
        assert not all(x.shape == y.shape and (x == y).all() for x, y in zip(xs, ys))
        assert len({y.tobytes() + bytes(y.shape) for y in ys}) > 1


def test_ranker_fit_and_roundtrip():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 6))
    y = (X[:, 0] > 0).astype(float)
    r = Ranker()
    info = r.fit(X, y, np.arange(100) // 5)
    assert info["trained"] and info["train_acc"] > 0.8
    r2 = Ranker.from_dict(r.to_dict())
    assert np.allclose(r2.score(X), r.score(X))


def test_wake_sleep_cycle_and_checkpoint_roundtrip(tmp_path):
    progs = ["(apply x s_cc4 p_largest a_delete)", "(apply x s_cc4 p_smallest a_delete)",
             "(apply x s_cc4 p_border a_delete)", "(apply x s_cc4 p_rect a_delete)", "(flip_lr x)"]
    L = WakeSleepLearner(Config(budget=20000, n_dreams=30, epochs=50, max_new=2, seed=0))
    for i, p in enumerate(progs):
        t, tout = synth_task(p, f"s{i}", 10 + i)
        rec = L.wake(t)
        assert rec["solved"], p
    assert len(L.memory) == 5
    assert sum(1 for m in L.memory if m["corpus"]) >= 4
    cinfo = L.consolidate()
    assert cinfo["lib_size"] >= 1, cinfo
    sinfo = L.sleep()
    assert sinfo["recog"]["n"] > 0 and sinfo["dreams"]["n"] > 0
    t, tout = synth_task("(apply x s_cc4 p_top a_delete)", "new", 99)
    rec = L.wake(t, learn=False)
    assert rec["solved"]
    path = tmp_path / "ck.pkl.gz"
    L.save(path)
    L2 = WakeSleepLearner.load(path)
    assert [a.to_dict() for a in L2.library.items] == [a.to_dict() for a in L.library.items]
    assert L2.logw == L.logw
    f = task_features(t.demo_in, t.demo_out)
    assert L2.grammar_for(f).logw == L.grammar_for(f).logw
    rec2 = L2.wake(t, learn=False)
    assert rec2["_found_order"] == rec["_found_order"]
    assert rec2["evals"] == rec["evals"]


def _trained_learner(**kw):
    progs = ["(apply x s_cc4 p_largest a_delete)", "(apply x s_cc4 p_smallest a_delete)",
             "(apply x s_cc4 p_border a_delete)", "(apply x s_cc4 p_rect a_delete)"]
    L = WakeSleepLearner(Config(budget=20000, n_dreams=30, epochs=50, max_new=2, seed=0, **kw))
    for i, p in enumerate(progs):
        t, _ = synth_task(p, f"s{i}", 10 + i)
        L.wake(t)
    L.consolidate()
    L.sleep()
    return L


def test_portfolio_wake_splits_budget_and_needed_budget_is_exact():
    L = _trained_learner()
    assert L.has_recognizer()
    t, _ = synth_task("(apply x s_cc4 p_top a_delete)", "new", 99)
    rec = L.wake(t, learn=False, budget=8000)
    assert [p["phase"] for p in rec["phases"]] == ["cond", "uncond"]
    assert [p["budget"] for p in rec["phases"]] == [4000, 4000]
    assert rec["evals"] == sum(p["evals"] for p in rec["phases"]) <= 8000
    assert rec["solved"]
    # first consistent program, in total evaluations, is the earliest over the two phases
    p1, p2 = rec["phases"]
    cands = [x for x in [p1["first"], (p1["evals"] + p2["first"]) if p2["first"] is not None else None] if x]
    assert rec["first_evals"] == min(cands)
    # union: distinct test predictions only
    nb = rec["needed_budget"]
    assert nb is not None and nb % 2 == 0
    # enumeration is deterministic and prefix-consistent: exactly the needed budget suffices, 2 fewer does not
    assert L.wake(t, learn=False, budget=nb)["solved"]
    if nb > 2:
        assert not L.wake(t, learn=False, budget=nb - 2)["solved"]
    # the selection prior is the log of the 50/50 mixture
    assert all(f["lp"] <= 0 for f in rec["found"])


def test_portfolio_off_and_single_phase_without_recognizer():
    L = WakeSleepLearner(Config(budget=3000))
    t, _ = synth_task("(flip_lr x)", "a", 0)
    rec = L.wake(t, learn=False)
    assert [p["phase"] for p in rec["phases"]] == ["uncond"] and rec["phases"][0]["budget"] == 3000
    assert rec["needed_budget"] == rec["first_evals"]
    L2 = _trained_learner(portfolio=False)
    rec2 = L2.wake(t, learn=False, budget=3000)
    assert [p["phase"] for p in rec2["phases"]] == ["cond"]


def test_cdream_control_uses_no_real_experience():
    L = _trained_learner(cdream=True, use_library=False, learn_prior=False)
    assert L.library.items == []
    assert L.base_logw() == dict(dsl.INNATE_LOGW)
    assert L.recog is not None and L.recog.info["n"] == 30          # dreams only, no real solutions
    assert L.ranker.w is None
