"""E11-style isolation of the L2 evaluator (contract v4 4.4, 7.2; D6-72 ruling 1): no query artefact, filter verdict,
critical value or ground truth is reachable from the learner side; a predictor receives only learner-observation-space
inputs; nothing evaluator-side is written to a learner-readable location.

What each test shows:
* predictor inputs are exactly the learner's own VecEnv observations, planned own actions and episode-start flags, in
  fresh read-only arrays (no view into evaluator arrays), and of the learner observation layout;
* the bytes a predictor receives contain no hidden param of the world, no row or canonical string of the true or
  alternative condition programs (byte scan with a positive control);
* predictor inputs do not change when every evaluator-side record (truth, alternatives' bins, verdicts, gate records,
  channels) is replaced: nothing evaluator-side flows into them;
* the learner snapshot is unchanged by scoring (nothing is stored into the learner);
* the learner jail's read set (iso.fs.CLIENT_FILES) and learner-side packages hold no route to the evaluator code;
* evaluator outputs are 0700/0600 and refused inside learner roots; a full evaluation run (queries, scoring, private
  outputs) opens, lists or writes nothing under the learner roots (FileAudit).
"""
import ast
import dataclasses
import json
import os
import stat
from pathlib import Path

import numpy as np
import pytest

from crucible6 import gen, law
from crucible6.env.pool import WorldPool
from crucible6.env.vecenv import VecEnv
from crucible6.evalx.l2 import evaluate as EV
from crucible6.evalx.l2 import predictors as PR
from crucible6.evalx.l2 import queries as Q
from crucible6.evalx.l2 import rollout as RO
from crucible6.evalx.l2 import scoring as S
from crucible6.evalx.l2.isolation import IsolationError, LearnerQueryBatch, obs_layout, private_dir, write_private
from crucible6.evalx.science.audit import FileAudit
from crucible6.gen import identify
from crucible6.gen.families4 import dev_seeds, family_config
from crucible6.iso import leak

SRC = Path(__file__).resolve().parents[1] / "src"
FAST_SOURCES = Q.Sources(T_random=20, T_lab=20, lab_preheats=(8,), lab_ramps=("alt",))
FAST_QUOTA = Q.ForkQuota(random_near_gate=2, random_random=2, lab_near_gate=3, lab_random=1)


@pytest.fixture(scope="module")
def world():
    cfg = family_config("M4-thermal")
    seed = dev_seeds("M4-thermal", 1, tag="l2-n-test/v1")[0]
    p = gen.generate(cfg, seed)
    return cfg, p, gen.initial_state(cfg, p, seed), seed


class Recorder:
    name = "recorder"

    def __init__(self):
        self.batches = []

    def covers(self, cells):
        return True

    def predict(self, batch):
        self.batches.append(batch)
        return np.full((batch.B,) + batch.grid.shape[2:] + (4,), 0.25, np.float32)


def _record(cfg, wq, batch_size=16):
    rec = Recorder()
    S.score_world(cfg, wq, {"rec": rec}, batch_size=batch_size)
    return rec.batches


@pytest.fixture(scope="module")
def wq(world):
    cfg, p, s0, _ = world
    return Q.world_queries(cfg, p, s0, "iso0", select_seed=3, quota=FAST_QUOTA, sources=FAST_SOURCES)


def test_predictor_inputs_are_the_learners_own_observations(world, wq):
    cfg, p, s0, seed = world
    batches = _record(cfg, wq)
    gshape, vshape, n_act = obs_layout(cfg)
    prefixes = {}
    for o in wq.obs:
        for t in range(o["grid"].shape[0]):
            prefixes.setdefault(o["grid"][:t + 1].tobytes(), o["vec"][:t + 1].tobytes())
    n = 0
    for b in batches:
        assert type(b) is LearnerQueryBatch
        assert [f.name for f in dataclasses.fields(b)] == list(LearnerQueryBatch.FIELDS)
        for name, dt in (("grid", np.float32), ("vec", np.float32), ("first", np.bool_), ("plan", np.int32)):
            a = getattr(b, name)
            assert type(a) is np.ndarray and a.dtype == dt and a.base is None and not a.flags.writeable
        T, B, A = b.first.shape
        assert b.grid.shape == (T, B, A) + gshape and b.vec.shape == (T, B, A) + vshape
        assert b.plan.shape == (B, A, b.h) and 0 <= b.plan.min() and b.plan.max() < n_act
        for k in range(B):
            L = int(np.nonzero(b.first[:, k, 0])[0][0])
            assert b.first[L, k].all() and b.first[:, k].sum() == A and (b.grid[:L, k] == 0).all()
            g = np.ascontiguousarray(b.grid[L:, k]).tobytes()
            assert prefixes.get(g) == np.ascontiguousarray(b.vec[L:, k]).tobytes()      # a trajectory prefix
            n += 1
    assert n >= wq.n_queries
    # the trajectories' observations are what VecEnv(backend="ref") gives the learner, tick by tick
    pool = WorldPool(cfg, [seed], [p], [s0], [{}])
    env = VecEnv(cfg, backend="ref", n_worlds=1, pool=pool, order="sequential")
    import jax
    obs = env.reset(jax.random.PRNGKey(0))
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    rng = np.random.default_rng(1)
    for t in range(6):
        mine = RO.learner_obs(cfg, p, s)
        assert np.array_equal(np.asarray(obs["grid"])[0], mine["grid"]) and np.array_equal(np.asarray(obs["vec"])[0],
                                                                                          mine["vec"])
        a = rng.integers(0, n_act, cfg.n_agents).astype(np.int32)
        obs, *_ = env.step(a[None])
        s = RO.step(cfg, p, s, a, RO.silence(cfg))[0]


def _hidden_patterns(cfg, p, r):
    pats = leak.param_patterns([p], cfg)
    K = cfg.chemistry.n_species
    for i, alt in enumerate(identify.alternatives(cfg, p, r, cfg.m4.ident_k)):
        pa = identify.with_program(p, r, alt)
        pats += [(f"alt{i}/{n}", b) for n, b in leak.param_patterns([{"rx_cond": pa["rx_cond"]}], None)]
        pats.append((f"alt{i}:exact", law.canonical(alt, K, "exact").encode()))
        pats.append((f"alt{i}:row", np.asarray(alt, np.int32).tobytes()))
    return [(n, b) for n, b in pats if leak.informative(b)]


def test_no_hidden_bytes_reach_a_predictor(world, wq):
    cfg, p, s0, _ = world
    pats = _hidden_patterns(cfg, p, wq.target)
    assert any(n.startswith("alt") for n, _ in pats) and any("rx_cond" in n for n, _ in pats)
    batches = _record(cfg, wq)
    data = b"".join(getattr(b, f).tobytes() for b in batches for f in ("grid", "vec", "first", "plan"))
    assert leak.scan_bytes(data, pats) == []
    name, pat = pats[0]
    assert leak.scan_bytes(data[:1000] + pat + data[1000:2000], pats) == [name]          # positive control


def test_predictor_inputs_do_not_depend_on_evaluator_records(world, wq):
    cfg, p, s0, _ = world
    base = _record(cfg, wq)
    rng = np.random.default_rng(0)
    other = dataclasses.replace(
        wq, truth=rng.integers(0, 4, wq.truth.shape).astype(np.int8),
        alt=rng.integers(0, 4, wq.alt.shape).astype(np.int8),
        discriminating=~wq.discriminating, channels=list(range(len(wq.channels))), n_alt=0,
        forks=[dataclasses.replace(f, near=not f.near, rel=9.0, critical=1.5, value=-1, field=0, cond=1 - f.cond,
                                   primed=not f.primed, kind="x") for f in wq.forks])
    again = _record(cfg, other)
    assert len(base) == len(again)
    for a, b in zip(base, again):
        for f in ("grid", "vec", "first", "plan"):
            assert getattr(a, f).tobytes() == getattr(b, f).tobytes()
        assert a.h == b.h


def test_scoring_stores_nothing_into_the_learner(world, wq):
    import jax
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg, p, s0, _ = world
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=16, conv_channels=4, vec_hidden=16),
                    predictive=True)
    ls = PL.init()
    before = [np.asarray(x).copy() for x in jax.tree_util.tree_leaves(ls)]
    small = dataclasses.replace(wq, forks=wq.forks[:2], truth=wq.truth[:2], alt=wq.alt[:2],
                                discriminating=wq.discriminating[:2])
    S.score_world(cfg, small, {"learner": PR.LearnerPredictor(PL, ls)}, batch_size=8)
    after = jax.tree_util.tree_leaves(ls)
    assert len(before) == len(after) and all(np.array_equal(x, np.asarray(y)) for x, y in zip(before, after))


def _imports(path: Path, top_level: bool = False) -> set:
    tree = ast.parse(path.read_text())
    out = set()
    for node in (tree.body if top_level else ast.walk(tree)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:                                         # relative: resolve against the file's package
                pkg = list(path.relative_to(SRC).with_suffix("").parts[:-1])
                pkg = pkg[:len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                mod = ".".join(pkg + ([mod] if mod else []))
            out.add(mod)
            out |= {f"{mod}.{a.name}" for a in node.names}
    return out


def test_learner_side_has_no_route_to_the_evaluator():
    from crucible6.iso import fs
    assert all(not f.startswith("crucible6/") for f in fs.CLIENT_FILES)            # jail read set: client only
    learner_side = [SRC / "crucible6_client", SRC / "crucible6" / "learn", SRC / "crucible6" / "env"]
    for root in learner_side:
        for f in root.rglob("*.py"):
            bad = [m for m in _imports(f) if m.startswith("crucible6.evalx")]
            assert not bad, (str(f.relative_to(SRC)), bad)
    # and the evaluator imports no learner package at module level (learners reach it only through the predictor
    # adapters and the jailed role's bundle)
    for f in (SRC / "crucible6" / "evalx" / "l2").glob("*.py"):
        top = {m for m in _imports(f, top_level=True) if m.startswith("crucible6.learn")}
        assert not top, (f.name, top)


def test_evaluator_outputs_are_private_and_never_in_learner_roots(tmp_path):
    learner = tmp_path / "learner"
    learner.mkdir()
    with pytest.raises(IsolationError):
        write_private(learner / "queries.json", b"{}", learner_roots=[learner])
    with pytest.raises(IsolationError):
        private_dir(learner / "sub", learner_roots=[learner])
    link = tmp_path / "eval_link"
    link.symlink_to(learner)                                            # a symlink into a learner root is refused too
    with pytest.raises(IsolationError):
        write_private(link / "x.json", b"{}", learner_roots=[learner])
    out = write_private(tmp_path / "eval" / "res" / "queries.json", b"{}", learner_roots=[learner])
    assert stat.S_IMODE(out.stat().st_mode) == 0o600 and stat.S_IMODE(out.parent.stat().st_mode) == 0o700
    assert list(learner.iterdir()) == []


def test_an_evaluation_run_touches_no_learner_path(world, tmp_path):
    from crucible6.learn import PopLearner, PopulationSpec, PPOHParams
    cfg, p, s0, _ = world
    learner_root = tmp_path / "learner"
    learner_root.mkdir()
    PL = PopLearner(cfg, PopulationSpec("independent"), 0, hp=PPOHParams(hidden=16, conv_channels=4, vec_hidden=16),
                    predictive=True)
    ckpt = learner_root / "snapshot.msgpack"
    ckpt.write_bytes(PL.save(PL.init()))
    ls = PL.load(ckpt.read_bytes())                    # the evaluator loads the frozen snapshot BEFORE the window
    preds = {"learner": PR.LearnerPredictor(PL, ls), "uniform": PR.UniformPredictor(),
             "persistence": PR.PersistencePredictor()}
    audit = FileAudit()
    with audit:
        res = EV.evaluate_P(cfg, [p], [s0], ["iso-w0"], preds, select_seed=5, quota=FAST_QUOTA,
                            sources=FAST_SOURCES, batch_size=32)
        write_private(tmp_path / "eval" / "l2_records.json", json.dumps(res["records"]).encode(),
                      learner_roots=[learner_root])
    assert audit.under([learner_root]) == []
    assert any(r["event"] == "open" for r in audit.rows)                 # the audit saw the evaluator's own write
    assert sorted(os.listdir(learner_root)) == ["snapshot.msgpack"]
    assert res["summary"]["n_queries"] > 0


def test_store_baselines_refuse_sealed_worlds(world):
    from crucible6.evalx.l2 import store as ST
    cfg, p, s0, seed = world
    b = ST.StoreBuilder(cfg, "train", [seed], "unit test")
    tr = RO.random_trajectory(cfg, p, s0, 1, 6)
    b.add_episode(tr.obs["grid"], tr.actions, 0)
    knn = PR.KNNPredictor(b.build(), cfg)
    with pytest.raises(ValueError):                    # the store's world is one of the "sealed" worlds: refused
        EV.evaluate_P(cfg, [p], [s0], ["w"], {"knn": knn}, select_seed=1, sealed_seeds=[seed])
