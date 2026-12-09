"""Mode B universe: learner isolation (contract v5 sections 1, 2.4; docs/UNIVERSE_MODE_B.md section 9). Only the v5
observation fields (packed), episode-start flags, an opaque acting seed, the declared reward and the done / active
masks reach the minds. Software evidence only."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from crucible6 import gen, schema
from crucible6.env.experience import LearnerPathViolation, check_learner_batch
from crucible6.env.public import WITHHELD
from crucible6.kernel.store import RunStore
from crucible6.universe import Universe, make_step, world_observation
from crucible6.universe import population as population_module
from crucible6.universe.runner import MAIN

from universe_helpers import tiny_cfg, tiny_spec

FORBIDDEN = ("crucible6.gen", "crucible6.ref", "crucible6.jaxb", "crucible6.kernel", "crucible6.artifacts",
             "crucible6.evalx", "crucible6.discovery", "crucible6.telemetry", "crucible6.iso",
             "crucible6.env.observe", "crucible6.env.public", "crucible6.env.vecenv", "crucible6.env.pool",
             "crucible6.env.signals", "crucible6.env.intervention", "crucible6.universe.runner",
             "crucible6.universe.branch", "crucible6.universe.telemetry", "crucible6.universe.spec",
             "crucible6.universe.accounting", "crucible6.gen.disc")


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text())
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:                                         # relative to crucible6.universe
                base = ["crucible6", "universe"][: max(0, 2 - (node.level - 1))]
                mod = ".".join(base + ([mod] if mod else []))
            out.append(mod)
            out += [f"{mod}.{a.name}" for a in node.names]
    return out


def test_population_imports_no_world_or_evaluator_module():
    imps = _imports(Path(population_module.__file__))
    bad = [m for m in imps if any(m == f or m.startswith(f + ".") for f in FORBIDDEN)]
    assert not bad, bad
    assert "crucible6.learn.pop" in imps and "crucible6.env.observation" in imps


def test_minds_receive_only_v5_inputs(tmp_path):
    u = Universe.create(tmp_path / "spy", tiny_spec())
    cfg = u.cfg
    A = cfg.n_agents
    shapes = schema.obs_shapes(cfg)
    seen = {"act": [], "observe": []}
    act0, obs0 = u.pop.act, u.pop.observe

    def act(*args, **kw):
        seen["act"].append((args, kw))
        return act0(*args, **kw)

    def observe(*args, **kw):
        seen["observe"].append((args, kw))
        return obs0(*args, **kw)
    u.pop.act, u.pop.observe = act, observe
    u.run(64)
    u.close()
    assert len(seen["act"]) == len(seen["observe"]) == 64
    for args, kw in seen["act"]:
        assert not kw and len(args) == 3
        obs, first, seed = args
        assert isinstance(obs, dict) and set(obs) == {"grid", "vec"}
        assert obs["grid"].dtype == np.float32 and obs["grid"].shape == (A,) + tuple(shapes["grid"])
        assert obs["vec"].dtype == np.float32 and obs["vec"].shape == (A,) + tuple(shapes["vec"])
        assert np.asarray(first).dtype == bool and np.shape(first) == (A,)
        assert isinstance(seed, int)
    for args, kw in seen["observe"]:
        assert not kw and len(args) == 5
        reward, done, valid, obs_next, first_next = args
        assert reward.dtype == np.float32 and reward.shape == (A,)
        assert done.dtype == bool and valid.dtype == bool and first_next.dtype == bool
        assert set(obs_next) == {"grid", "vec"}


def test_hidden_params_do_not_reach_observations(tmp_path):
    """Canary test: replacing every withheld param that the observation may not depend on (laws, seeds, sources,
    layout masks) by random values leaves every slot's observation bit-identical along the main line. Kept: the
    solidity route (species_mass) and the profile species mask (only its effect reaches the observation, v3 4.1);
    reaction params matter only to an assay body, which the default profile does not have."""
    u = Universe.create(tmp_path / "canary", tiny_spec())
    u.run(64)
    u.close()
    with RunStore(tmp_path / "canary" / "store", MAIN) as st:
        cfg, params = st.cfg, st.params
        s = st.load(st.checkpoints()[0]["state_sha"])
        acts = st.actions(0, 64)
    keep = {"species_mass", "profile_species_mask", "agent_profile"}
    r = np.random.default_rng(7)
    canary = {}
    for k, v in params.items():
        v = np.asarray(v)
        if k in WITHHELD and k not in keep and v.dtype.kind in "iu" and v.size:
            canary[k] = r.integers(0, 50, v.shape).astype(v.dtype)
        else:
            canary[k] = v
    assert sum(not np.array_equal(canary[k], np.asarray(params[k])) for k in params) >= 10
    step = make_step(cfg, "ref")
    for t in range(64):
        a = world_observation(cfg, params, s)
        b = world_observation(cfg, canary, s)
        assert np.array_equal(a["grid"], b["grid"]) and np.array_equal(a["vec"], b["vec"])
        s, _ = step(cfg, params, s, acts[t])


def test_learner_batches_carry_only_the_allowed_keys(tmp_path):
    u = Universe.create(tmp_path / "batch", tiny_spec())
    captured = []
    import crucible6.universe.population as P
    orig = P.check_learner_batch

    def spy(batch):
        captured.append(sorted(batch))
        return orig(batch)
    P.check_learner_batch = spy
    try:
        u.run(32)
    finally:
        P.check_learner_batch = orig
        u.close()
    assert captured and all(k == captured[0] for k in captured)
    assert set(captured[0]) == {"grid", "vec", "first", "action", "utter", "logp", "value", "reward", "done",
                                "valid", "init_hidden", "last_value"}
    with pytest.raises(LearnerPathViolation):
        check_learner_batch({"grid": 0, "born": 0})


def test_observation_matches_vecenv(tmp_path):
    """The universe computes observations with the same world-side functions as the reference VecEnv v3."""
    from crucible6.env.vecenv import VecEnv
    from crucible6.env.pool import WorldPool
    cfg = tiny_cfg()
    params, state0, _, _ = gen.generate_admitted(cfg, 3)
    pool = WorldPool(cfg, [3], [params], [state0], [{}])
    E = VecEnv(cfg, backend="ref", n_worlds=1, pool=pool, order="sequential")
    o = E.reset(None)
    w = world_observation(cfg, params, state0)
    assert np.array_equal(o["grid"][0], w["grid"]) and np.array_equal(o["vec"][0], w["vec"])
