"""WS-DX: learner isolation of the discovery engine (WORKSTREAMS_D section 0; directive Part III sections 3 and 9):
verification never updates a learner or feeds anything back to it; a policy receives only the learner observation;
no learner module imports the discovery package; evaluator outputs refuse learner-readable directories."""
import hashlib
from pathlib import Path

import jax
import numpy as np
import pytest
from flax import serialization

from crucible6 import gen, schema
from crucible6.config import WorldConfig
from crucible6.discovery import mechanism_fingerprint as MF
from crucible6.discovery import levels as LV
from crucible6.discovery import verifier as VF
from crucible6.discovery import worlds as WD
from crucible6.env import ladder

SRC = Path(__file__).resolve().parents[1] / "src" / "crucible6"
FAST = dict(LV.VERIFIER, bootstrap_resamples=200, oe_ticks=32, oe_min_compared=20, intervention_min_forks=2)


def test_no_learner_module_imports_the_discovery_package():
    bad = []
    for pkg in ("learn", "learners", "env"):
        for f in (SRC / pkg).rglob("*.py") if (SRC / pkg).exists() else []:
            txt = f.read_text()
            if "crucible6.discovery" in txt or "from ..discovery" in txt or "from .discovery" in txt:
                bad.append(str(f))
    assert not bad, bad


def test_discovery_modules_never_import_a_learner_training_path():
    for f in (SRC / "discovery").glob("*.py"):
        txt = f.read_text()
        for needle in ("make_pop_train", "train_python", "FusedTrainer", "learner.update", "update_pure",
                       "update_ex", ".observe(transition"):
            assert needle not in txt, (f.name, needle)


class Spy:
    """Wraps a functional policy: records what it receives; any update entry point raises."""

    def __init__(self, base):
        self.base = base
        self.seen = []

    def initial_hidden(self, n):
        return self.base.initial_hidden(n)

    def policy_step(self, params, hidden, obs, first, key):
        self.seen.append({k: tuple(v.shape) for k, v in obs.items()})
        return self.base.policy_step(params, hidden, obs, first, key)

    def __getattr__(self, name):
        if name in ("update", "update_pure", "update_ex", "observe", "save", "store_extra"):
            raise AssertionError(f"the verifier called {name} on a learner")
        return getattr(self.base, name)


@pytest.fixture(scope="module")
def tiny():
    cfg = WorldConfig()
    P, S = [], []
    for seed in range(4_300_000, 4_300_300):
        p = gen.generate(cfg, seed)
        s = gen.initial_state(cfg, p, seed)
        if ladder.matches(1, cfg, p, s):
            P.append(p)
            S.append(s)
        if len(P) == 3:
            break
    return cfg, WD.from_worlds(cfg, P, S, "iso")


def test_verification_never_updates_or_feeds_back_to_the_learner(tiny, tmp_path):
    from crucible6.learn import PPOHParams, PPORNN
    cfg, ws = tiny
    net = PPORNN(cfg, 7, hp=PPOHParams(conv_channels=16))
    ls = net.init()
    blob = net.save(ls)
    h0 = hashlib.sha256(blob).hexdigest()
    params = net.load(blob)["params"]
    leaves0 = [np.array(x) for x in jax.tree_util.tree_leaves(params)]
    spy = Spy(net)
    arm = VF.Arm("cand", spy, {0: params, 1: params}, tag="spy", checkpoint_bytes={0: blob, 1: blob},
                 checkpoint_sha256={0: h0, 1: h0})
    res = VF.Verifier(cfg, ws, out_dir=tmp_path / "eval", T=48, proto=FAST).verify_behavioural(
        VF.BehaviouralClaim("iso", "ppo", MF.action_effect("MOVE", "position"), arm, arm))
    # nothing changed on the learner side
    assert hashlib.sha256(blob).hexdigest() == h0
    assert all(np.array_equal(a, np.array(b)) for a, b in zip(leaves0, jax.tree_util.tree_leaves(params)))
    assert res["isolation"]["checkpoints_unchanged"] and res["isolation"]["update_calls"] == 0
    # the policy saw only the learner observation layout (flat actors x grid / vec)
    shp = schema.obs_shapes(cfg)
    assert spy.seen and all(set(s) == {"grid", "vec"} for s in spy.seen)
    assert all(s["grid"][1:] == tuple(shp["grid"]) and s["vec"][1:] == tuple(shp["vec"]) for s in spy.seen)
    # the verdict lives only in the evaluator's private directory, mode 0600
    out = tmp_path / "eval" / "iso.json"
    assert out.exists() and (out.stat().st_mode & 0o777) == 0o600


def test_a_changed_checkpoint_invalidates_the_verdict(tiny):
    from crucible6.learn import RandomPolicy
    cfg, ws = tiny
    blob = b"checkpoint"

    class Mutating(Spy):
        def policy_step(self, params, hidden, obs, first, key):
            return self.base.policy_step(params, hidden, obs, first, key)

    arm = VF.Arm("cand", Mutating(RandomPolicy(cfg, 0)), {0: {}, 1: {}}, tag="mut",
                 checkpoint_bytes={0: blob, 1: blob}, checkpoint_sha256={0: "not the hash", 1: "not the hash"})
    res = VF.Verifier(cfg, ws, T=32, proto=FAST).verify_behavioural(
        VF.BehaviouralClaim("inv", "x", MF.action_effect("MOVE", "position"), arm, arm))
    assert res["verdict"] == "INVALID"


def test_evaluator_outputs_refuse_learner_readable_roots(tiny, tmp_path):
    from crucible6.evalx.l2.isolation import IsolationError
    cfg, ws = tiny
    run = tmp_path / "learner_run"
    run.mkdir()
    with pytest.raises(IsolationError):
        VF.Verifier(cfg, ws, out_dir=run / "verify", learner_roots=[run])


def test_world_sets_are_never_learner_inputs(tiny):
    """The engine builds observations with env.observe over PUBLIC params; hidden params never reach a policy."""
    from crucible6.env.public import WITHHELD
    import inspect
    from crucible6.discovery import rollout
    src = inspect.getsource(rollout)
    assert "public_params(pp)" in src and "policy.policy_step(policy_params, hidden, fo, first, k)" in src
    assert "layout.split" in inspect.getsource(rollout.run_object_episode)
    assert "rx_delta_e" in WITHHELD and "species_mu" in WITHHELD
