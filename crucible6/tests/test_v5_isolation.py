"""Contract v5 sections 2 and 4: observation isolation.

1. Data-flow audit: the traced jaxpr of the world-side observation function (exactly VecEnv's obs_of: observe on
   env.public.public_params plus the world-side solidity / v3 sensing) is walked backwards from its outputs; the set
   of params and state fields the learner input can depend on must be within the declared physical sensing routes.
   The world seed, the laws, programs (rx_cond), ledgers, tick and age never appear. Positive controls show the
   audit is not vacuous: species_mass (solidity, EL-C1) does appear, and the reaction table appears only for a body
   with the declared assay instrument (contract v3 4.3).
2. Adversarial indistinguishability: two worlds with the same physical state whose hidden params (every WITHHELD key
   except the solidity route, the world seed included) are replaced by random canaries give bit-identical v5
   observations, so no learner can recover them from its input.
3. Learner path: a spy learner driven by the unchanged FusedTrainer receives only packed {"grid", "vec"}
   observations, and its training batch only LEARNER_BATCH_KEYS (no VecEnv info key).
4. Static: crucible6.learners imports no world-side, evaluator or sealed-data module.
"""
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from crucible6 import schema
from crucible6.config import M2Config, M3Config, M4Config, SensorProfile, WorldConfig
from crucible6.env.experience import EVALUATOR_INFO_KEYS, LEARNER_BATCH_KEYS, check_learner_batch, LearnerPathViolation
from crucible6.env.handbuilt import blank_params, blank_state
from crucible6.env.observation import ObservationLayout, observe_v5
from crucible6.env.observe import STATE_KEYS_READ, STATE_KEYS_READ_V2, STATE_KEYS_READ_V3, STATE_KEYS_READ_V4
from crucible6.env.public import WITHHELD, cell_solid, public_params, sensing_v3_jax

CALL_PRIMS = {"pjit", "jit", "closed_call", "core_call", "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr",
              "remat", "checkpoint"}


def _deps(jaxpr):
    """Per output var: the set of input-var indices it can depend on. Calls are analysed recursively; every other
    primitive (including loops and conditionals) is treated conservatively (each output depends on every input), so
    'not in the set' is a sound proof of independence."""
    env = {v: {i} for i, v in enumerate(jaxpr.invars)}
    for v in jaxpr.constvars:
        env[v] = set()

    def get(a):
        return set() if type(a).__name__ == "Literal" else env.get(a, set())

    for eqn in jaxpr.eqns:
        ins = [get(a) for a in eqn.invars]
        sub = None
        if eqn.primitive.name in CALL_PRIMS:
            sub = eqn.params.get("jaxpr", eqn.params.get("call_jaxpr"))
        inner = getattr(sub, "jaxpr", sub)
        if inner is not None and len(inner.invars) == len(ins):
            outs = [set().union(*(ins[j] for j in d)) for d in _deps(inner)]
        else:
            u = set().union(*ins) if ins else set()
            outs = [u] * len(eqn.outvars)
        for v, d in zip(eqn.outvars, outs):
            env[v] = d
    return [get(v) for v in jaxpr.outvars]


def _obs_fn(cfg):
    """VecEnv's per-world observation (env.vecenv make_functional / make_functional_v3 obs_of), one world."""
    if getattr(cfg, "m3", None) is None:
        return lambda p, s: observe_from(cfg, p, s, None)
    return lambda p, s: observe_from(cfg, p, s, sensing_v3_jax(cfg, p, s))


def observe_from(cfg, p, s, sensing):
    from crucible6.env.observe import observe
    if sensing is None:
        return observe(jnp, cfg, public_params(p), s, solid=cell_solid(jnp, cfg, p, s))
    return observe(jnp, cfg, public_params(p), s, sensing=sensing)


def dependencies(cfg):
    p, s = blank_params(cfg), blank_state(cfg)
    closed = jax.make_jaxpr(_obs_fn(cfg))(p, s)
    names = [("params", k) for k in sorted(p)] + [("state", k) for k in sorted(s)]   # dict leaves: sorted keys
    assert len(names) == len(closed.jaxpr.invars)
    used = set().union(*_deps(closed.jaxpr))
    dep_p = {names[i][1] for i in used if names[i][0] == "params"}
    dep_s = {names[i][1] for i in used if names[i][0] == "state"}
    return dep_p, dep_s


ASSAY_CFG = WorldConfig(height=10, width=10, m2=M2Config(), m3=M3Config(
    profiles=(SensorProfile(), SensorProfile(assay=True)), agent_profile=(0, 1, 0, 1)))
CASES = {
    "v1": (WorldConfig(height=10, width=10), {"species_mass"}, set(STATE_KEYS_READ)),
    "v2": (WorldConfig(height=10, width=10, m2=M2Config()), {"species_mass"},
           set(STATE_KEYS_READ + STATE_KEYS_READ_V2)),
    "v3": (WorldConfig(height=10, width=10, m2=M2Config(), m3=M3Config()),
           {"species_mass", "profile_species_mask", "agent_profile"},
           set(STATE_KEYS_READ + STATE_KEYS_READ_V2 + STATE_KEYS_READ_V3)),
    "v4": (WorldConfig(height=10, width=10, m2=M2Config(), m3=M3Config(), m4=M4Config()),
           {"species_mass", "profile_species_mask", "agent_profile"},
           set(STATE_KEYS_READ + STATE_KEYS_READ_V2 + STATE_KEYS_READ_V3 + STATE_KEYS_READ_V4)),
    "v3_assay": (ASSAY_CFG, {"species_mass", "profile_species_mask", "agent_profile", "rx_reactants", "rx_catalyst",
                             "rx_delta_e"}, set(STATE_KEYS_READ + STATE_KEYS_READ_V2 + STATE_KEYS_READ_V3)),
}
NEVER_PARAMS = {"seed", "species_comp", "species_mu", "species_cond", "species_mobility", "rx_products",
                "rx_activation", "terrain_cond", "src_period", "src_phase", "sun", "src_species", "src_y", "src_x",
                "rx_cond", "rx_ex_drop", "species_bond_aff", "species_excit", "species_inhib", "species_econd",
                "species_excitability", "vm_material"}
NEVER_STATE = {"tick", "agent_age", "ledger_energy_in", "ledger_energy_out", "ledger_atoms_in", "ledger_atoms_out",
               "agent_respawn", "agent_speech"}


@pytest.mark.parametrize("case", sorted(CASES))
def test_learner_input_depends_only_on_declared_sensing_routes(case):
    cfg, allowed_p, allowed_s = CASES[case]
    dep_p, dep_s = dependencies(cfg)
    assert dep_p <= allowed_p, f"observation depends on params {sorted(dep_p - allowed_p)}"
    assert dep_s <= allowed_s, f"observation depends on state fields {sorted(dep_s - allowed_s)}"
    assert not dep_p & NEVER_PARAMS and not dep_s & NEVER_STATE
    # positive controls (the audit sees real dependencies)
    assert "species_mass" in dep_p and {"cell_matter", "agent_energy", "agent_last_action"} <= dep_s
    if case == "v3_assay":
        assert {"rx_reactants", "rx_delta_e"} <= dep_p                 # the declared instrument reads the law table
    else:
        assert not any(k.startswith("rx_") for k in dep_p)


def _canary_params(cfg, params, seed):
    """Every WITHHELD key except the solidity route (species_mass) replaced by random values of the same dtype and
    shape; the world seed included."""
    r = np.random.default_rng(seed)
    out = dict(params)
    for k, v in params.items():
        if k in WITHHELD and k != "species_mass":
            v = np.asarray(v)
            if np.issubdtype(v.dtype, np.integer):
                info = np.iinfo(v.dtype)
                out[k] = r.integers(max(info.min, -2**30), min(info.max, 2**30), size=v.shape).astype(v.dtype)
            else:
                out[k] = r.standard_normal(v.shape).astype(v.dtype)
    return out


@pytest.fixture(scope="module")
def tiny_pool():
    from crucible6.env.pool import WorldPool
    cfg = WorldConfig(height=12, width=12, n_agents=3, n_sources=3, horizon=10)
    return cfg, WorldPool.build(cfg, [11, 12, 13], workers=1)


def test_hidden_params_and_world_seed_are_indistinguishable_to_the_learner(tiny_pool):
    cfg, pool = tiny_pool
    L = ObservationLayout(cfg)
    for b in range(len(pool)):
        p, s = pool.params[b], pool.states[b]
        ref = observe_v5(np, cfg, p, s)
        for c in range(3):
            q = _canary_params(cfg, p, 1000 * b + c)
            assert int(q["seed"]) != int(p["seed"]) and not np.array_equal(q["rx_activation"], p["rx_activation"])
            got = observe_v5(np, cfg, q, s)
            for a, bb in zip(jax.tree_util.tree_leaves(ref), jax.tree_util.tree_leaves(got)):
                assert np.array_equal(a, bb)
        packed = L.merge(ref)
        assert set(packed) == {"grid", "vec"}
    with pytest.raises(ValueError):                    # observe itself refuses unfiltered params (env.public guard)
        from crucible6.env.observe import observe
        observe(np, cfg, pool.params[0], pool.states[0])


def test_fused_learner_path_receives_only_observations_and_allowed_batch_keys(tiny_pool):
    from crucible6.env import VecEnv
    from crucible6.learn import PPOHParams, PPORNN
    from crucible6.learn.train import FusedTrainer
    cfg, pool = tiny_pool
    fe = VecEnv(cfg, "jax", n_worlds=2, mode="viability", pool=pool, horizon=10).functional()
    seen = {"step": [], "value": [], "batch": []}

    class Spy(PPORNN):
        def policy_step(self, params, hidden, obs, first, key):
            seen["step"].append({k: tuple(v.shape) for k, v in obs.items()})
            return super().policy_step(params, hidden, obs, first, key)

        def policy_value(self, params, hidden, obs, first):
            seen["value"].append({k: tuple(v.shape) for k, v in obs.items()})
            return super().policy_value(params, hidden, obs, first)

        def update_ex(self, params, opt_state, extra, batch, rng, axis_name=None):
            seen["batch"].append(sorted(batch))
            return super().update_ex(params, opt_state, extra, batch, rng, axis_name=axis_name)

    hp = PPOHParams(n_steps=4, n_minibatches=2, update_epochs=1, hidden=16, conv_channels=4, vec_hidden=8)
    L = Spy(cfg, 0, hp=hp)
    FusedTrainer(fe, L, chunk=1).run(L.init(), 1, jax.random.PRNGKey(0), jax.random.PRNGKey(1))
    N = fe.n_worlds * fe.n_agents
    shapes = schema.obs_shapes(cfg)
    want = {"grid": (N,) + shapes["grid"], "vec": (N,) + shapes["vec"]}
    assert seen["step"] and all(o == want for o in seen["step"] + seen["value"])
    assert seen["batch"]
    for keys in seen["batch"]:
        check_learner_batch(dict.fromkeys(keys))
        assert not set(keys) & EVALUATOR_INFO_KEYS
    with pytest.raises(LearnerPathViolation):
        check_learner_batch({"grid": 0, "ep_return": 0})
    assert not LEARNER_BATCH_KEYS & EVALUATOR_INFO_KEYS


FORBIDDEN_IMPORT = re.compile(r"^\s*(from|import)\s+[\w. ,]*\b(intervention|evalx|iso|gen|jaxb|ref|pool|ladder|"
                              r"public|kernel|formal|l1a2_sealed|sealed)\b", re.M)


def test_learners_package_imports_no_world_side_or_evaluator_module():
    root = Path(__file__).resolve().parents[1] / "src" / "crucible6" / "learners"
    files = sorted(root.glob("*.py"))
    assert files
    for f in files:
        hits = FORBIDDEN_IMPORT.findall(f.read_text())
        assert not hits, f"{f.name} imports {hits}"
