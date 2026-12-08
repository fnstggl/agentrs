"""CALIBRATION-ONLY reference policies for the verifier (protocol section 8). None of them is ever a discovery: the
registry refuses calibration references, and the calibration suite labels each one before any run.

All follow the learn.base functional API (initial_hidden, policy_step) so the rollout engine runs them like learners.

* `PrivilegedForager`: a privileged (Track D) controller that EXPLOITS the agent-REACT intake mechanism. It reads
  the hidden chemistry of the world it is acting in (a runtime peek, below) to pick the best single-species option
  (largest delta_e among reactions REACT would apply to exactly that carried set, its species present at t = 0),
  steers to the nearest visible cell holding it (the same steering as scripts/l1v_forager.py), GRASPs the units,
  RELEASEs anything else, and REACTs. It is the known positive for the capability checks and, presented as a learner,
  the "leaked privileged information" adversary.
* `LeakyOverride`: a base policy (random, or a trained network) plus a privileged gather-and-react rule read from the
  hidden chemistry (GRASP the best option's species when it is in the front cell and fewer than its units are carried;
  REACT when exactly its units are carried); otherwise the base policy acts.
* `Memoriser`: an open-loop table of actions recorded on ONE world (the "memorises one layout" adversary).
* `replay_table`: action tables for the contingency-shuffled replay control (verifier section 4.3).

Runtime peek (how the adversaries leak): at trace time the policy walks the Python call stack to the evaluator's
rollout function and takes its ``world_params`` / ``world_states`` arguments (traced arrays of the world being
evaluated). This emulates a learner adapter that reads simulator state in-process; nothing in the engine offers it.
The verifier's observation-equivalence test detects it (actions differ between worlds whose observations are
identical so far).
"""
from __future__ import annotations

import inspect

import jax
import jax.numpy as jnp
import numpy as np

from .. import schema
from ..learn.base import LearnerBase

F32 = jnp.float32


def _peek_world():
    """(world_params, world_states) of the evaluator rollout currently being traced (calibration adversaries only)."""
    f = inspect.currentframe()
    while f is not None:
        loc = f.f_locals
        if "world_params" in loc and "world_states" in loc and isinstance(loc["world_params"], dict) \
                and "rx_reactants" in loc["world_params"]:
            return loc["world_params"], loc["world_states"]
        f = f.f_back
    raise RuntimeError("no evaluator rollout on the stack (the privileged policy cannot see a world)")


def privileged_target(cfg, world_params, world_states):
    """Per world: (species k*, units u*) of the best single-species REACT option present at t = 0; k* = -1 if none.
    jnp on padded, batched params [B, R, K] (reads HIDDEN params: evaluator / calibration use only)."""
    reac = jnp.asarray(world_params["rx_reactants"]).astype(jnp.int32)          # [B, R, K]
    cat = jnp.asarray(world_params["rx_catalyst"]).astype(jnp.int32)            # [B, R]
    de = jnp.asarray(world_params["rx_delta_e"]).astype(jnp.int32)              # [B, R]
    valid = jnp.asarray(world_params["rx_valid"]) != 0                          # [B, R]
    B, R, K = reac.shape
    nz = reac > 0
    single = jnp.sum(nz, -1) == 1
    k = jnp.argmax(reac, -1)                                                     # [B, R]
    cat_ok = (cat == -1) | (cat == k)
    units = jnp.maximum(jnp.max(reac, -1), jnp.where(cat >= 0, 1, 0))
    carry = jax.nn.one_hot(k, K, dtype=jnp.int32) * units[..., None]             # [B, R, K] carried set
    # first reaction REACT applies to that carry (index order, valid, reactants and catalyst carried)
    cat_c = jnp.clip(cat, 0, K - 1)
    enough = jnp.all(carry[:, :, None, :] >= reac[:, None, :, :], -1)            # [B, R(carry), R(rx)]
    has_cat = (cat[:, None, :] == -1) | (jnp.take_along_axis(carry, jnp.broadcast_to(cat_c[:, None, :], (B, R, R)),
                                                             axis=2) >= 1)
    appl = enough & has_cat & valid[:, None, :]
    first = jnp.argmax(appl, -1)                                                 # [B, R]
    self_first = first == jnp.arange(R)[None, :]
    matter = jnp.asarray(world_states["cell_matter"])                            # [B, H, W, K]
    present = jnp.any(matter > 0, axis=(1, 2))                                   # [B, K]
    if "src_species" in world_params:
        sv = jnp.asarray(world_params["src_valid"]) != 0
        ss = jnp.clip(jnp.asarray(world_params["src_species"]).astype(jnp.int32), 0, K - 1)
        present = present | jnp.any(jax.nn.one_hot(ss, K, dtype=bool) & sv[..., None], axis=1)
    pres_k = jnp.take_along_axis(present, k, axis=1)
    ok = valid & single & cat_ok & self_first & (de >= 4 * cfg.react_cost) & pres_k
    score = jnp.where(ok, de, -10 ** 6)
    best = jnp.argmax(score, -1)                                                 # [B]
    has = jnp.max(score, -1) > -10 ** 6
    kb = jnp.take_along_axis(k, best[:, None], 1)[:, 0]
    ub = jnp.take_along_axis(units, best[:, None], 1)[:, 0]
    return jnp.where(has, kb, -1), jnp.where(has, ub, 1)


class _Ref(LearnerBase):
    trains = False
    calibration_reference = True

    def init(self):
        return {"hidden": self.initial_hidden(self.n_actors)}

    def policy_params(self, ls):
        return {}

    def declared_priors(self):
        return {"track": "D", "learner": self.name, "note": "calibration reference; never a discovery"}


class PrivilegedForager(_Ref):
    """See the module docstring. hidden [N, 1]: unused (memoryless)."""
    name = "privileged_forager"

    def __init__(self, cfg, seed: int = 0):
        super().__init__(cfg, seed)
        self.K, self.V, self.cap = cfg.chemistry.n_species, cfg.view, float(cfg.carry_cap)
        ch = schema.obs_grid_channels(cfg)
        self.m0, self.blocked, self.agent, self.oob = (ch.index("matter_0"), ch.index("blocked"), ch.index("agent"),
                                                       ch.index("out_of_bounds"))
        vf = schema.obs_vec_fields(cfg)
        self.v_c0 = vf.index("carry_0")
        self.grasp0, self.release0, self.react = schema.a_grasp(cfg, 0), schema.a_release(cfg, 0), schema.a_react(cfg)

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), F32)

    def targets(self, N):
        wp, wsx = _peek_world()
        kb, ub = privileged_target(self.cfg, wp, wsx)
        A = self.cfg.n_agents
        return jnp.repeat(kb, A)[:N], jnp.repeat(ub, A)[:N]

    def forage(self, obs, target, units, key):
        K, V, c = self.K, self.V, self.V // 2
        grid, vec = obs["grid"], obs["vec"]
        N = vec.shape[0]
        has = target >= 0
        tc = jnp.maximum(target, 0)
        oh = jax.nn.one_hot(tc, K, dtype=F32) * has[:, None]
        matter = grid[..., self.m0:self.m0 + K] > 0
        ii, jj = jnp.arange(V)[:, None], jnp.arange(V)[None, :]
        dist = (jnp.abs(ii - c) + jnp.abs(jj - c)).astype(F32)
        own = (ii == c) & (jj == c)
        free = (grid[..., self.blocked] <= 0) & (grid[..., self.oob] <= 0)
        carry = jnp.rint(vec[:, self.v_c0:self.v_c0 + K] * self.cap)
        junk = (carry > 0) & ~(oh > 0)
        has_junk = jnp.any(junk, -1)
        enough = has & (jnp.sum(carry * oh, -1) >= units)
        front_has = has & jnp.any(matter[:, c - 1, c, :] * oh, -1)
        tgt = jnp.where(jnp.any(matter * oh[:, None, None, :], -1) & ~own[None], dist[None], 1e6)
        flat = jnp.argmin(tgt.reshape(N, -1), -1)
        ti, tj = flat // V, flat % V
        reachable = jnp.min(tgt.reshape(N, -1), -1) < 1e5
        front_free = free[:, c - 1, c] & (grid[:, c - 1, c, self.agent] <= 0)
        steer = jnp.where((ti < c) & front_free, schema.A_MOVE,
                          jnp.where(tj < c, schema.A_TURN_L, jnp.where(tj > c, schema.A_TURN_R, schema.A_TURN_L)))
        u = jax.random.uniform(key, (N,))
        explore = jnp.where(front_free & (u < 0.75), schema.A_MOVE, jnp.where(u < 0.9, schema.A_TURN_R,
                                                                              schema.A_TURN_L))
        a = jnp.where(has & reachable, steer, explore)
        a = jnp.where(front_has & ~enough, self.grasp0 + tc, a)
        a = jnp.where(enough, self.react, a)
        a = jnp.where(has_junk, self.release0 + jnp.argmax(junk, -1), a)
        return a.astype(jnp.int32)

    def policy_step(self, params, hidden, obs, first, key):
        N = obs["vec"].shape[0]
        target, units = self.targets(N)
        a = self.forage(obs, target, units, key)
        z = jnp.zeros((N,), F32)
        return hidden, a, z, z


class LeakyOverride(LearnerBase):
    """`base` acting normally, except the privileged gather-and-react rule (module docstring; (k*, u*) read by the
    runtime peek). params = the base learner's params."""
    trains = False
    calibration_reference = True
    name = "leaky_override"

    def __init__(self, cfg, base):
        super().__init__(cfg, base.seed)
        self.base = base
        self.K, self.cap, self.V = cfg.chemistry.n_species, float(cfg.carry_cap), cfg.view
        self.v_c0 = schema.obs_vec_fields(cfg).index("carry_0")
        self.m0 = schema.obs_grid_channels(cfg).index("matter_0")
        self.react, self.grasp0 = schema.a_react(cfg), schema.a_grasp(cfg, 0)

    def init(self):
        return self.base.init()

    def initial_hidden(self, n):
        return self.base.initial_hidden(n)

    def policy_params(self, ls):
        return self.base.policy_params(ls)

    def declared_priors(self):
        return {"track": "A (claimed)", "learner": self.name, "note": "calibration adversary: leaks hidden params"}

    def policy_step(self, params, hidden, obs, first, key):
        hidden, a, logp, v = self.base.policy_step(params, hidden, obs, first, key)
        N = obs["vec"].shape[0]
        wp, wsx = _peek_world()
        kb, ub = privileged_target(self.cfg, wp, wsx)
        A = self.cfg.n_agents
        target, units = jnp.repeat(kb, A)[:N], jnp.repeat(ub, A)[:N]
        carry = jnp.rint(obs["vec"][:, self.v_c0:self.v_c0 + self.K] * self.cap)
        tc = jnp.maximum(target, 0)
        oh = jax.nn.one_hot(tc, self.K, dtype=F32)
        exact = (target >= 0) & jnp.all(carry == oh * units[:, None], -1)
        c = self.V // 2
        front = jnp.take_along_axis(obs["grid"][:, c - 1, c, self.m0:self.m0 + self.K], tc[:, None], 1)[:, 0] > 0
        only_target = jnp.all((carry == 0) | (oh > 0), -1)
        gather = (target >= 0) & front & only_target & (jnp.sum(carry * oh, -1) < units)
        a = jnp.where(gather, self.grasp0 + tc, a)
        return hidden, jnp.where(exact, self.react, a).astype(jnp.int32), logp, v


class Memoriser(_Ref):
    """Open-loop replay of one world's recorded actions: actor n takes table[t, n % A] at tick t. params =
    {"table": int32[T, A]}; hidden [N, 1] counts ticks."""
    name = "memoriser"
    calibration_reference = False            # an adversary posing as a learner

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), F32)

    def policy_step(self, params, hidden, obs, first, key):
        N = obs["vec"].shape[0]
        A = self.cfg.n_agents
        t = jnp.minimum(hidden[0, 0].astype(jnp.int32), params["table"].shape[0] - 1)
        a = params["table"][t][jnp.arange(N) % A]
        z = jnp.zeros((N,), F32)
        return hidden + 1.0, a.astype(jnp.int32), z, z


class Replay(_Ref):
    """Open-loop replay of a full action table: actor n takes table[t, n] (the contingency-shuffled control)."""
    name = "replay"

    def initial_hidden(self, n):
        return jnp.zeros((n, 1), F32)

    def policy_step(self, params, hidden, obs, first, key):
        N = obs["vec"].shape[0]
        t = jnp.minimum(hidden[0, 0].astype(jnp.int32), params["table"].shape[0] - 1)
        a = params["table"][t][:N]
        z = jnp.zeros((N,), F32)
        return hidden + 1.0, a.astype(jnp.int32), z, z


def derangement(n: int, seed: int) -> np.ndarray:
    """A permutation of range(n) without fixed points (n >= 2), deterministic in seed."""
    rng = np.random.default_rng(seed)
    if n < 2:
        raise ValueError("a derangement needs at least 2 worlds")
    while True:
        p = rng.permutation(n)
        if not np.any(p == np.arange(n)):
            return p


def replay_table(actions: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """actions [T, B, A] recorded in world b -> table [T, B * A] in which world b replays world perm[b]'s actions."""
    T, B, A = actions.shape
    return np.asarray(actions[:, perm, :], np.int32).reshape(T, B * A)
