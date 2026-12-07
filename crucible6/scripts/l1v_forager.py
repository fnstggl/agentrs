"""L1-V positive control: an OBSERVATION-ONLY scripted forager (D6-68). It is a positive control only, never
learning evidence.

It receives exactly what a learner receives at each step: the agent's own observation {"grid", "vec"}
(crucible6.env.observe) and its own memory (the recurrent `hidden` slot). It is constructed from the DECLARED
configuration only (window size, species count, action ids, cap). It never sees world params, pool records,
simulator state or other agents' observations. It runs through the learner's own evaluator path
(crucible6.learn.train.make_evaluator / make_rollout call `policy_step` exactly as for PPORNN).

Strategy (finds fuel by experiment, then exploits it frugally):
* memory per agent: status[k] for each species k (0 unknown, 1 bad, 2 good), the current species `cur`, and the
  number of units to carry before REACT (1..3);
* after a REACT of `cur`, it reads its own `last_ok` and `denergy`:
  * ok and dE >= -1 (the reaction gave at least 1 net of upkeep and REACT cost): `cur` is good, keep exploiting;
  * ok and dE <= -2: `cur` is bad;
  * failed: carry one more unit next time; after 3 units, `cur` is bad;
* it releases any carried species other than `cur`, so that REACT applies the intended reaction;
* it grasps `cur` from the front cell when it holds some; otherwise it steers to the nearest visible cell holding
  `cur`: it moves ahead while that cell is ahead, then turns towards its side;
* when `cur` is no longer visible and none is carried, it drops `cur` and chooses again;
* with no good or untried species visible, it explores ahead for at most EXPLORE moves per episode, then WAITs
  (frugal).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from crucible6 import schema
from crucible6.config import WorldConfig

F32 = jnp.float32
EXPLORE = 12


class Forager:
    """Duck-typed like a learner for crucible6.learn.train.make_evaluator: initial_hidden, policy_params, policy_step."""

    name = "l1v_forager"

    def __init__(self, cfg: WorldConfig):
        if getattr(cfg, "m2", None) is not None or getattr(cfg, "m3", None) is not None:
            raise ValueError("the forager is defined for v1 worlds")
        self.K = int(cfg.chemistry.n_species)
        self.V = int(cfg.view)
        self.cap = float(cfg.carry_cap)
        self.n_actions = schema.n_actions(cfg)
        self.grasp0 = schema.a_grasp(cfg, 0)
        self.release0 = schema.a_release(cfg, 0)
        self.react = schema.a_react(cfg)
        ch = schema.obs_grid_channels(cfg)
        self.m0 = ch.index("matter_0")
        self.blocked = ch.index("blocked")
        self.agent = ch.index("agent")
        self.oob = ch.index("out_of_bounds")
        vf = schema.obs_vec_fields(cfg)
        self.v_den, self.v_ok = vf.index("denergy"), vf.index("last_ok")
        self.v_c0, self.v_la0 = vf.index("carry_0"), vf.index("last_action_0")
        self.H = self.K + 3                        # status[K], cur, units, exploration moves used

    def initial_hidden(self, n: int):
        return self._fresh(n)

    def _fresh(self, n):
        h = jnp.zeros((n, self.H), F32)
        return h.at[:, self.K].set(-1.0).at[:, self.K + 1].set(1.0)                 # explored = 0

    def policy_params(self, ls=None):
        return None

    def policy_step(self, params, hidden, obs, first, key):
        """(params unused, hidden [N, H], obs {"grid": [N, V, V, C], "vec": [N, D]}, first [N]) -> (hidden', action,
        logp, value)."""
        K, V, c = self.K, self.V, self.V // 2
        grid, vec = obs["grid"], obs["vec"]
        N = vec.shape[0]
        h = jnp.where(first[:, None], self._fresh(N), hidden)
        status, cur, units = h[:, :K], h[:, K].astype(jnp.int32), h[:, K + 1].astype(jnp.int32)
        explored = h[:, K + 2]
        la = jnp.argmax(vec[:, self.v_la0:self.v_la0 + self.n_actions], axis=-1)
        ok = vec[:, self.v_ok] > 0.5
        den = vec[:, self.v_den] * 32.0
        has_cur = cur >= 0
        cur_c = jnp.maximum(cur, 0)
        onehot_cur = jax.nn.one_hot(cur_c, K, dtype=F32)
        # 1. learn from the outcome of the last REACT of `cur`
        reacted = (la == self.react) & has_cur & ~first
        good = reacted & ok & (den >= -1.0 - 1e-3)
        bad = reacted & ok & (den < -1.0 - 1e-3)
        failed = reacted & ~ok
        units2 = jnp.where(failed, units + 1, units)
        give_up = failed & (units2 > 3)
        status = jnp.where((good)[:, None], jnp.where(onehot_cur > 0, 2.0, status), status)
        status = jnp.where((bad | give_up)[:, None], jnp.where(onehot_cur > 0, 1.0, status), status)
        cur = jnp.where(bad | give_up, -1, cur)
        units2 = jnp.where(bad | give_up, 1, units2)
        has_cur = cur >= 0
        cur_c = jnp.maximum(cur, 0)
        # 2. what is visible: matter of each species per window cell (own cell excluded: GRASP takes from the front)
        matter = grid[..., self.m0:self.m0 + K] > 0                                  # [N, V, V, K]
        ii = jnp.arange(V)[:, None]
        jj = jnp.arange(V)[None, :]
        dist = (jnp.abs(ii - c) + jnp.abs(jj - c)).astype(F32)                        # [V, V]
        own = (ii == c) & (jj == c)
        free = (grid[..., self.blocked] <= 0) & (grid[..., self.oob] <= 0)           # [N, V, V]
        avail = matter & ~own[None, :, :, None]
        near = jnp.min(jnp.where(avail, dist[None, :, :, None], 1e6), axis=(1, 2))   # [N, K] nearest distance
        visible = near < 1e5
        # a current species that is neither visible nor carried is dropped (choose again below)
        carry0 = jnp.rint(vec[:, self.v_c0:self.v_c0 + K] * self.cap)
        lost = has_cur & ~jnp.take_along_axis(visible, cur_c[:, None], 1)[:, 0] \
            & (jnp.take_along_axis(carry0, cur_c[:, None], 1)[:, 0] <= 0)
        cur = jnp.where(lost, -1, cur)
        units2 = jnp.where(lost, 1, units2)
        has_cur = cur >= 0
        cur_c = jnp.maximum(cur, 0)
        # 3. choose a species when none is current: a visible good one, else the nearest visible untried one
        pick_good = jnp.where(visible & (status == 2.0), near, 1e6)
        pick_new = jnp.where(visible & (status == 0.0), near, 1e6)
        kg, kn = jnp.argmin(pick_good, -1), jnp.argmin(pick_new, -1)
        has_g = jnp.min(pick_good, -1) < 1e5
        has_n = jnp.min(pick_new, -1) < 1e5
        new_cur = jnp.where(has_g, kg, jnp.where(has_n, kn, -1))
        choose = ~has_cur
        cur = jnp.where(choose, new_cur, cur)
        units2 = jnp.where(choose, 1, units2)
        has_cur = cur >= 0
        cur_c = jnp.maximum(cur, 0)
        onehot_cur = jax.nn.one_hot(cur_c, K, dtype=F32)
        # 4. act
        carry = jnp.rint(vec[:, self.v_c0:self.v_c0 + K] * self.cap)
        junk = (carry > 0) & ~((onehot_cur > 0) & has_cur[:, None])
        has_junk = jnp.any(junk, -1)
        a_release = self.release0 + jnp.argmax(junk, -1)
        enough = has_cur & (jnp.sum(carry * onehot_cur, -1) >= units2)
        front_has = jnp.any(matter[:, c - 1, c, :] * onehot_cur, -1) & has_cur
        tgt = jnp.where(jnp.any(matter * onehot_cur[:, None, None, :], -1) & ~own[None], dist[None], 1e6)  # [N, V, V]
        flat = jnp.argmin(tgt.reshape(N, -1), -1)
        ti, tj = flat // V, flat % V
        reachable = jnp.min(tgt.reshape(N, -1), -1) < 1e5
        front_free = free[:, c - 1, c] & (grid[:, c - 1, c, self.agent] <= 0)
        # move ahead while the target is ahead (any column), then turn towards its side; no turn-back oscillation
        steer = jnp.where((ti < c) & front_free, schema.A_MOVE,
                          jnp.where(tj < c, schema.A_TURN_L,
                                    jnp.where(tj > c, schema.A_TURN_R, schema.A_TURN_L)))
        explore = ~has_cur & (explored < EXPLORE)
        a = jnp.where(explore, jnp.where(front_free, schema.A_MOVE, schema.A_TURN_R), schema.A_WAIT).astype(jnp.int32)
        explored = explored + (explore & front_free).astype(F32)
        a = jnp.where(has_cur & reachable, steer, a)
        a = jnp.where(front_has & ~enough, self.grasp0 + cur_c, a)
        a = jnp.where(enough, self.react, a)
        a = jnp.where(has_junk, a_release, a)
        h2 = jnp.concatenate([status, cur.astype(F32)[:, None], units2.astype(F32)[:, None], explored[:, None]],
                             axis=-1)
        z = jnp.zeros((N,), F32)
        return h2, a.astype(jnp.int32), z, z
