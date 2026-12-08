"""Benchmark ladder stages 5-6 (+ a stage-9 option): controlled causal worlds with KNOWN structure.

A *world family* fixes a factored state (observed variables s, optional hidden variables h), actions a in [-1, 1]^m,
and for every observed variable j a fixed list of parent slots (indices into the full vector [s, h, a]). A *mechanism
library* holds M mechanisms of four recurring types (linear, saturating, multiplicative/gated, threshold); every
mechanism has fixed parameters and a code vector. A *variant* assigns one library mechanism to every observed
variable; variants therefore share (recur) mechanisms, and a *sparse mechanism shift* changes the assignment of one
variable. Transitions (s = observed, z = [s, h, a_eff]):

    s'_j = clip( s_j - leak * s_j + f_{k(v, j)}( z[parents_j] ) + noise * eps,  -clip, clip )
    h'_i = rho * h_i + sigma_h * eps                      (hidden exogenous AR(1) variables; confounders when shared)
    a_eff = a_t (delay 0) or a_{t-delay} (delayed outcomes; the action queue is part of the full state)

Interventions do(s_j = v) overwrite the current value of a variable before the transition (the value the mechanisms
read), which breaks every dependence of s_j on its causes (confounders, behaviour policy). Ground truth (mechanism ids,
parent sets, hidden structure, objective parameters) is written to `meta` for evaluators only; learners and agents
never read it.

Objectives are reward functions over observed state features (goal reaching, maximise/minimise a variable, keep within
a band). An objective is a pair of primitives on distinct controllable variables; a seeded fraction of the pairs is
held out (unseen objective combinations, zero-shot planning).

Two evaluation interfaces are built on top:
  (a) `transition_stream` (+ `revision_stream`, `stage9_stream`): supervised clr Streams, task = variant, x = [s, a]
      (+ context, + history), y = delta s, with in-distribution and held-out-region (OOD) test sets;
  (b) `make_control_stream`: sequences of (variant, objective) control tasks used by clr.planning.run_control_stream.
"""
from __future__ import annotations

import dataclasses
import itertools
from typing import Optional, Sequence

import numpy as np

from .core import Stream, Task

Array = np.ndarray
MECH_TYPES = ("linear", "saturating", "gated", "threshold")


# ---------------------------------------------------------------------------------------------------------------------
# Mechanisms
# ---------------------------------------------------------------------------------------------------------------------
class MechanismLibrary:
    """M mechanisms over `n_in` parent slots. Type of mechanism k is MECH_TYPES[k % 4] unless `types` is given.

    linear:      c * (w.u)
    saturating:  c * tanh(1.5 * (w.u + b))
    gated:       c * (w.u) * sigmoid(4 * (g.u + b))           (multiplicative gate on a second projection)
    threshold:   c * (1[w.u + b > 0] - 0.5) * 2               (bang-bang +-c)
    The last slot is reserved for an action parent in most variables, so its weight is boosted (`action_gain`)."""

    def __init__(self, n_mech: int = 8, n_in: int = 3, code_dim: int = 3, seed: int = 0,
                 types: Optional[Sequence[str]] = None, action_gain: float = 1.5):
        r = np.random.default_rng(seed)
        self.n_mech, self.n_in, self.code_dim, self.seed = n_mech, n_in, code_dim, seed
        self.types = list(types) if types is not None else [MECH_TYPES[k % len(MECH_TYPES)] for k in range(n_mech)]
        self.W = np.zeros((n_mech, n_in))
        self.G = np.zeros((n_mech, n_in))
        self.b = np.zeros(n_mech)
        self.c = np.zeros(n_mech)
        for k in range(n_mech):
            w = r.standard_normal(n_in)
            w /= np.linalg.norm(w)
            w[-1] *= action_gain
            g = r.standard_normal(n_in)
            g /= np.linalg.norm(g)
            self.W[k], self.G[k] = w, g
            self.b[k] = r.uniform(-0.3, 0.3)
            self.c[k] = r.choice([-1.0, 1.0]) * r.uniform(0.3, 0.55)
        # codes: well separated random directions (context observations of "which mechanism acts here")
        self.codes = r.standard_normal((n_mech, code_dim))
        self.codes /= np.linalg.norm(self.codes, axis=1, keepdims=True)

    def apply(self, k: int, U: Array) -> Array:
        t = self.types[k]
        z = U @ self.W[k]
        if t == "linear":
            return self.c[k] * z
        if t == "saturating":
            return self.c[k] * np.tanh(1.5 * (z + self.b[k]))
        if t == "gated":
            return self.c[k] * z / (1.0 + np.exp(-4.0 * (U @ self.G[k] + self.b[k])))
        if t == "threshold":
            return self.c[k] * np.where(z + self.b[k] > 0, 1.0, -1.0)
        raise ValueError(t)

    def describe(self, k: int) -> dict:
        return {"id": k, "type": self.types[k], "w": self.W[k].tolist(), "g": self.G[k].tolist(),
                "b": float(self.b[k]), "c": float(self.c[k])}


# ---------------------------------------------------------------------------------------------------------------------
# World family: fixed factored structure (parents), dynamics constants, library
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class WorldSpec:
    n_state: int = 6              # observed variables
    n_action: int = 2
    n_hidden: int = 0             # hidden exogenous AR(1) variables (partial observability / confounding)
    hidden_fanout: int = 2        # observed children per hidden variable (>= 2 -> confounder)
    n_mech: int = 8               # library size M
    n_par_state: int = 2          # state parent slots per variable (+ 1 slot: action or a third state parent)
    p_action_parent: float = 0.5  # probability that the last slot is an action (variables j < n_action always get one)
    leak: float = 0.3
    noise: float = 0.02
    clip: float = 3.0
    code_dim: int = 3
    hidden_rho: float = 0.95
    hidden_sigma: float = 0.35
    delay: int = 0                # action effect delay in steps (delayed outcomes)
    seed: int = 0
    mech_types: Optional[tuple] = None


class WorldFamily:
    """Fixed structure shared by all variants of one world. Full state layout: [s (n), h (n_hidden), queue (delay*m)].
    Mechanism input vector z = [s, h, a_eff]; parents index into z."""

    def __init__(self, spec: WorldSpec):
        self.spec = spec
        sp = spec
        r = np.random.default_rng(sp.seed)
        n, m, nh = sp.n_state, sp.n_action, sp.n_hidden
        self.n, self.m, self.nh = n, m, nh
        self.n_in = sp.n_par_state + 1
        self.lib = MechanismLibrary(sp.n_mech, self.n_in, sp.code_dim, seed=sp.seed * 7919 + 1, types=sp.mech_types)
        self.n_full = n + nh + sp.delay * m
        a0 = n + nh                                    # index of a_eff[0] in z
        parents = np.zeros((n, self.n_in), dtype=int)
        for j in range(n):
            others = [i for i in range(n) if i != j]
            st = r.choice(others, sp.n_par_state + 1, replace=False)
            parents[j, :sp.n_par_state] = st[:sp.n_par_state]
            if j < m or r.random() < sp.p_action_parent:
                parents[j, -1] = a0 + (j % m if j < m else int(r.integers(m)))
            else:
                parents[j, -1] = st[-1]
        # hidden variables replace the second state slot of `hidden_fanout` observed children (confounders)
        self.hidden_children: list[list[int]] = []
        for i in range(nh):
            kids = r.choice(n, min(sp.hidden_fanout, n), replace=False)
            for j in kids:
                parents[j, min(1, sp.n_par_state - 1)] = n + i
            self.hidden_children.append(sorted(int(k) for k in kids))
        self.parents = parents

    # ---- ground truth ------------------------------------------------------------------------------------------------
    def parent_sets(self, include_self: bool = True) -> list[list[int]]:
        """True parents of delta s_j as indices into the LEARNER input x = [s (n), a (m)] (hidden parents dropped;
        delayed actions count as the action index). Self is a parent through the leak term."""
        n, nh = self.n, self.nh
        out = []
        for j in range(self.n):
            ps = set([j]) if include_self else set()
            for p in self.parents[j]:
                if p < n:
                    ps.add(int(p))
                elif p >= n + nh:
                    ps.add(int(n + (p - n - nh)))
            out.append(sorted(ps))
        return out

    def adjacency(self, include_self: bool = True) -> Array:
        """(n + m, n) boolean: adj[i, j] = input i of x = [s, a] is a true parent of delta s_j."""
        A = np.zeros((self.n + self.m, self.n), dtype=bool)
        for j, ps in enumerate(self.parent_sets(include_self)):
            A[ps, j] = True
        return A

    def controllable(self, max_hops: int = 2) -> list[int]:
        """Observed variables with an action ancestor within `max_hops` transition steps (via the parent graph)."""
        n, nh = self.n, self.nh
        reach = {j for j in range(n) if any(p >= n + nh for p in self.parents[j])}
        frontier = set(reach)
        for _ in range(max_hops - 1):
            new = {j for j in range(n) if j not in reach and any(int(p) in frontier for p in self.parents[j])}
            reach |= new
            frontier = new
        return sorted(reach)

    def ground_truth(self) -> dict:
        return {"spec": dataclasses.asdict(self.spec), "parents_z": self.parents.tolist(),
                "parents_x": self.parent_sets(), "hidden_children": self.hidden_children,
                "mechanisms": [self.lib.describe(k) for k in range(self.lib.n_mech)],
                "z_layout": f"[s({self.n}), h({self.nh}), a_eff({self.m})]"}

    # ---- variants ----------------------------------------------------------------------------------------------------
    def random_variant(self, rng: np.random.Generator, mech_pool: Optional[Sequence[int]] = None) -> Array:
        pool = np.arange(self.lib.n_mech) if mech_pool is None else np.asarray(mech_pool)
        return rng.choice(pool, self.n, replace=True).astype(int)

    def make_variants(self, n_variants: int, seed: int, mech_pool: Optional[Sequence[int]] = None) -> Array:
        """`n_variants` DISTINCT mechanism assignments (n_variants, n) drawn from `mech_pool`."""
        r = np.random.default_rng(seed)
        out, seen = [], set()
        tries = 0
        while len(out) < n_variants:
            v = self.random_variant(r, mech_pool)
            tries += 1
            if tuple(v) in seen and tries < 100 * n_variants:
                continue
            seen.add(tuple(v))
            out.append(v)
        return np.array(out, dtype=int)

    def context(self, mech_ids: Array, kind: str) -> Array:
        """Context observation for a batch of variants (B, n) -> (B, c). 'codes': per-variable mechanism code
        (an observable property of the variable, like a material); 'none': empty."""
        mech_ids = np.atleast_2d(mech_ids)
        if kind == "codes":
            return self.lib.codes[mech_ids].reshape(len(mech_ids), -1)
        if kind == "none":
            return np.zeros((len(mech_ids), 0))
        raise ValueError(kind)

    def context_dim(self, kind: str) -> int:
        return {"codes": self.n * self.spec.code_dim, "none": 0}[kind]

    # ---- states and dynamics -----------------------------------------------------------------------------------------
    def sample_init(self, B: int, rng: np.random.Generator, region: str = "init") -> Array:
        """Full states (B, n_full). region: 'init' U(-1,1) (episode starts), 'in' U(-1.5,1.5) (supervised
        training/test), 'ood' each variable in the shell 1.5 < |s| < 2.5 with prob 1/2, else U(-1.5,1.5)
        (held-out state region)."""
        n, nh = self.n, self.nh
        S = np.zeros((B, self.n_full))
        if region == "init":
            S[:, :n] = rng.uniform(-1, 1, (B, n))
        elif region == "in":
            S[:, :n] = rng.uniform(-1.5, 1.5, (B, n))
        elif region == "ood":
            base = rng.uniform(-1.5, 1.5, (B, n))
            shell = rng.uniform(1.5, 2.5, (B, n)) * rng.choice([-1.0, 1.0], (B, n))
            pick = rng.random((B, n)) < 0.5
            pick[np.arange(B), rng.integers(0, n, B)] = True      # at least one coordinate outside the box
            S[:, :n] = np.where(pick, shell, base)
        else:
            raise ValueError(region)
        if nh:
            sd = self.spec.hidden_sigma / np.sqrt(max(1e-6, 1 - self.spec.hidden_rho ** 2))
            S[:, n:n + nh] = rng.standard_normal((B, nh)) * sd
        if self.spec.delay:
            S[:, n + nh:] = rng.uniform(-1, 1, (B, self.spec.delay * self.m))
        return S

    def step(self, mech_ids: Array, S: Array, A: Array, rng: Optional[np.random.Generator] = None,
             noise: bool = True) -> Array:
        """Batched true transition of FULL states. mech_ids: (n,) or (B, n); S: (B, n_full); A: (B, m)."""
        sp = self.spec
        n, nh, m, d = self.n, self.nh, self.m, sp.delay
        B = len(S)
        A = np.clip(np.asarray(A, float).reshape(B, m), -1.0, 1.0)
        if d:
            q = S[:, n + nh:].reshape(B, d, m)
            a_eff = q[:, 0]
            q_new = np.concatenate([q[:, 1:], A[:, None]], axis=1).reshape(B, d * m)
        else:
            a_eff = A
        Z = np.concatenate([S[:, :n + nh], a_eff], axis=1)
        mid = np.broadcast_to(np.asarray(mech_ids, int), (B, n)) if np.ndim(mech_ids) == 1 else np.asarray(mech_ids)
        F = np.zeros((B, n))
        for j in range(n):
            U = Z[:, self.parents[j]]
            col = mid[:, j]
            ks = np.unique(col)
            if len(ks) == 1:
                F[:, j] = self.lib.apply(int(ks[0]), U)
            else:
                for k in ks:
                    idx = col == k
                    F[idx, j] = self.lib.apply(int(k), U[idx])
        Sn = np.empty_like(S)
        s = S[:, :n]
        nxt = s - sp.leak * s + F
        if noise and sp.noise > 0:
            nxt = nxt + sp.noise * rng.standard_normal((B, n))
        Sn[:, :n] = np.clip(nxt, -sp.clip, sp.clip)
        if nh:
            h = S[:, n:n + nh]
            hn = sp.hidden_rho * h
            if noise:
                hn = hn + sp.hidden_sigma * rng.standard_normal((B, nh))
            Sn[:, n:n + nh] = hn
        if d:
            Sn[:, n + nh:] = q_new
        return Sn


# ---------------------------------------------------------------------------------------------------------------------
# Batched environment (observation noise, interventions)
# ---------------------------------------------------------------------------------------------------------------------
class CausalEnv:
    """B parallel environments, each with its own variant (mech_ids (B, n)). Observations = observed variables plus
    optional Gaussian observation noise. `step(A, do_mask, do_vals)` applies do(s_j = v) on the current full state
    (where do_mask is True) before the transition and returns (obs_before_after_do, obs_next)."""

    def __init__(self, family: WorldFamily, mech_ids: Array, obs_noise: float = 0.0, seed: int = 0):
        self.f = family
        self.mech_ids = np.atleast_2d(np.asarray(mech_ids, int))
        self.B = len(self.mech_ids)
        self.obs_noise = obs_noise
        self.rng = np.random.default_rng(seed)
        self.S: Optional[Array] = None

    def reset(self, S0: Array) -> Array:
        assert len(S0) == self.B
        self.S = np.array(S0, float)
        return self.observe()

    def observe(self) -> Array:
        o = self.S[:, :self.f.n].copy()
        if self.obs_noise > 0:
            o += self.obs_noise * self.rng.standard_normal(o.shape)
        return o

    def true_obs(self) -> Array:
        return self.S[:, :self.f.n].copy()

    def step(self, A: Array, do_mask: Optional[Array] = None, do_vals: Optional[Array] = None) -> tuple[Array, Array]:
        if do_mask is not None:
            self.S = np.where(do_mask, do_vals, self.S)
        before = self.observe()
        self.S = self.f.step(self.mech_ids, self.S, A, self.rng, noise=True)
        return before, self.observe()


# ---------------------------------------------------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------------------------------------------------
PRIM_KINDS = ("goal", "max", "band")


@dataclasses.dataclass(frozen=True)
class Primitive:
    kind: str       # goal: -(s_j - p1)^2 ; max: p1 * s_j (p1 = +-1) ; band: -max(0, |s_j - p1| - p2)^2
    var: int
    p1: float
    p2: float = 0.0

    def __call__(self, S: Array) -> Array:
        x = S[..., self.var]
        if self.kind == "goal":
            return -(x - self.p1) ** 2
        if self.kind == "max":
            return self.p1 * x
        if self.kind == "band":
            return -np.maximum(0.0, np.abs(x - self.p1) - self.p2) ** 2
        raise ValueError(self.kind)


@dataclasses.dataclass(frozen=True)
class Objective:
    oid: int
    prims: tuple            # tuple[Primitive, ...]
    action_cost: float = 0.01

    def reward(self, S_next: Array, A: Optional[Array] = None) -> Array:
        r = sum(p(S_next) for p in self.prims)
        if A is not None and self.action_cost:
            r = r - self.action_cost * (np.asarray(A) ** 2).sum(-1)
        return r

    def describe(self) -> dict:
        return {"oid": self.oid, "prims": [dataclasses.asdict(p) for p in self.prims], "action_cost": self.action_cost}


class ObjectiveBank:
    """Vectorised rewards for E environments with different objectives (each with K primitives).
    reward(S (E, ..., n), A (E, ..., m)) -> (E, ...)."""

    def __init__(self, objectives: Sequence[Objective]):
        K = max(len(o.prims) for o in objectives)
        E = len(objectives)
        self.kind = np.zeros((E, K), int)
        self.var = np.zeros((E, K), int)
        self.p1 = np.zeros((E, K))
        self.p2 = np.zeros((E, K))
        self.w = np.zeros((E, K))
        self.ac = np.array([o.action_cost for o in objectives])
        for e, o in enumerate(objectives):
            for k, p in enumerate(o.prims):
                self.kind[e, k] = PRIM_KINDS.index(p.kind)
                self.var[e, k], self.p1[e, k], self.p2[e, k], self.w[e, k] = p.var, p.p1, p.p2, 1.0

    def reward(self, S: Array, A: Optional[Array] = None) -> Array:
        E = S.shape[0]
        extra = S.ndim - 2
        out = np.zeros(S.shape[:-1])
        for k in range(self.kind.shape[1]):
            shp = (E,) + (1,) * extra
            idx = self.var[:, k].reshape(shp + (1,))
            x = np.take_along_axis(S, np.broadcast_to(idx, S.shape[:-1] + (1,)), axis=-1)[..., 0]
            p1, p2 = self.p1[:, k].reshape(shp), self.p2[:, k].reshape(shp)
            kind = self.kind[:, k].reshape(shp)
            r = np.where(kind == 0, -(x - p1) ** 2,
                         np.where(kind == 1, p1 * x, -np.maximum(0.0, np.abs(x - p1) - p2) ** 2))
            out = out + self.w[:, k].reshape(shp) * r
        if A is not None:
            out = out - self.ac.reshape((E,) + (1,) * extra) * (np.asarray(A) ** 2).sum(-1)
        return out


def objective_library(family: WorldFamily, n_vars: int = 4, heldout_frac: float = 0.2, seed: int = 0,
                      goals: Sequence[float] = (-1.5, 1.5), band: tuple = (0.0, 0.3)
                      ) -> tuple[list[Primitive], list[Objective], list[Objective]]:
    """Primitives on up to `n_vars` controllable variables; objectives = all pairs of primitives on distinct variables.
    Returns (primitives, train_objectives, heldout_objectives); held-out pairs are unseen combinations of primitives
    that each also occur in training pairs."""
    r = np.random.default_rng(seed)
    ctrl = family.controllable()
    if len(ctrl) < 2:
        ctrl = list(range(family.n))
    vars_ = sorted(r.choice(ctrl, min(n_vars, len(ctrl)), replace=False).tolist())
    prims: list[Primitive] = []
    for j in vars_:
        for g in goals:
            prims.append(Primitive("goal", int(j), float(g)))
        prims.append(Primitive("max", int(j), 1.0))
        prims.append(Primitive("max", int(j), -1.0))
        prims.append(Primitive("band", int(j), float(band[0]), float(band[1])))
    pairs = [(a, b) for a, b in itertools.combinations(range(len(prims)), 2) if prims[a].var != prims[b].var]
    order = r.permutation(len(pairs))
    n_held = int(round(heldout_frac * len(pairs)))
    held_idx, train_idx = set(order[:n_held].tolist()), order[n_held:]
    objs = [Objective(i, (prims[a], prims[b])) for i, (a, b) in enumerate(pairs)]
    train = [objs[i] for i in sorted(train_idx.tolist())]
    held = [objs[i] for i in sorted(held_idx)]
    # every primitive of a held-out pair must appear in some training pair (combination novelty only)
    seen = {p for o in train for p in o.prims}
    held = [o for o in held if all(p in seen for p in o.prims)]
    return prims, train, held


# ---------------------------------------------------------------------------------------------------------------------
# Data collection: observational vs interventional trajectories, i.i.d. state sampling
# ---------------------------------------------------------------------------------------------------------------------
def behaviour_policy(family: WorldFamily, seed: int, noise: float = 0.05):
    """A fixed state-feedback policy a = clip(tanh(K s) + noise) (observational regime: actions are a function of the
    state, so action effects and state effects are confounded through the policy)."""
    r = np.random.default_rng(seed)
    K = r.standard_normal((family.n, family.m)) / np.sqrt(family.n) * 1.5

    def pi(obs: Array, rng: np.random.Generator) -> Array:
        return np.clip(np.tanh(obs @ K) + noise * rng.standard_normal((len(obs), family.m)), -1, 1)
    return pi


def collect(family: WorldFamily, mech_ids: Array, n: int, rng: np.random.Generator, regime: str = "iid",
            region: str = "in", ep_len: int = 25, p_do: float = 0.5, do_range: float = 2.0, obs_noise: float = 0.0,
            policy=None, history: int = 0) -> tuple[Array, Array, Array]:
    """Return (X_state, A, Y) with X_state = observed state the mechanisms read (after any intervention), A = action,
    Y = delta of observed state. Regimes:
      iid            : states drawn i.i.d. from `region` (equivalent to do() on every variable), actions U(-1, 1);
      observational  : trajectories under the fixed behaviour policy, no interventions;
      interventional : trajectories, actions U(-1, 1), and each step every observed variable is set by do(s_j = v),
                       v ~ U(-do_range, do_range), with probability p_do.
    `history` > 0 also returns the previous observation and action (delayed outcomes need it): X_state is then
    [o_t, o_{t-1}, a_{t-1}]."""
    nobs = family.n
    if regime == "iid":
        S = family.sample_init(n, rng, region)
        A = rng.uniform(-1, 1, (n, family.m))
        Sn = family.step(mech_ids, S, A, rng)
        o = S[:, :nobs] + (obs_noise * rng.standard_normal((n, nobs)) if obs_noise else 0)
        on = Sn[:, :nobs] + (obs_noise * rng.standard_normal((n, nobs)) if obs_noise else 0)
        if history:
            # i.i.d. sampling has no real history: previous obs/action drawn independently (uninformative)
            o_prev = family.sample_init(n, rng, region)[:, :nobs]
            a_prev = rng.uniform(-1, 1, (n, family.m)) if not family.spec.delay else S[:, nobs + family.nh:][:, -family.m:]
            o = np.concatenate([o, o_prev, a_prev], 1)
        return o, A, on - o[:, :nobs]
    n_ep = int(np.ceil(n / ep_len))
    env = CausalEnv(family, np.repeat(np.atleast_2d(mech_ids), n_ep, 0), obs_noise=obs_noise,
                    seed=int(rng.integers(2 ** 31)))
    obs = env.reset(family.sample_init(n_ep, rng, "init"))
    if policy is None:
        policy = behaviour_policy(family, seed=int(rng.integers(2 ** 31)))
    Xs, As, Ys = [], [], []
    prev_o = obs.copy()
    prev_a = np.zeros((n_ep, family.m))
    for t in range(ep_len):
        if regime == "observational":
            A = policy(obs, rng)
            mask, vals = None, None
        elif regime == "interventional":
            A = rng.uniform(-1, 1, (n_ep, family.m))
            mask = np.zeros((n_ep, family.n_full), bool)
            mask[:, :nobs] = rng.random((n_ep, nobs)) < p_do
            vals = np.zeros((n_ep, family.n_full))
            vals[:, :nobs] = rng.uniform(-do_range, do_range, (n_ep, nobs))
        else:
            raise ValueError(regime)
        before, after = env.step(A, mask, vals)
        x = before if not history else np.concatenate([before, prev_o, prev_a], 1)
        Xs.append(x); As.append(A); Ys.append(after - before)
        prev_o, prev_a = before, A
        obs = after
    X, A, Y = np.concatenate(Xs), np.concatenate(As), np.concatenate(Ys)
    idx = rng.permutation(len(X))[:n]
    return X[idx], A[idx], Y[idx]


# ---------------------------------------------------------------------------------------------------------------------
# (a) Supervised transition-prediction streams (clr Streams)
# ---------------------------------------------------------------------------------------------------------------------
def _make_x(xs: Array, A: Array, ctx_row: Array) -> Array:
    parts = [xs, A]
    if ctx_row.size:
        parts.append(np.repeat(ctx_row[None], len(xs), 0))
    return np.concatenate(parts, 1)


def transition_stream(spec: Optional[WorldSpec] = None, n_tasks: int = 100, n_variants: int = 20,
                      mech_pool: Optional[Sequence[int]] = None, context: str = "codes", n_train: int = 100,
                      n_test: int = 200, regime: str = "iid", contradict_frac: float = 0.0, obs_noise: float = 0.0,
                      history: int = 0, n_heldout_variants: int = 0, seed: int = 0) -> Stream:
    """Task t = variant v_t (drawn with recurrence from a pool of `n_variants` distinct variants built from the
    mechanisms in `mech_pool`, default all M). x = [s, a, context(, history)], y = delta s.
    Test sets: x_test/y_test from the training region ('in'); meta['x_test_ood'], meta['y_test_ood'] from the
    held-out state shell (use `with_test(stream, 'ood')`). `contradict_frac` of the training targets are replaced by
    the delta of a different random variant (consistently wrong labels; the test set is clean).
    `n_heldout_variants` extra tasks (meta heldout=True) are variants never trained (new combinations of known
    mechanisms) appended at the end (use streams.split_heldout)."""
    spec = spec or WorldSpec(seed=seed)
    fam = WorldFamily(spec)
    r = np.random.default_rng(seed * 1_000_003 + 17)
    allv = fam.make_variants(n_variants + n_heldout_variants, seed=seed * 31 + 5, mech_pool=mech_pool)
    pool, held = allv[:n_variants], allv[n_variants:]
    seq = r.integers(0, n_variants, n_tasks)
    tasks = []

    def make(t: int, v: Array, vid: int, heldout: bool) -> Task:
        ctx = fam.context(v, context)[0]
        xs, A, Y = collect(fam, v, n_train, r, regime=regime, region="in", obs_noise=obs_noise, history=history)
        contra = np.zeros(n_train, bool)
        if contradict_frac > 0:
            contra = r.random(n_train) < contradict_frac
            vbad = fam.random_variant(r, mech_pool)
            Sfull = np.zeros((int(contra.sum()), fam.n_full))
            Sfull[:, :fam.n] = xs[contra][:, :fam.n]
            if fam.nh:
                Sfull[:, fam.n:fam.n + fam.nh] = fam.sample_init(len(Sfull), r)[:, fam.n:fam.n + fam.nh]
            Y = Y.copy()
            Y[contra] = fam.step(vbad, Sfull, A[contra], r)[:, :fam.n] - xs[contra][:, :fam.n]
        xt, At, Yt = collect(fam, v, n_test, r, regime="iid", region="in", obs_noise=obs_noise, history=history)
        xo, Ao, Yo = collect(fam, v, n_test, r, regime="iid", region="ood", obs_noise=obs_noise, history=history)
        return Task(t, "regression", _make_x(xs, A, ctx), Y, _make_x(xt, At, ctx), Yt,
                    meta={"variant": int(vid), "mech_ids": v.tolist(), "heldout": heldout,
                          "n_contradictory": int(contra.sum()),
                          "x_test_ood": _make_x(xo, Ao, ctx), "y_test_ood": Yo})

    for t in range(n_tasks):
        tasks.append(make(t, pool[seq[t]], int(seq[t]), False))
    for j, v in enumerate(held):
        tasks.append(make(n_tasks + j, v, n_variants + j, True))
    h = 1 if history else 0
    in_dim = fam.n * (1 + h) + fam.m * (1 + h) + fam.context_dim(context)
    used = sorted({int(k) for v in pool for k in v})
    name = (f"S5-trans[T={n_tasks},V={n_variants},M={spec.n_mech},ctx={context},reg={regime}"
            f",h={spec.n_hidden},d={spec.delay},cf={contradict_frac}]")
    return Stream(name, tasks, in_dim, fam.n, "regression",
                  meta={"stage": "5-6", "seed": seed, "spec": dataclasses.asdict(spec), "sequence": seq.tolist(),
                        "variants": pool.tolist(), "heldout_variants": held.tolist(), "mechanisms_used": used,
                        "n_mech_used": len(used), "context": context, "regime": regime, "history": history,
                        "ground_truth": fam.ground_truth()})


def with_test(stream: Stream, which: str = "ood") -> Stream:
    """Same stream (same training data) with the held-out-region test sets swapped in."""
    if which == "in":
        return stream
    tasks = [dataclasses.replace(t, x_test=t.meta["x_test_ood"], y_test=t.meta["y_test_ood"]) for t in stream.tasks]
    return Stream(stream.name + "+ood", tasks, stream.in_dim, stream.out_dim, stream.kind, {**stream.meta, "test": which})


def revision_stream(spec: Optional[WorldSpec] = None, n_tasks: int = 60, shift_every: int = 10, n_shift_vars: int = 1,
                    n_train: int = 100, n_test: int = 200, recur_prob: float = 0.0, seed: int = 0) -> Stream:
    """Silent sparse mechanism shifts at KNOWN times (no context): every `shift_every` tasks, `n_shift_vars` variables
    switch to a different mechanism (with probability `recur_prob` the whole assignment instead reverts to an earlier
    phase's assignment: recurrence). Task.meta records the phase, the current assignment and which variables changed
    relative to each earlier phase, so evaluators can separate retention (unchanged mechanisms) from revision
    (changed mechanisms). Old tasks' test sets describe the OLD dynamics: a high score there on a changed variable
    means a failure to revise, not retention."""
    spec = spec or WorldSpec(seed=seed)
    fam = WorldFamily(spec)
    r = np.random.default_rng(seed * 7_000_003 + 3)
    v = fam.random_variant(r)
    phases = [v.copy()]
    tasks = []
    for t in range(n_tasks):
        if t > 0 and t % shift_every == 0:
            if recur_prob and len(phases) > 1 and r.random() < recur_prob:
                v = phases[int(r.integers(0, len(phases) - 1))].copy()
            else:
                v = v.copy()
                for j in r.choice(fam.n, n_shift_vars, replace=False):
                    v[j] = int(r.choice([k for k in range(fam.lib.n_mech) if k != v[j]]))
            phases.append(v.copy())
        xs, A, Y = collect(fam, v, n_train, r, regime="iid", region="in")
        xt, At, Yt = collect(fam, v, n_test, r, regime="iid", region="in")
        tasks.append(Task(t, "regression", np.concatenate([xs, A], 1), Y, np.concatenate([xt, At], 1), Yt,
                          meta={"phase": len(phases) - 1, "mech_ids": v.tolist()}))
    return Stream(f"S5-revision[T={n_tasks},every={shift_every},k={n_shift_vars}]", tasks, fam.n + fam.m, fam.n,
                  "regression", meta={"stage": "5-revision", "seed": seed, "phases": [p.tolist() for p in phases],
                                      "spec": dataclasses.asdict(spec), "ground_truth": fam.ground_truth()})


def stage9_stream(n_tasks: int = 200, n_variants: int = 12, seed: int = 0, history: int = 1,
                  contradict_frac: float = 0.05) -> Stream:
    """Stage-9 option: partial observability (2 hidden confounders), noisy observations, delayed action effects
    (delay 1), contradictory labels, recurring variants, trajectory (non-i.i.d.) data; mechanism context observed.
    The learner sees [o_t, o_{t-1}, a_{t-1}, a_t, ctx] when history=1 (needed: delayed outcomes)."""
    spec = WorldSpec(n_state=6, n_action=2, n_hidden=2, delay=1, seed=seed)
    return transition_stream(spec, n_tasks=n_tasks, n_variants=n_variants, context="codes", n_train=100, n_test=200,
                             regime="interventional", contradict_frac=contradict_frac, obs_noise=0.05,
                             history=history, seed=seed)


# ---------------------------------------------------------------------------------------------------------------------
# (b) Control streams
# ---------------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class ControlTask:
    task_id: int
    mech_ids: Array               # (n,) variant (evaluator / environment only)
    objective: Objective          # reward function, GIVEN to the agent (as in OA, Liu et al. 2025)
    ctx: Array                    # context observation shown to the agent ('' when context='none')
    eval_inits: Array             # (E_eval, n_full) fixed evaluation start states
    heldout: bool = False
    meta: dict = dataclasses.field(default_factory=dict)   # variant id, calibration returns (evaluator only)


@dataclasses.dataclass
class ControlStream:
    name: str
    family: WorldFamily
    tasks: list                   # trained in order
    unseen: list                  # evaluated only: held-out objective combinations (zero-shot planning)
    context: str
    ep_len: int
    meta: dict

    @property
    def ctx_dim(self) -> int:
        return self.family.context_dim(self.context)


def make_control_stream(spec: Optional[WorldSpec] = None, n_tasks: int = 30, kind: str = "objective",
                        n_variants: int = 4, context: str = "none", n_eval_eps: int = 3, ep_len: int = 30,
                        n_unseen: int = 6, recur: bool = True, seed: int = 0) -> ControlStream:
    """kind='objective': one variant, tasks differ only in the objective (the Continual-Bench analogue of Liu et al.
    2025: unified dynamics, each task visits a different state region). kind='variant': tasks are (variant,
    objective) pairs, variants from a pool of `n_variants` (recurring), with context ('codes' recommended: otherwise
    the dynamics are non-stationary for the agent). Unseen tasks combine held-out objective pairs with the variants
    seen in training."""
    spec = spec or WorldSpec(seed=seed)
    fam = WorldFamily(spec)
    r = np.random.default_rng(seed * 4_000_037 + 11)
    prims, train_objs, held_objs = objective_library(fam, seed=seed)
    variants = fam.make_variants(1 if kind == "objective" else n_variants, seed=seed * 13 + 1)
    tasks = []
    for t in range(n_tasks):
        vid = 0 if kind == "objective" else (int(r.integers(len(variants))) if recur else t % len(variants))
        o = train_objs[int(r.integers(len(train_objs)))]
        tasks.append(ControlTask(t, variants[vid], o, fam.context(variants[vid], context)[0],
                                 fam.sample_init(n_eval_eps, r, "init"), False,
                                 meta={"variant": vid, "objective": o.describe()}))
    unseen = []
    seen_vids = sorted({t.meta["variant"] for t in tasks})
    for j in range(min(n_unseen, len(held_objs))):
        o = held_objs[int(r.integers(len(held_objs)))] if n_unseen > len(held_objs) else held_objs[j]
        vid = seen_vids[j % len(seen_vids)]
        unseen.append(ControlTask(n_tasks + j, variants[vid], o, fam.context(variants[vid], context)[0],
                                  fam.sample_init(n_eval_eps, r, "init"), True,
                                  meta={"variant": vid, "objective": o.describe()}))
    name = f"C-{kind}[T={n_tasks},V={len(variants)},ctx={context},ep={ep_len}]"
    return ControlStream(name, fam, tasks, unseen, context, ep_len,
                         meta={"seed": seed, "spec": dataclasses.asdict(spec), "variants": variants.tolist(),
                               "n_train_objectives": len(train_objs), "n_heldout_objectives": len(held_objs),
                               "primitives": [dataclasses.asdict(p) for p in prims],
                               "ground_truth": fam.ground_truth()})


# ---------------------------------------------------------------------------------------------------------------------
# Identification: does a learned model recover the true parent structure / mechanism?
# ---------------------------------------------------------------------------------------------------------------------
def sensitivity_matrix(predict, family: WorldFamily, ctx_row: Array, n: int = 400, eps: float = 0.05,
                       seed: int = 0) -> Array:
    """Mean |d yhat_j / d x_i| of a learned model (predict: X -> delta s) by central differences, under the
    INTERVENTIONAL evaluation distribution (s ~ U(-2, 2), a ~ U(-1, 1), independent). Returns (n + m, n)."""
    r = np.random.default_rng(seed)
    S = r.uniform(-2, 2, (n, family.n))
    A = r.uniform(-1, 1, (n, family.m))
    X = np.concatenate([S, A], 1)
    ni = family.n + family.m
    out = np.zeros((ni, family.n))
    for i in range(ni):
        Xp, Xm = X.copy(), X.copy()
        Xp[:, i] += eps
        Xm[:, i] -= eps
        yp = predict(_make_x(Xp[:, :family.n], Xp[:, family.n:], ctx_row))
        ym = predict(_make_x(Xm[:, :family.n], Xm[:, family.n:], ctx_row))
        out[i] = np.abs((yp - ym) / (2 * eps)).mean(0)
    return out


def effect_matrix(predict, family: WorldFamily, ctx_row: Array, n: int = 400, seed: int = 0) -> Array:
    """Global interventional effect of input i on predicted delta s_j: mean |f(x with x_i := x'_i) - f(x)| where x'_i
    is an independent redraw (s ~ U(-2, 2), a ~ U(-1, 1)). Unlike `sensitivity_matrix` it sees jumps of threshold
    mechanisms. Exactly 0 for inputs a function does not depend on. Returns (n + m, n)."""
    r = np.random.default_rng(seed)
    lo = np.r_[np.full(family.n, -2.0), np.full(family.m, -1.0)]
    X = r.uniform(lo, -lo, (n, family.n + family.m))
    X2 = r.uniform(lo, -lo, (n, family.n + family.m))
    y0 = predict(_make_x(X[:, :family.n], X[:, family.n:], ctx_row))
    out = np.zeros((family.n + family.m, family.n))
    for i in range(family.n + family.m):
        Xi = X.copy()
        Xi[:, i] = X2[:, i]
        out[i] = np.abs(predict(_make_x(Xi[:, :family.n], Xi[:, family.n:], ctx_row)) - y0).mean(0)
    return out


def edge_metrics(scores: Array, truth: Array, exclude_self: bool = True) -> dict:
    """AUROC of sensitivity scores vs true parent adjacency (threshold free), plus F1/SHD at a per-target relative
    threshold (edge if score >= 0.2 * max score of that target). Self-edges (leak) excluded by default."""
    from sklearn.metrics import roc_auc_score
    ni, n = truth.shape
    mask = np.ones_like(truth, bool)
    if exclude_self:
        for j in range(n):
            mask[j, j] = False
    s, t = scores[mask], truth[mask]
    auc = float(roc_auc_score(t, s)) if 0 < t.sum() < len(t) else float("nan")
    rel = scores / np.maximum(scores.max(0, keepdims=True), 1e-12)
    pred = (rel >= 0.2)[mask]
    tp, fp, fn = int((pred & t).sum()), int((pred & ~t).sum()), int((~pred & t).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"auroc": auc, "f1": float(f1), "shd": fp + fn, "tp": tp, "fp": fp, "fn": fn}


def interventional_error(predict, family: WorldFamily, mech_ids: Array, ctx_row: Array, n: int = 1000,
                         seed: int = 0) -> float:
    """1 - MSE/Var (R^2) of delta-s predictions on do()-sampled states (s ~ U(-2, 2), independent actions; hidden
    variables from their stationary law): accuracy of predicted causal effects."""
    r = np.random.default_rng(seed)
    S = family.sample_init(n, r, "in")
    S[:, :family.n] = r.uniform(-2, 2, (n, family.n))
    A = r.uniform(-1, 1, (n, family.m))
    Y = family.step(mech_ids, S, A, r)[:, :family.n] - S[:, :family.n]
    P = predict(_make_x(S[:, :family.n], A, ctx_row))
    return float(1 - ((P - Y) ** 2).mean() / Y.var(0).mean())
