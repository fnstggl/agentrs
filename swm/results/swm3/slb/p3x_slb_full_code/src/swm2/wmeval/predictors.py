"""Predictor ladder W0..W5 behind one interface.

    p.fit(transitions)                                   # list[Step] in time order (whole episodes); resets
    p.update(step, context=None)                         # online: one more observed transition
    p.predict_proba(context, action, args, target)       # -> {value: probability} or ABSTAIN
    p.predict_sequence(context, [(action, args), ...])   # -> per-step P(err) and P(all ok), state frozen at t
    p.predict_effect(context, action, args, field)       # -> P(a later read of the entity shows the written value)

``context`` is a ``swm2.wmeval.context.EpisodeContext`` holding only what preceded the call in its episode. Every
predictor is trained on past transitions only; ``predict_proba`` never sees the outcome it predicts.

Targets: ``status`` ("ok"/"err": binary form of the world model's status), ``status_detail`` (the world model's
exact status string) and ``shape`` (response shape); open-vocabulary targets carry a ``"<new>"`` entry for the mass
of values never seen.

* W0 ``GlobalFrequency``      -- outcome frequency, no conditioning.
* W1 ``ActionFrequency``      -- the strong baseline: frequency with backoff (action key + arg-name pattern -> action
                                 key -> method+service -> global), interpolation strengths tuned by prequential log
                                 loss on the training sequence.
* W2 ``StateActionModel``     -- W1's log-odds as an offset plus an L2-regularised logistic model over episode
                                 context features (identifier provenance, connectivity seen in the episode, previous
                                 identical call, route discovery, ...). Reduces to W1 when context carries nothing.
* W3 ``RelationalRules``      -- typed relational rules ``when f=v [and g=u] then err|ok`` induced deterministically
                                 with support / confidence / gain-over-W1 thresholds; abstains when no rule fires.
* W4 ``Compositional``        -- W3 where a rule fires, W2 otherwise; multi-step prediction by rolling the context
                                 forward over the outcomes of the intermediate steps; write effects by composition.
* W5 ``WMWrapper``            -- the existing ``swm2.wm.WorldModel`` (sleeping-experts mixture over its rule
                                 hypotheses + its frequency baseline, EnumerativeProposer), unchanged.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable, Sequence

import numpy as np

from .context import (EpisodeContext, auth_app, body_fields, family_of, method_of, obs_keys, service_of, soql_object,
                      unit_of)
from .data import Step, arg_pattern


class _Abstain:
    def __repr__(self) -> str:
        return "ABSTAIN"

    def __bool__(self) -> bool:
        return False


ABSTAIN = _Abstain()
NEW = "<new>"
TARGETS = ("status", "status_detail", "shape")
EPS = 1e-6


def target_value(step: Step, target: str) -> Any:
    if target == "status":
        return step.status
    if target == "status_detail":
        return step.status_detail
    if target == "shape":
        return step.shape
    raise KeyError(target)


def clip(p: float, lo: float = EPS) -> float:
    return min(1.0 - lo, max(lo, p))


def logit(p: float) -> float:
    p = clip(p)
    return math.log(p / (1.0 - p))


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def levels_for(action: str, args: dict[str, Any]) -> tuple[tuple, ...]:
    """Backoff keys, coarse to fine: method+service, action key, action key + argument-name pattern."""
    return ((method_of(action, args), service_of(action, args)), (action,), (action, arg_pattern(args)))


def episodes_of(steps: Iterable[Step]) -> list[list[Step]]:
    out: list[list[Step]] = []
    for s in steps:
        if out and out[-1][0].episode == s.episode:
            out[-1].append(s)
        else:
            out.append([s])
    return out


# ====================================================================================== frequency with backoff
class FreqBackoff:
    """Categorical frequency estimator with hierarchical interpolation.

    Level 0 is global: ``p0(v) = (c0[v] + prior(v)) / (n0 + 1)``; a closed vocabulary spreads the unit prior mass
    uniformly on its values, an open one on the values seen plus ``<new>``. Level l >= 1:
    ``p_l(v) = (c_l[v] + m_l * p_{l-1}(v)) / (n_l + m_l)`` -- with no data at a level the estimate is the parent's.

    ``tune()`` picks the strengths ``m_l`` on a grid by the log loss of the sequence added so far, each item scored
    with counts that preceded it: all earlier items (``blocked=False``: the right objective for online use, where
    the earlier steps of the running episode are known) or only the items of earlier groups/episodes
    (``blocked=True``: the right objective for a frozen model applied to new episodes). Either way no item is
    scored with its own outcome.
    """

    GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)

    def __init__(self, n_levels: int, closed: Sequence[str] | None = None, strengths: Sequence[float] | None = None,
                 tune: bool = True, blocked: bool = False) -> None:
        self.n_levels = n_levels
        self.closed = tuple(closed) if closed else None
        self.m = list(strengths) if strengths is not None else [3.0] * n_levels
        self.auto = tune and n_levels > 0
        self.blocked = blocked
        self.glob: Counter = Counter()
        self.n0 = 0
        self.tabs: list[dict[tuple, Counter]] = [defaultdict(Counter) for _ in range(n_levels)]
        self.tot: list[Counter] = [Counter() for _ in range(n_levels)]
        self._hist: list[tuple] = []  # (p0_true, (c_true, n) per level) at the time each item was added
        self._tuned_at = 0
        self._group: Any = None  # current group and its own contribution to the counts (blocked mode)
        self._dc: list[Counter] = [Counter() for _ in range(n_levels)]
        self._dn: list[Counter] = [Counter() for _ in range(n_levels)]
        self._d0: Counter = Counter()
        self._d0n = 0

    # -- estimates
    def _p0(self, v: str, held_out: bool = False) -> float:
        c, n = self.glob.get(v, 0), self.n0
        if held_out:
            c, n = c - self._d0.get(v, 0), n - self._d0n
        if self.closed:
            return (c + 1.0 / len(self.closed)) / (n + 1.0)
        return (c + 1.0 / (len(self.glob) + 1)) / (n + 1.0)

    def values(self) -> list[str]:
        return list(self.closed) if self.closed else list(self.glob) + [NEW]

    def _cn(self, lvl: int, key: tuple, v: str, held_out: bool) -> tuple[int, int]:
        n = self.tot[lvl].get(key, 0)
        c = self.tabs[lvl][key].get(v, 0) if n else 0
        if held_out and n:
            n -= self._dn[lvl].get(key, 0)
            c -= self._dc[lvl].get((key, v), 0)
        return c, n

    def dist(self, keys: Sequence[tuple], held_out: bool = False) -> dict[str, float]:
        """``held_out``: leave the current group's own items out of the counts (training-time estimates of a
        blocked model)."""
        held_out = held_out and self.blocked
        p = {v: self._p0(v if v != NEW else "\0<never>", held_out) for v in self.values()}
        for lvl in range(min(self.n_levels, len(keys))):
            key = keys[lvl]
            n = self.tot[lvl].get(key, 0)
            if held_out:
                n -= self._dn[lvl].get(key, 0)
            if not n:
                continue
            m = self.m[lvl]
            p = {v: (self._cn(lvl, key, v, held_out)[0] + m * pv) / (n + m) for v, pv in p.items()}
        return p

    def depth(self, keys: Sequence[tuple], held_out: bool = False) -> int:
        """Deepest level with data (0 = only global)."""
        held_out = held_out and self.blocked
        d = 0
        for lvl in range(min(self.n_levels, len(keys))):
            n = self.tot[lvl].get(keys[lvl], 0) - (self._dn[lvl].get(keys[lvl], 0) if held_out else 0)
            if n:
                d = lvl + 1
        return d

    def n_at(self, keys: Sequence[tuple]) -> int:
        """Support at the deepest level with data."""
        d = self.depth(keys)
        return self.tot[d - 1][keys[d - 1]] if d else self.n0

    # -- updates
    def add(self, keys: Sequence[tuple], value: str, group: Any = None) -> None:
        if self.blocked and group != self._group:
            self._group = group
            self._dc = [Counter() for _ in range(self.n_levels)]
            self._dn = [Counter() for _ in range(self.n_levels)]
            self._d0, self._d0n = Counter(), 0
        if self.auto:
            ho = self.blocked
            seen = self.closed is not None or value in self.glob
            row = [self._p0(value if seen else "\0<never>", ho)]
            for lvl in range(self.n_levels):
                row.append(self._cn(lvl, keys[lvl], value, ho))
            self._hist.append(tuple(row))
        self.glob[value] += 1
        self.n0 += 1
        if self.blocked:
            self._d0[value] += 1
            self._d0n += 1
        for lvl in range(self.n_levels):
            self.tabs[lvl][keys[lvl]][value] += 1
            self.tot[lvl][keys[lvl]] += 1
            if self.blocked:
                self._dc[lvl][(keys[lvl], value)] += 1
                self._dn[lvl][keys[lvl]] += 1

    def due(self) -> bool:
        n = len(self._hist)
        return self.auto and n >= 30 and n >= self._tuned_at * 1.25 + 1

    def tune(self) -> list[float]:
        if not self.auto or len(self._hist) < 30:
            return self.m
        h = self._hist
        p0 = np.array([r[0] for r in h])
        c = np.array([[r[1 + lvl][0] for lvl in range(self.n_levels)] for r in h], dtype=float)
        n = np.array([[r[1 + lvl][1] for lvl in range(self.n_levels)] for r in h], dtype=float)

        def loss(m: Sequence[float]) -> float:
            p = p0.copy()
            for lvl in range(self.n_levels):
                p = (c[:, lvl] + m[lvl] * p) / (n[:, lvl] + m[lvl])
            return float(-np.log(np.clip(p, 1e-9, 1.0)).mean())

        m = list(self.m)
        best = loss(m)
        for _ in range(3):
            for lvl in range(self.n_levels):
                for g in self.GRID:
                    cand = m[:lvl] + [g] + m[lvl + 1:]
                    val = loss(cand)
                    if val < best - 1e-12:
                        best, m = val, cand
        self.m = m
        self._tuned_at = len(h)
        return m


# ====================================================================================== base class
class Predictor:
    name = "?"
    targets: tuple[str, ...] = ("status",)

    def __init__(self, blocked: bool = True) -> None:
        """``blocked``: the predictor will be used frozen on new episodes (training-time estimates and tuning leave
        the running episode out); False: it will be used online/prequentially."""
        self.blocked = blocked
        self.reset()

    def reset(self) -> None:
        self.effects = FreqBackoff(0, closed=("y", "n"))
        self.n_fit = 0

    # -- training
    def fit(self, transitions: Iterable[Step]) -> "Predictor":
        """Train from scratch on whole episodes of past transitions (time order)."""
        self.reset()
        for ep in episodes_of(transitions):
            ctx = EpisodeContext()
            for s in ep:
                self.update(s, ctx)
                ctx.observe(s.action, s.args, s.status == "ok", s.obs)
        self.finalize()
        return self

    def update(self, step: Step, context: EpisodeContext | None = None) -> None:
        self.n_fit += 1

    def finalize(self) -> None:
        """Bring lazily trained parts up to date (called by ``fit``; ``predict_proba`` also does it when due)."""

    # -- prediction
    def predict_proba(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                      target: str = "status") -> Any:
        raise NotImplementedError

    def p_err(self, context: EpisodeContext | None, action: str, args: dict[str, Any]) -> float | None:
        d = self.predict_proba(context, action, args, "status")
        return None if d is ABSTAIN else float(d.get("err", 0.0))

    def predict_sequence(self, context: EpisodeContext | None, calls: Sequence[tuple[str, dict[str, Any]]]
                         ) -> dict[str, Any]:
        """Outcome of a planned sequence given only the state before its first call. Default: every call is
        predicted from the same (stale) context and the calls are treated as independent."""
        ps = [self.p_err(context, a, x) for a, x in calls]
        if any(p is None for p in ps):
            return {"p_err": ps, "p_all_ok": None, "p_prefix_ok": [None] * len(ps)}
        prefix = [float(x) for x in np.cumprod([1.0 - p for p in ps])]
        return {"p_err": ps, "p_all_ok": prefix[-1] if prefix else 1.0, "p_prefix_ok": prefix}

    # -- write effects: P(a later read of the written entity shows the written value)
    def effect_keys(self, action: str, args: dict[str, Any], field: str) -> tuple[tuple, ...]:
        return ()

    def update_effect(self, context: EpisodeContext | None, action: str, args: dict[str, Any], field: str,
                      visible: bool, write_ok: bool, group: Any = None) -> None:
        self.effects.add(self.effect_keys(action, args, field), "y" if visible else "n", group)

    def finalize_effects(self) -> None:
        self.effects.tune()

    def predict_effect(self, context: EpisodeContext | None, action: str, args: dict[str, Any], field: str) -> Any:
        if self.effects.n0 == 0:
            return ABSTAIN
        return self.effects.dist(self.effect_keys(action, args, field))


# ====================================================================================== W0 / W1
class GlobalFrequency(Predictor):
    """W0: outcome frequency over all past transitions."""

    name = "W0"
    targets = TARGETS
    n_levels = 0

    def reset(self) -> None:
        super().reset()
        self.tabs = {t: FreqBackoff(self.n_levels, closed=("ok", "err") if t == "status" else None,
                                    blocked=self.blocked) for t in TARGETS}
        self.effects = FreqBackoff(self.n_effect_levels(), closed=("y", "n"), blocked=True)

    def n_effect_levels(self) -> int:
        return 0

    def keys(self, action: str, args: dict[str, Any]) -> tuple[tuple, ...]:
        return ()

    def update(self, step: Step, context: EpisodeContext | None = None) -> None:
        self.n_fit += 1
        keys = self.keys(step.action, step.args)
        for t, tab in self.tabs.items():
            tab.add(keys, target_value(step, t), step.episode)

    def finalize(self) -> None:
        for tab in self.tabs.values():
            tab.tune()
        self.effects.tune()

    def predict_proba(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                      target: str = "status") -> Any:
        tab = self.tabs.get(target)
        if tab is None or tab.n0 == 0:
            return ABSTAIN  # nothing observed yet
        if tab.due():
            tab.tune()
        return tab.dist(self.keys(action, args))


class ActionFrequency(GlobalFrequency):
    """W1: action(+argument-pattern)-conditioned frequency with backoff. The strong baseline."""

    name = "W1"
    n_levels = 3

    def keys(self, action: str, args: dict[str, Any]) -> tuple[tuple, ...]:
        return levels_for(action, args)

    def n_effect_levels(self) -> int:
        return 3

    def effect_keys(self, action: str, args: dict[str, Any], field: str) -> tuple[tuple, ...]:
        return ((method_of(action, args), service_of(action, args)), (action,), (action, field))

    def support(self, action: str, args: dict[str, Any]) -> tuple[int, int]:
        """(deepest backoff level with data: 3 = action key + arg pattern ... 0 = global only, its support)."""
        tab = self.tabs["status"]
        keys = self.keys(action, args)
        return tab.depth(keys), tab.n_at(keys)


# ====================================================================================== shared training state
class Knowledge:
    """What training transitions say about routes, objects, schemas and services (all counts are of the past)."""

    def __init__(self) -> None:
        self.key: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # action key -> [n ok, n err]
        self.qobj: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # SOQL object -> [n ok, n err]
        self.schema: dict[str, set[str]] = defaultdict(set)  # collection -> object keys seen in ok GETs
        self.unit_err: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # unit -> [n auth errors, n other errors]
        self.err_kinds = [0, 0]
        self.ok_keys_by_unit: dict[str, Counter] = defaultdict(Counter)
        self._group: Any = None  # the running episode's own contribution (left out of training-time features)
        self._dkey: dict[str, list[int]] = {}
        self._dqobj: dict[str, list[int]] = {}

    @staticmethod
    def _state(c: list[int] | None) -> str:
        if not c or not (c[0] or c[1]):
            return "new"
        return "ok" if not c[1] else ("err" if not c[0] else "mixed")

    @staticmethod
    def _minus(c: list[int] | None, d: list[int] | None) -> list[int] | None:
        return c if (c is None or d is None) else [c[0] - d[0], c[1] - d[1]]

    def features(self, action: str, args: dict[str, Any], context: EpisodeContext | None,
                 held_out: bool = False) -> dict[str, str]:
        kc = self.key.get(action)
        f = {"key_tr": self._state(self._minus(kc, self._dkey.get(action)) if held_out else kc)}
        obj = soql_object(args)
        if obj is not None:
            qc = self.qobj.get(obj)
            f["qobj_tr"] = self._state(self._minus(qc, self._dqobj.get(obj)) if held_out else qc)
        if "/" in action and method_of(action, args) in ("post", "patch", "put"):
            fields = body_fields(args)
            fam = family_of(action)
            known = set(self.schema.get(fam, ()))
            if context is not None:
                known |= context.schema.get(fam, set())
            if fields:
                f["body_tr"] = "noschema" if not known else ("known" if all(x in known for x in fields) else "unknown")
        return f

    def add(self, step: Step) -> None:
        ok = step.status == "ok"
        if step.episode != self._group:
            self._group, self._dkey, self._dqobj = step.episode, {}, {}
        self.key[step.action][0 if ok else 1] += 1
        self._dkey.setdefault(step.action, [0, 0])[0 if ok else 1] += 1
        obj = soql_object(step.args)
        if obj is not None:
            self.qobj[obj][0 if ok else 1] += 1
            self._dqobj.setdefault(obj, [0, 0])[0 if ok else 1] += 1
        if "/" not in step.action:
            return
        unit = unit_of(step.action)
        if ok:
            self.ok_keys_by_unit[unit][step.action] += 1
            if method_of(step.action, step.args) == "get":
                self.schema[family_of(step.action)].update(obs_keys(step.obs))
        else:
            i = 0 if auth_app(step.obs) else 1
            self.unit_err[unit][i] += 1
            self.err_kinds[i] += 1

    def p_auth_given_err(self, action: str) -> float:
        """P(an error of this call is a not-connected error), unit estimate shrunk to the global share."""
        g = (self.err_kinds[0] + 0.5) / (sum(self.err_kinds) + 1.0)
        a, o = self.unit_err.get(unit_of(action), (0, 0)) if "/" in action else (0, 0)
        return (a + g) / (a + o + 1.0)


class Contextual(Predictor):
    """Shared training pass of the context-conditioned predictors: an online W1, the ``Knowledge`` of the past and,
    for every training transition, its features and W1's prequential (out-of-sample) P(err) at that moment."""

    refit_growth = 1.1  # retrain when the number of training episodes grew by this factor (1.0 = every episode)

    def reset(self) -> None:
        super().reset()
        self.w1 = ActionFrequency(blocked=self.blocked)
        self.kb = Knowledge()
        self.rows: list[tuple[dict[str, str], float, int, str]] = []  # (features, W1 preq P(err), y_err, episode)
        self._episodes = 0
        self._last_episode: str | None = None
        self._trained_at = -1
        self.shape_tab = FreqBackoff(4, closed=None, blocked=self.blocked)

    def features(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                 held_out: bool = False) -> dict[str, str]:
        """``held_out`` (training rows of a blocked model): what training says is taken without the running
        episode, as it will be for a test episode."""
        f = dict(context.features(action, args)) if context is not None else {"method": method_of(action, args)}
        f.update(self.kb.features(action, args, context, held_out))
        f["w1_level"] = str(self.w1.tabs["status"].depth(levels_for(action, args), held_out))
        return f

    def _w1_err(self, action: str, args: dict[str, Any], held_out: bool = False) -> float:
        tab = self.w1.tabs["status"]
        if tab.n0 == 0:
            return 0.5
        if tab.due():
            tab.tune()
        return float(tab.dist(levels_for(action, args), held_out)["err"])

    def update(self, step: Step, context: EpisodeContext | None = None) -> None:
        self.n_fit += 1
        if step.episode != self._last_episode:
            self._episodes += 1
            self._last_episode = step.episode
        if self.blocked and self.kb._group != step.episode:  # a new episode: nothing of it is in the counts yet
            self.kb._group, self.kb._dkey, self.kb._dqobj = step.episode, {}, {}
        feats = self.features(context, step.action, step.args, held_out=self.blocked)
        self.rows.append((feats, self._w1_err(step.action, step.args, held_out=self.blocked),
                          int(step.status != "ok"), step.episode))
        self.shape_tab.add(self._shape_keys(step.action, step.args, step.status), step.shape, step.episode)
        self.w1.update(step, context)
        self.kb.add(step)

    @staticmethod
    def _shape_keys(action: str, args: dict[str, Any], status: str) -> tuple[tuple, ...]:
        lv = levels_for(action, args)
        return ((status,), (status,) + lv[0], (status,) + lv[1], (status,) + lv[2])

    def _due(self) -> bool:
        if self._trained_at < 0:
            return True
        return self._episodes > self._trained_at and self._episodes >= self._trained_at * self.refit_growth

    def finalize(self) -> None:
        self.w1.finalize()
        self.shape_tab.tune()
        self._train()
        self._trained_at = self._episodes

    def _train(self) -> None:
        raise NotImplementedError

    def _ensure(self) -> None:
        if self.rows and self._due():
            # train on completed episodes only when called mid-episode: rows of the current episode stay out until
            # the next refit (their features are complete, but refitting inside an episode is not needed)
            self._train()
            self._trained_at = self._episodes

    def _status(self, context: EpisodeContext | None, action: str, args: dict[str, Any]) -> Any:
        raise NotImplementedError

    def predict_proba(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                      target: str = "status") -> Any:
        if not self.rows:
            return ABSTAIN
        self._ensure()
        if target == "status":
            return self._status(context, action, args)
        if target == "shape":
            st = self._status(context, action, args)
            if st is ABSTAIN:
                return ABSTAIN
            if self.shape_tab.due():
                self.shape_tab.tune()
            out: dict[str, float] = defaultdict(float)
            for s, ps in st.items():
                for v, pv in self.shape_tab.dist(self._shape_keys(action, args, s)).items():
                    out[v] += ps * pv
            return dict(out)
        return ABSTAIN

    def predict_effect(self, context: EpisodeContext | None, action: str, args: dict[str, Any], field: str) -> Any:
        return ABSTAIN  # write effects are not modelled at this rung (W4 composes them)


# ====================================================================================== W2
def _fit_logistic(x: np.ndarray, off: np.ndarray, y: np.ndarray, lam: float, iters: int = 30) -> np.ndarray:
    """Newton's method for logistic regression with an offset and an L2 penalty (column 0 = bias, penalised at
    lam / 10)."""
    n, d = x.shape
    w = np.zeros(d)
    pen = np.full(d, lam)
    pen[0] = lam / 10.0
    for _ in range(iters):
        z = np.clip(off + x @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        g = x.T @ (p - y) + pen * w
        h = (x * (p * (1 - p))[:, None]).T @ x + np.diag(pen)
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            break
        w = w - step
        if float(np.abs(step).max()) < 1e-7:
            break
    return w


class StateActionModel(Contextual):
    """W2: P(err | state, action) = sigmoid(logit(W1) + b + w . x(context features))."""

    name = "W2"
    targets = ("status", "shape")
    LAMS = (1.0, 3.0, 10.0, 30.0, 100.0)
    CROSS = ("auth", "okcall", "ids", "path_last", "discovered", "call_prev", "key_prev", "key_tr")

    def reset(self) -> None:
        super().reset()
        self.index: dict[str, int] = {}
        self.w = np.zeros(1)
        self.lam = 10.0

    @classmethod
    def tokens(cls, f: dict[str, str]) -> list[str]:
        rw = "r" if f.get("method") in ("get", "search", "b64") else "w"
        out = [f"{k}={v}" for k, v in f.items()]
        out += [f"{rw}&{k}={f[k]}" for k in cls.CROSS if k in f]
        return out

    def _matrix(self, rows: Sequence[tuple], index: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.zeros((len(rows), len(index) + 1))
        x[:, 0] = 1.0
        for i, (f, _p, _y, _e) in enumerate(rows):
            for tok in self.tokens(f):
                j = index.get(tok)
                if j is not None:
                    x[i, j + 1] = 1.0
        off = np.array([logit(clip(r[1], 1e-4)) for r in rows])
        y = np.array([float(r[2]) for r in rows])
        return x, off, y

    def _train(self) -> None:
        rows = self.rows
        counts = Counter(tok for r in rows for tok in self.tokens(r[0]))
        index = {tok: i for i, tok in enumerate(sorted(t for t, c in counts.items() if c >= 2))}
        x, off, y = self._matrix(rows, index)
        lam = self.lam
        if len(rows) >= 200:
            # blocked validation: the last 30% of the training episodes choose the penalty; then refit on all
            order: dict[str, int] = {}
            for r in rows:
                order.setdefault(r[3], len(order))
            cut = int(len(order) * 0.7)
            tr = np.array([order[r[3]] < cut for r in rows])
            if cut >= 1 and y[~tr].sum() >= 3 and y[tr].sum() >= 3:
                best = None
                for cand in self.LAMS:
                    w = _fit_logistic(x[tr], off[tr], y[tr], cand)
                    p = np.clip(1.0 / (1.0 + np.exp(-np.clip(off[~tr] + x[~tr] @ w, -30, 30))), 1e-6, 1 - 1e-6)
                    ll = float(-(y[~tr] * np.log(p) + (1 - y[~tr]) * np.log(1 - p)).mean())
                    if best is None or ll < best[0] - 1e-9:
                        best = (ll, cand)
                # the unadjusted W1 offset is a candidate too: keep the model only if it validates better
                p0 = np.clip(1.0 / (1.0 + np.exp(-off[~tr])), 1e-6, 1 - 1e-6)
                ll0 = float(-(y[~tr] * np.log(p0) + (1 - y[~tr]) * np.log(1 - p0)).mean())
                lam = best[1] if best[0] < ll0 else 1e6
        self.lam = lam
        self.index = index
        self.w = _fit_logistic(x, off, y, lam) if lam < 1e6 else np.zeros(len(index) + 1)

    def _status(self, context: EpisodeContext | None, action: str, args: dict[str, Any]) -> Any:
        f = self.features(context, action, args)
        z = logit(clip(self._w1_err(action, args), 1e-4)) + float(self.w[0])
        for tok in self.tokens(f):
            j = self.index.get(tok)
            if j is not None:
                z += float(self.w[j + 1])
        p = clip(sigmoid(z), 1e-4)
        return {"ok": 1.0 - p, "err": p}

    def weights(self, k: int = 15) -> list[tuple[str, float]]:
        inv = sorted(((tok, float(self.w[j + 1])) for tok, j in self.index.items()), key=lambda t: -abs(t[1]))
        return [(t, round(w, 3)) for t, w in inv[:k]]


# ====================================================================================== W3
def wilson_lower(k: int, n: int, z: float = 1.645) -> float:
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


class Rule:
    __slots__ = ("when", "then", "n", "k", "p", "lb", "gain")

    def __init__(self, when: tuple[tuple[str, str], ...], then: str, n: int, k: int, gain: float) -> None:
        self.when, self.then, self.n, self.k, self.gain = when, then, n, k, gain
        self.p = (k + 1.0) / (n + 2.0)  # Laplace estimate of P(then | when)
        self.lb = wilson_lower(k, n)

    def text(self) -> str:
        return "when " + " and ".join(f"{a}={b}" for a, b in self.when) + f" then {self.then}"

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.text(), "support": self.n, "hits": self.k, "p": round(self.p, 4),
                "wilson_lb": round(self.lb, 4), "gain_nats_vs_W1": round(self.gain, 3)}


class RelationalRules(Contextual):
    """W3: deterministic induction of typed relational rules.

    Candidates are conjunctions of one or two relational literals over the entities of a call (its service unit,
    route, identifiers, body fields, its own earlier occurrences), e.g. ``auth=unit`` ("the service unit answered
    401 not-connected earlier in this episode"), ``path_last=family and method=get`` ("item GET on an id returned by
    that collection"), ``body_tr=unknown and method=patch`` ("PATCH with a field outside the schema seen for the
    entity"), ``call_prev=err`` ("the identical call failed before"). A rule ``when ... then err`` is kept when it has
    ``min_support`` training cases, a Laplace confidence >= ``min_conf`` and a Wilson lower bound >= ``min_lb``, and
    when it beats W1's prequential log likelihood on its own cases by ``min_gain`` nats. ``then ok`` rules are kept
    only where they overrule W1 (mean W1 P(err) on their cases >= ``ok_override``).

    At prediction time the rules that match are tried most specific first, then most confident. A rule is vetoed
    when the call also matches a two-literal condition sharing a literal with the rule (with ``min_support``
    training cases) under which the rule's outcome is credibly rarer than the rule claims (Wilson upper bound below
    the rule's lower bound): a coarse rule does not speak for a sub-case the data contradicts. No rule left ->
    ABSTAIN.
    """

    name = "W3"
    targets = ("status", "shape")
    SINGLE_ONLY = ("errs", "prev", "prev_svc", "w1_level")

    def __init__(self, min_support: int = 4, min_conf: float = 0.75, min_lb: float = 0.5, min_gain: float = 1.0,
                 ok_conf: float = 0.9, ok_override: float = 0.2, blocked: bool = True) -> None:
        self.min_support, self.min_conf, self.min_lb, self.min_gain = min_support, min_conf, min_lb, min_gain
        self.ok_conf, self.ok_override = ok_conf, ok_override
        super().__init__(blocked)

    def reset(self) -> None:
        super().reset()
        self.rules: list[Rule] = []
        self._by_lit: dict[tuple[str, str], list[Rule]] = {}
        self._stat: dict[tuple, tuple[int, int]] = {}  # condition -> (n, n err), conditions with min_support

    def _train(self) -> None:
        stat: dict[tuple, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0])  # n, k_err, sum ll W1, sum W1 p_err
        for f, p1, y, _e in self.rows:
            p1 = clip(p1, 1e-4)
            ll = math.log(p1 if y else 1.0 - p1)
            items = sorted(f.items())
            pairable = [it for it in items if it[0] not in self.SINGLE_ONLY]
            cands: list[tuple] = [(it,) for it in items]
            cands += [(a, b) for i, a in enumerate(pairable) for b in pairable[i + 1:]]
            for c in cands:
                s = stat[c]
                s[0] += 1
                s[1] += y
                s[2] += ll
                s[3] += p1
        rules: list[Rule] = []
        self._stat = {}
        for when, (n, k, ll1, sp1) in stat.items():
            n, k = int(n), int(k)
            if n < self.min_support:
                continue
            self._stat[when] = (n, k)
            for then, hits, conf_min in (("err", k, self.min_conf), ("ok", n - k, self.ok_conf)):
                p = (hits + 1.0) / (n + 2.0)
                if p < conf_min or wilson_lower(hits, n) < self.min_lb:
                    continue
                if then == "ok" and sp1 / n < self.ok_override:
                    continue
                gain = hits * math.log(p) + (n - hits) * math.log(1.0 - p) - ll1
                if gain < self.min_gain:
                    continue
                rules.append(Rule(when, then, n, hits, gain))
        # drop a two-literal rule that a kept one-literal rule already covers with (almost) the same confidence
        singles = {(r.when[0], r.then): r for r in rules if len(r.when) == 1}
        kept = []
        for r in rules:
            if len(r.when) == 2 and any((lit, r.then) in singles and singles[(lit, r.then)].p >= r.p - 0.05
                                        for lit in r.when):
                continue
            kept.append(r)
        kept.sort(key=lambda r: (-len(r.when), -r.p, -r.n, r.text()))
        self.rules = kept
        self._by_lit = defaultdict(list)
        for r in kept:
            self._by_lit[r.when[0]].append(r)

    def firing(self, f: dict[str, str]) -> list[Rule]:
        out = []
        for lit in f.items():
            for r in self._by_lit.get(lit, ()):
                if all(f.get(a) == b for a, b in r.when):
                    out.append(r)
        out.sort(key=lambda r: (-len(r.when), -r.p, -r.n, r.text()))  # most specific, then most confident
        if not out:
            return out
        items = sorted(f.items())
        pairable = [it for it in items if it[0] not in self.SINGLE_ONLY]
        conds = [(it,) for it in items] + [(a, b) for i, a in enumerate(pairable) for b in pairable[i + 1:]]
        seen = [(c, self._stat[c]) for c in conds if len(c) == 2 and c in self._stat]

        def vetoed(r: Rule) -> bool:
            for c, (n, k) in seen:
                if c == r.when or not (c[0] in r.when or c[1] in r.when):
                    continue  # only conditions that narrow (or overlap) the rule's own condition can veto it
                hits = k if r.then == "err" else n - k
                if 1.0 - wilson_lower(n - hits, n) < r.lb:  # upper bound of P(then | condition) below the rule's
                    return True
            return False

        return [r for r in out if not vetoed(r)]

    def _status(self, context: EpisodeContext | None, action: str, args: dict[str, Any]) -> Any:
        fired = self.firing(self.features(context, action, args))
        if not fired:
            return ABSTAIN
        r = fired[0]
        p_err = clip(r.p if r.then == "err" else 1.0 - r.p, 1e-4)
        return {"ok": 1.0 - p_err, "err": p_err}

    def explain(self, context: EpisodeContext | None, action: str, args: dict[str, Any]) -> Rule | None:
        if not self.rows:
            return None
        self._ensure()
        fired = self.firing(self.features(context, action, args))
        return fired[0] if fired else None


# ====================================================================================== W4
class Compositional(Predictor):
    """W4: composition of the single-step models.

    * one step: W3's rule when one fires, W2 otherwise;
    * a sequence, from the state before its first call: the context is rolled forward over the possible outcomes
      of each intermediate call (ok / not-connected error / other error, weighted by the single-step model and the
      share of not-connected errors of the service unit), so e.g. "the first call to an unconnected service fails,
      hence so does the second" and "an id a pending list call will return is not unknown" are represented;
    * a write effect: P(write ok) x P(read shows the value | write ok, route, field) + P(write fails) x P(shows |
      failed).
    """

    name = "W4"
    targets = ("status", "shape")

    def __init__(self, w2: StateActionModel | None = None, w3: RelationalRules | None = None,
                 blocked: bool = True) -> None:
        self.w2 = w2 or StateActionModel(blocked)
        self.w3 = w3 or RelationalRules(blocked=blocked)
        super().__init__(blocked)

    def reset(self) -> None:
        super().reset()
        self.w2.reset()
        self.w3.reset()
        self.eff = {True: FreqBackoff(3, closed=("y", "n"), blocked=True), False: FreqBackoff(0, closed=("y", "n"))}

    @property
    def kb(self) -> Knowledge:
        return self.w2.kb

    def update(self, step: Step, context: EpisodeContext | None = None) -> None:
        self.n_fit += 1
        self.w2.update(step, context)
        self.w3.update(step, context)

    def finalize(self) -> None:
        self.w2.finalize()
        self.w3.finalize()
        for t in self.eff.values():
            t.tune()

    def predict_proba(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                      target: str = "status") -> Any:
        d = self.w3.predict_proba(context, action, args, target)
        if d is ABSTAIN:
            d = self.w2.predict_proba(context, action, args, target)
        return d

    def predict_sequence(self, context: EpisodeContext | None, calls: Sequence[tuple[str, dict[str, Any]]],
                         max_branches: int = 27) -> dict[str, Any]:
        if context is None or not calls:
            return super().predict_sequence(context, calls)
        branches: list[tuple[float, EpisodeContext, bool]] = [(1.0, context, True)]  # (weight, context, all ok)
        p_errs: list[float | None] = []
        prefix: list[float] = []
        for action, args in calls:
            nxt: list[tuple[float, EpisodeContext, bool]] = []
            pe = 0.0
            for w, ctx, allok in branches:
                p = self.p_err(ctx, action, args)
                if p is None:
                    return super().predict_sequence(context, calls)
                pe += w * p
                pa = self.kb.p_auth_given_err(action)
                for outcome, q in (("ok", 1.0 - p), ("auth", p * pa), ("err", p * (1.0 - pa))):
                    if w * q > 1e-6:
                        nxt.append((w * q, ctx.assume(action, args, outcome), allok and outcome == "ok"))
            p_errs.append(pe)
            nxt.sort(key=lambda b: -b[0])
            nxt = nxt[:max_branches]
            z = sum(b[0] for b in nxt) or 1.0
            branches = [(w / z, c, a) for w, c, a in nxt]
            prefix.append(float(sum(w for w, _c, a in branches if a)))
        return {"p_err": p_errs, "p_all_ok": prefix[-1], "p_prefix_ok": prefix}

    def effect_keys(self, action: str, args: dict[str, Any], field: str) -> tuple[tuple, ...]:
        return ((method_of(action, args), service_of(action, args)), (action,), (action, field))

    def finalize_effects(self) -> None:
        self.effects.tune()
        for t in self.eff.values():
            t.tune()

    def update_effect(self, context: EpisodeContext | None, action: str, args: dict[str, Any], field: str,
                      visible: bool, write_ok: bool, group: Any = None) -> None:
        self.effects.add((), "y" if visible else "n")
        self.eff[write_ok].add(self.effect_keys(action, args, field) if write_ok else (), "y" if visible else "n",
                               group)

    def predict_effect(self, context: EpisodeContext | None, action: str, args: dict[str, Any], field: str) -> Any:
        if self.effects.n0 == 0:
            return ABSTAIN
        p = self.p_err(context, action, args)
        if p is None:
            return ABSTAIN
        y_ok = self.eff[True].dist(self.effect_keys(action, args, field))["y"] if self.eff[True].n0 else \
            self.effects.dist(())["y"]
        y_err = self.eff[False].dist(())["y"] if self.eff[False].n0 else 0.5 * self.effects.dist(())["y"]
        y = (1.0 - p) * y_ok + p * y_err
        return {"y": y, "n": 1.0 - y}


# ====================================================================================== W5
class WMWrapper(Predictor):
    """W5: the existing ``swm2.wm.WorldModel`` behind the ladder interface, fed exactly as ``WMPlugin`` feeds it
    (features from ``EpisodeState``, outcome = status/shape/effects from ``classify_obs``, read-revealed effects
    amended onto the last write). ``predict_proba`` honours the model's own abstention; ``raw_proba`` returns its
    distribution regardless. ``status`` is the binary collapse of its status distribution (P(ok) vs the rest)."""

    name = "W5"
    targets = TARGETS

    def __init__(self, proposers: Any = "enum", config: Any = None, blocked: bool = True) -> None:
        self._proposers, self._config = proposers, config
        super().__init__(blocked)

    def predict_effect(self, context: EpisodeContext | None, action: str, args: dict[str, Any], field: str) -> Any:
        return ABSTAIN  # the wrapped model's effect targets are per-attribute values, not this read-back target

    def reset(self) -> None:
        super().reset()
        from swm2.envs.ab import ab_is_read
        from swm2.wm import EnumerativeProposer, WorldModel
        props = [EnumerativeProposer()] if self._proposers == "enum" else list(self._proposers or [])
        old = getattr(self, "wm", None)
        if old is not None:
            old.close()
        self.wm = WorldModel(proposers=props, config=self._config, is_read=ab_is_read)
        self._states: dict[str, Any] = {}
        self._writes: dict[str, list[str]] = {}

    def _state_of(self, context: EpisodeContext | None) -> Any:
        from swm2.wm import EpisodeState
        if context is None:
            return EpisodeState(is_read=self.wm.is_read)
        key = f"wm_state_{id(self)}"
        st, n = context.aux.get(key, (None, 0))
        if st is None:
            st = EpisodeState(is_read=self.wm.is_read)
        for action, args, _ok, obs in context.history[n:]:
            st.observe(action, args, obs)
        context.aux[key] = (st, len(context.history))
        return st

    def update(self, step: Step, context: EpisodeContext | None = None) -> None:
        from swm2.wm import Transition, classify_obs
        self.n_fit += 1
        st = self._state_of(context) if context is not None else self._states.setdefault(step.episode, None)
        if st is None:
            from swm2.wm import EpisodeState
            st = self._states[step.episode] = EpisodeState(is_read=self.wm.is_read)
        q = st.query(step.action, step.args)
        status, shape, _ = classify_obs(step.obs)
        outcome: dict[str, Any] = {"status": status, "shape": shape}
        effects = st.observe(step.action, step.args, step.obs)
        if context is not None:  # contract: the caller observes this step into the context right after ``update``;
            context.aux[f"wm_state_{id(self)}"] = (st, len(context.history) + 1)  # do not replay it into the state
        is_read = self.wm.is_read(step.action)
        writes = self._writes.setdefault(step.episode, [])
        if effects and is_read and writes:
            self.wm.amend(writes[-1], effects)
        elif effects:
            outcome.update(effects)
        tid = f"wmeval:{step.episode}:{step.step}:{self.n_fit}"
        tr = Transition(id=tid, episode=step.episode, step=step.step, action=step.action, args=dict(step.args or {}),
                        pre=q.pre, outcome=outcome, t=q.t, obs=step.obs[:300], env="wmeval", source={"source": "log"})
        if not is_read:
            writes.append(tid)
        self.wm.observe(tr)

    def _tp(self, context: EpisodeContext | None, action: str, args: dict[str, Any], target: str) -> Any:
        st = self._state_of(context)
        wt = "status" if target in ("status", "status_detail") else target
        if context is None:
            q = st.query(action, args)
        else:  # the query features of one candidate call in one context state are computed once
            key = f"wm_query_{id(self)}"
            memo = context.aux.get(key)
            if memo is None or memo[0] != len(context.history) or memo[1] != action or memo[2] is not args:
                memo = context.aux[key] = (len(context.history), action, args, st.query(action, args))
            q = memo[3]
        return self.wm.predict(q, [wt]).targets[wt]

    def _dist(self, tp: Any, target: str) -> Any:
        from swm2.wm.records import unkey
        if not tp.dist or not tp.has_value:
            return ABSTAIN
        z = sum(tp.dist.values()) or 1.0
        if target == "status":
            p_ok = sum(v for k, v in tp.dist.items() if k != NEW and unkey(k) == "ok") / z
            return {"ok": p_ok, "err": 1.0 - p_ok}
        return {(NEW if k == NEW else unkey(k)): v / z for k, v in tp.dist.items()}

    def predict_proba(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                      target: str = "status") -> Any:
        tp = self._tp(context, action, args, target)
        return ABSTAIN if tp.abstained else self._dist(tp, target)

    def raw_proba(self, context: EpisodeContext | None, action: str, args: dict[str, Any],
                  target: str = "status") -> Any:
        return self._dist(self._tp(context, action, args, target), target)

    def n_hypotheses(self) -> int:
        return len(self.wm.live())


def ladder(with_w5: bool = True, online: bool = False) -> list[Predictor]:
    """W0..W5. ``online=False``: predictors meant to be fitted and then applied frozen to new episodes;
    ``online=True``: predictors meant to be updated after every transition (prequential use)."""
    b = not online
    out: list[Predictor] = [GlobalFrequency(b), ActionFrequency(b), StateActionModel(b), RelationalRules(blocked=b),
                            Compositional(blocked=b)]
    if with_w5:
        out.append(WMWrapper(blocked=b))
    if online:  # retrain the context models at every episode boundary
        for p in (out[2], out[3], out[4].w2, out[4].w3):
            p.refit_growth = 1.0
    return out
