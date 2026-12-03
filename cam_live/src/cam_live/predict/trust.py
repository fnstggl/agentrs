"""cam_live.predict.trust — how acquired intelligence earns influence (workstream LA; operator amendments
2026-11-29b addendum "learning-to-action" and 2026-11-29c sections 2-5).

The rule ``backbone_prior`` gave CAM's learned score a weight fitted only on final verified progress, which was 0 in
every reading of live attempt 4, so the weight stayed 0 (circular: no influence without evidence, no evidence without
influence). This module replaces that single global gate by four separable pieces, each driven by outcomes that are
observed after (almost) every decision:

1. **Local predictive calibration** (:class:`LocalCalibrator`). Every prediction CAM registers before acting (the
   prediction registry's records of the chosen candidate) is scored, when its outcome is observed, against a
   *conservative reference forecaster* of the same outcome family that knows the family's running level and spread
   but nothing about the candidate (the shrinkage target the decision uses when the prediction is not trusted). The
   reliability of a context (outcome family x operation x latent region) is the posterior probability, in a Bayes
   mixture of "the model forecasts better" and "the reference is the true forecaster", that the model is the better
   one. To let a model that improves recover from its early losses, the model's evidence is a mixture over restart
   times 1, 2, 4, 8, ... (:class:`StartMixture`). Local reliability is shrunk toward its parent context with a pseudo-
   count. Count, copy-last and hierarchical-count baselines are scored alongside (diagnostics: does the neural
   prediction beat simple heuristics?), never used as the gate's reference.

   Bound (null: the reference is the true predictive distribution of every outcome, given the past): the model's
   mass A_t = sum_j q_j prod_{i >= s_j} LR_i + (unstarted mass) is a nonnegative martingale with A_0 = pi0, so for one
   context and every threshold tau, P(exists t: rho_t >= tau) <= pi0 (1 - tau) / ((1 - pi0) tau) (Ville). The
   shrunk reliability of a context is a convex combination of its <= 3 levels, hence the same bound x 3.

2. **Goal relevance, separately** (:class:`RelevanceCheck`). A family enters the action value Q only with a relevance
   coefficient r_f: 1 for an outcome the environment declares attributed to the objective metric (``goal_relevant``),
   0 otherwise. Its consistency with the independent verifier is checked on the verifier's sparse signed readings of
   the objective metric (Bayesian regression of each reading's change on the family's realised consequences in the
   segment); until that check passes, the family's influence is capped at the initial KL budget (bounded influence
   for an unvalidated proxy); a family the check contradicts gets r_f = 0. An accurate prediction of an irrelevant
   outcome therefore gets no authority however reliable it is.

3. **Bounded residual policy improvement** (:func:`kl_tilt`). With pi0 the backbone's preference over the authorized
   candidate set (``extras["prior_logp"]``),

       Q(a)  = sum_f r_f rho_f(ctx_a) (mu_f(a) - m_f)                 BMA predictive mean minus the shrinkage target
       U(a)  = sqrt(sum_f (r_f rho_f(ctx_a) sd_f(a))^2)               its epistemic part
       V(a)  = clip((Q(a) - kappa U(a)) / sigma_t, +-c)                sigma_t: historical scale of realised Q targets
       pi(a) ∝ pi0(a) exp(alpha V(a)),   alpha = max{alpha <= alpha_max : KL(pi || pi0) <= delta_t}

   KL(pi_alpha || pi0) is nondecreasing in alpha (d/dalpha = alpha Var_pi_alpha(V)), so alpha is found by bisection
   and KL(pi || pi0) <= delta_t holds exactly. sigma_t is a recency-weighted RMS with prior pseudo-observations, never
   the candidate set's spread, so tiny differences stay tiny. delta_t = delta_0 * clip(W+_t, 1, delta_max / delta_0)
   / max(1, W-_t), W+- the wealth of the off-policy tests below: under the null "the learned policy is never better
   than pi0", P(exists t: delta_t >= c delta_0) <= 1 / c.

4. **Explicit experimental policy** (:class:`ExperimentBudget`). On a budgeted share of eligible decisions (config
   ``la.experiments``; a task may forbid it with ``data_permissions["experiments"] = False``) the decision is a
   randomised comparison between CAM's raw knowledge and the prior: pi_X ∝ pi0 exp(alpha_X V_X) with V_X a posterior
   sample of the untrusted (rho = 1) predictions (posterior sampling), within KL budget delta_X, and the action is
   drawn from (pi_X + pi0) / 2 — exact propensities, authorized candidates only (the candidate set is what the
   proposer offered from the permitted tools; execution goes through the runtime's policy service unchanged).
   Budget: n_exp(n) <= rate_max * n + 1 for every n (hard cap); the rate decays as 1 / W-_X when the raw knowledge is
   shown to choose worse than the prior.

Off-policy evidence (:class:`PolicyComparison`): for every decision with behaviour probabilities p_b (the recorded
selection probabilities), a target policy pi_T and the prior pi0, x_t = (pi_T(a_t) - pi0(a_t)) / p_b(a_t) * y~_t / B_t
with B_t = max_a |pi_T(a) - pi0(a)| / p_b(a) (known before the outcome) and y~_t in [-1, 1] the realised goal
consequence in historical units; E[x_t | past] = (V_T - V_0)(s_t) / B_t, so a betting test supermartingale on x is
an anytime-valid test of "pi_T is better (worse) than pi0".

Nothing here names an action, a tool or a task; nothing consumes a reward.
"""
from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ..reward.validity import BettingTest

SECTION = "la"
LOG_LR_CLIP = 50.0


# ================================================================================================ configuration
@dataclasses.dataclass
class TrustConfig:
    """Section ``la`` of the configuration (rule ``calibrated_residual``)."""
    prior_trust: float = 0.05        # pi0 of the reliability mixture (prior probability the model forecasts better)
    grid: int = 12                   # restart times 1, 2, 4, ..., 2^(grid-1) of the reliability evidence
    shrink_n0: float = 8.0           # pseudo-count of a context's shrinkage toward its parent context
    region_bits: int = 3             # latent regions: signs of this many fixed random projections of z
    kl0: float = 0.1                 # initial KL budget per decision (nats; amendment: 0.05-0.1 as a hypothesis)
    kl_max: float = 1.0              # largest KL budget evidence can earn
    alpha_max: float = 4.0           # largest tilt (nats per historical sd)
    kappa_u: float = 0.5             # beta / alpha: penalty on epistemic uncertainty in the main policy
    adv_clip: float = 4.0            # |V| clip (historical sd)
    scale_prior_n: float = 4.0       # prior pseudo-observations of the historical scale (value scale_prior_sd)
    scale_prior_sd: float = 1.0
    scale_forget: float = 0.98
    y_clip: float = 3.0              # outcome transform of the off-policy tests: clip((y - mean) / (c sigma), -1, 1)
    bet_cap: float = 0.75            # bet cap of the off-policy tests (reward.validity.BettingTest's default)
    ope_dr: bool = False             # doubly robust increments with the per-operation running mean as control variate
                                     # (unbiased either way; measured slower than plain importance sampling when the
                                     # behaviour is the residual policy itself: 41 vs 37 decisions to reject, sim.)
    relevance_min_segments: int = 3  # verified segments before the relevance check can pass
    relevance_prior_sd: float = 1.0
    experiments: bool = False        # the explicit experimental pathway (arm D)
    exp_rate: float = 0.1            # share of eligible decisions (amendment: 5-15 %)
    exp_min_rate: float = 0.02
    exp_kl: float = 0.5              # KL budget of the experimental policy pi_X
    stale_refreshes: int = 400       # a pending decision whose outcomes never arrive is dropped after this many
    max_lag: int = 12                # ... or once this many later decisions were made (the tests apply in order)
    zero_point: str = "absolute"     # Q of an attributed family: "absolute" expected consequence (an action without a
                                     # goal-relevant outcome has 0) or "family" (relative to the family's mean)
    value_min_obs: int = 8           # decisions before an undeclared consequence's relevance can be validated
    interactions: bool = True        # also test / use undeclared binary families times the declared prediction
                                     # (default since Cwr2 / Cr2: without it p(ok) never earned relevance)
    relevance_kappa: float = 2.0     # an undeclared family is relevant when its coefficient's +-kappa sd excludes 0
    relevance_transfer: bool = False # relevance validated in earlier objectives is a shrunk, overturnable PRIOR in a
                                     # new one (``EarnedTrust.transfer_from``); influence from a prior alone is
                                     # capped at transfer_kl_factor x kl0 until the new objective's evidence agrees
    transfer_shrink: float = 0.5     # transferred means are multiplied by this ...
    transfer_inflate: float = 0.25   # ... and their sd inflated by this fraction of |mean| (dissimilarity)
    transfer_kappa: float = 1.0      # a family held on a transferred prior acts when 0 is outside +-1 sd
    transfer_kl_factor: float = 2.0
    digest: bool = False             # give the proposer CAM's reliable goal-relevant predictions as data lines
    digest_min_reliability: float = 0.3
    digest_lines: int = 6
    # pi0, the backbone's preference over the offered set (OC, CAM on Ornith: near-duplicate schema-walker variants
    # each got the full prior of their operation, and the rule sampled them):
    #   "flat"       softmax of every candidate's prior_logp (the original rule)
    #   "classes"    one class per operation: the class has the prior of its best member (the head probability is
    #                the operation's, shared by every variant; duplicates add no mass), split within the class
    #   "generated"  "classes" as the base measure of a Dirichlet posterior over the backbone's own choice, updated
    #                with the calls the generator itself wrote (one count each; the scored prior is read without the
    #                generator's reasoning): pi0(a) = (m p_s(a) + n(a)) / (m + N); walker-only candidates keep only
    #                their share m p_s / (m + N) (an exploration source, not prior mass)
    #   default "generated", m = 1, t = 0.5 since the OC / workshop replays (docs/LA.md §2.7): Ornith's own calls
    #   0.56 -> 0.96 of the executed mass, no-ops 0.28 -> 0.04; workshop rule quality 0.127 -> 0.168, no run worse
    prior_pool: str = "generated"
    prior_strength: float = 1.0      # m of "generated": the scored prior is worth this many generated calls
    sample_votes: bool = True        # LCL: a generated candidate's evidence is its samples' votes (first call 1, later
                                     # calls 0.25), not 1 per distinct proposal
    follow_temperature: float = 0.5  # the executed distribution is pi^(1/t) (1: sample pi; 0: its mode, ties split);
                                     # experiments are never sharpened (the explicit exploration pathway)
    sharpen_level: str = "class"     # "candidate": pi^(1/t) per candidate; "class": per operation class (the class
                                     # mass sharpened, then the members' shares within it, same t); "class_split":
                                     # the class mass sharpened, shares within it unchanged - live attempt 5:
                                     # 2 of 4 samples were browser.navigate with different URLs; per candidate, the
                                     # class's 0.48 was split before sharpening and a minority call was executed.
                                     # Default "class" since the live / OC / OCT / workshop replays (docs/LA.md 2.7)
    seed: int = 0

    @classmethod
    def from_cfg(cls, cfg: Any) -> "TrustConfig":
        sec = {} if cfg is None or not hasattr(cfg, "section") else dict(cfg.section(SECTION) or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(sec) - known)
        if unknown:
            raise KeyError(f"unknown keys in the '{SECTION}' configuration section: {unknown}")
        out = cls(**sec)
        if "seed" not in sec and cfg is not None:
            out.seed = int(getattr(cfg, "seed", 0) or 0)
        return out


# ================================================================================================ log densities
def _lgamma(x: float) -> float:
    return math.lgamma(x)


def bernoulli_logp(p: float, y: float) -> float:
    p = min(max(float(p), 1e-6), 1 - 1e-6)
    return math.log(p) if float(y) >= 0.5 else math.log1p(-p)


def count_logp(mean: float, var: float, y: float) -> float:
    """log P(Y = y) of a negative binomial with the given mean and variance (Poisson when var <= mean)."""
    k = max(0, int(round(float(y))))
    m = max(float(mean), 1e-6)
    v = float(var)
    if v <= m * (1 + 1e-6):
        return k * math.log(m) - m - _lgamma(k + 1)
    r = m * m / (v - m)
    p = r / (r + m)                                    # success probability of the r-parametrisation
    return _lgamma(k + r) - _lgamma(r) - _lgamma(k + 1) + r * math.log(p) + k * math.log1p(-p)


def student_logp(mean: float, scale: float, df: float, y: float) -> float:
    s = max(float(scale), 1e-9)
    nu = max(float(df), 1.0)
    z = (float(y) - float(mean)) / s
    return (_lgamma((nu + 1) / 2) - _lgamma(nu / 2) - 0.5 * math.log(nu * math.pi) - math.log(s)
            - (nu + 1) / 2 * math.log1p(z * z / nu))


# ================================================================================================ baselines
class _Node:
    __slots__ = ("n", "s", "ss", "last")

    def __init__(self) -> None:
        self.n, self.s, self.ss, self.last = 0.0, 0.0, 0.0, None

    def add(self, y: float) -> None:
        self.n += 1.0
        self.s += y
        self.ss += y * y
        self.last = y

    @property
    def mean(self) -> float:
        return self.s / self.n if self.n else 0.0

    @property
    def var(self) -> float:
        if self.n < 2:
            return 0.0
        return max(0.0, (self.ss - self.s * self.s / self.n) / (self.n - 1))

    def state(self) -> List[Any]:
        return [self.n, self.s, self.ss, self.last]

    @classmethod
    def load(cls, x: Sequence[Any]) -> "_Node":
        nd = cls()
        nd.n, nd.s, nd.ss, nd.last = float(x[0]), float(x[1]), float(x[2]), (None if x[3] is None else float(x[3]))
        return nd


class FamilyBaselines:
    """Simple forecasters of one outcome family (binary / count / real), each a proper predictive distribution on
    the same support as the model's, computed from outcomes observed before the one being scored:

        reference   the family's running level and spread only (no candidate information): the conservative
                    shrinkage target of the decision rule, the gate's yardstick
        hier        hierarchical counts: identical-action level shrunk to the operation level shrunk to the family
                    level (pseudo-count ``k``)
        last        copy-last: the identical action's last outcome (else the operation's), with the family's spread
    """

    K = 2.0

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.g = _Node()
        self.ops: Dict[str, _Node] = {}
        self.acts: Dict[str, _Node] = {}

    # ---- predictive parameters ---------------------------------------------------------------------------------
    def _level(self, node: Optional[_Node], parent: float) -> float:
        if node is None or node.n == 0:
            return parent
        return (self.K * parent + node.s) / (self.K + node.n)

    def _g_mean(self) -> float:
        if self.kind == "binary":
            return (1.0 + self.g.s) / (2.0 + self.g.n)
        return (1.0 * 1.0 + self.g.s) / (1.0 + self.g.n) if self.kind == "count" else \
            (self.g.s / self.g.n if self.g.n else 0.0)

    def _g_var(self) -> float:
        m = self._g_mean()
        prior = max(1.0, abs(m)) if self.kind != "binary" else 0.25
        return (2.0 * prior + self.g.var * max(self.g.n - 1, 0)) / (2.0 + max(self.g.n - 1, 0))

    def logp(self, which: str, y: float, op: str, key: str) -> float:
        gm, gv = self._g_mean(), self._g_var()
        if which == "reference":
            m = gm
        elif which == "hier":
            m = self._level(self.acts.get(key), self._level(self.ops.get(op), gm))
        elif which == "last":
            a = self.acts.get(key)
            o = self.ops.get(op)
            m = a.last if (a is not None and a.last is not None) else (o.last if (o is not None and o.last is not None)
                                                                       else gm)
            if self.kind == "binary":
                m = 0.8 * m + 0.2 * gm
        else:
            raise KeyError(which)
        if self.kind == "binary":
            return bernoulli_logp(m, y)
        if self.kind == "count":
            mm = max(m, 1e-3)
            return count_logp(mm, max(gv, mm) + (gv / max(self.g.n, 1.0)), y)
        return student_logp(m, math.sqrt(gv * (1.0 + 1.0 / max(self.g.n, 1.0))), max(2.0, self.g.n), y)

    def target(self) -> float:
        """The shrinkage target m_f: the family's running mean (0.5 / 1 / 0 before any outcome)."""
        if self.kind == "binary":
            return self._g_mean()
        return self.g.mean if self.g.n else (1.0 if self.kind == "count" else 0.0)

    def add(self, y: float, op: str, key: str) -> None:
        self.g.add(y)
        self.ops.setdefault(op, _Node()).add(y)
        self.acts.setdefault(key, _Node()).add(y)
        if len(self.acts) > 4096:
            self.acts.pop(next(iter(self.acts)))

    def state_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "g": self.g.state(), "ops": {k: v.state() for k, v in self.ops.items()},
                "acts": {k: v.state() for k, v in self.acts.items()}}

    @classmethod
    def from_state(cls, d: Mapping[str, Any]) -> "FamilyBaselines":
        b = cls(str(d["kind"]))
        b.g = _Node.load(d["g"])
        b.ops = {k: _Node.load(v) for k, v in d["ops"].items()}
        b.acts = {k: _Node.load(v) for k, v in d["acts"].items()}
        return b


# ================================================================================================ reliability
class StartMixture:
    """Anytime-valid evidence that a forecaster beats a reference, robust to an early bad phase.

    Expert j (j = 0 .. grid-1) starts before observation s_j = 2^j and accumulates the likelihood ratio
    LR_i = p_model(y_i) / p_reference(y_i) from then on; its prior mass is q_j = pi0 2^-(j+1) (the rest of pi0,
    pi0 2^-grid, never starts). A_t = sum_j q_j L_j(t) (L_j = 1 before its start) is a nonnegative martingale under
    the null with A_0 = pi0, and the reliability is the posterior probability of the model, rho = A / (A + 1 - pi0).
    A later start pays log(2 s_j / pi0)-ish nats instead of the whole early deficit."""

    def __init__(self, pi0: float = 0.05, grid: int = 12):
        if not 0.0 < pi0 < 1.0 or grid < 1:
            raise ValueError("pi0 in (0, 1), grid >= 1")
        self.pi0, self.grid = float(pi0), int(grid)
        self.n = 0
        self.log_l: List[float] = []                   # started experts' log L_j
        self.sum_log_lr = 0.0
        self.sum_sq = 0.0

    def update(self, log_lr: float) -> None:
        x = max(-LOG_LR_CLIP, min(LOG_LR_CLIP, float(log_lr)))
        if not math.isfinite(x):
            return
        self.n += 1
        while len(self.log_l) < self.grid and (1 << len(self.log_l)) <= self.n:
            self.log_l.append(0.0)                     # expert j starts before observation 2^j
        self.log_l = [v + x for v in self.log_l]
        self.sum_log_lr += x
        self.sum_sq += x * x

    def log_mass(self) -> float:
        """log A_t."""
        terms = [math.log(self.pi0) - (j + 1) * math.log(2.0) + v for j, v in enumerate(self.log_l)]
        rest = sum(self.pi0 * 2.0 ** -(j + 1) for j in range(len(self.log_l), self.grid)) + self.pi0 * 2.0 ** -self.grid
        if rest > 0:
            terms.append(math.log(rest))
        mx = max(terms)
        return mx + math.log(sum(math.exp(t - mx) for t in terms))

    @property
    def reliability(self) -> float:
        la = self.log_mass()
        lb = math.log(1.0 - self.pi0)
        mx = max(la, lb)
        return math.exp(la - mx) / (math.exp(la - mx) + math.exp(lb - mx))

    @property
    def mean_gain(self) -> float:
        return self.sum_log_lr / self.n if self.n else 0.0

    def state_dict(self) -> Dict[str, Any]:
        return {"pi0": self.pi0, "grid": self.grid, "n": self.n, "log_l": list(self.log_l),
                "sum_log_lr": self.sum_log_lr, "sum_sq": self.sum_sq}

    @classmethod
    def from_state(cls, d: Mapping[str, Any]) -> "StartMixture":
        e = cls(float(d["pi0"]), int(d["grid"]))
        e.n, e.log_l = int(d["n"]), [float(x) for x in d["log_l"]]
        e.sum_log_lr, e.sum_sq = float(d["sum_log_lr"]), float(d["sum_sq"])
        return e


def shrink(rho_c: float, n_c: float, rho_parent: float, n0: float) -> float:
    """Reliability of a context shrunk toward its parent: (n_c rho_c + n0 rho_parent) / (n_c + n0)."""
    return (n_c * rho_c + n0 * rho_parent) / (n_c + n0) if (n_c + n0) > 0 else rho_parent


def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


class CalibrationMap:
    """Online recalibration of a model's predictive mean for one outcome family (amendment 2026-11-29c section 2,
    "online calibration statistics using predictions recorded before outcomes are observed"):

        real / count   y = a + b x + e,  x = the model's predictive mean; recency-weighted Bayesian linear regression,
                       prior a ~ N(0, s_a^2), b ~ N(1, 1), noise variance by a scaled-inverse-chi^2 plug-in with a
                       floor; predictive Gaussian (counts: negative binomial with that mean and variance)
        binary         p = sigmoid(a + b logit x), Bayesian logistic regression (Laplace), prior a ~ N(0, 1.5^2),
                       b ~ N(1, 1); predictive by the probit approximation

    fitted only on (x, y) pairs whose outcome was observed before the prediction it is applied to. A model whose
    ranking is informative but whose scale or dispersion is wrong becomes a well-calibrated forecaster; one whose
    differences are noise gets b ~ 0 (its differences vanish)."""

    MAX = 512
    MIN_PAIRS = 3

    def __init__(self, kind: str, forget: float = 0.995):
        self.kind, self.forget = kind, float(forget)
        self.pairs: List[Tuple[float, float]] = []
        self.fit: Optional[Dict[str, float]] = None

    @staticmethod
    def _x(kind: str, x: float) -> float:
        if kind == "binary":
            p = min(max(float(x), 1e-4), 1 - 1e-4)
            return math.log(p / (1 - p))
        return float(x)

    def add(self, x: float, y: float) -> None:
        self.pairs.append((self._x(self.kind, x), float(y)))
        if len(self.pairs) > self.MAX:
            self.pairs.pop(0)
        self.fit = None

    def _weights(self) -> List[float]:
        n = len(self.pairs)
        return [self.forget ** (n - 1 - i) for i in range(n)]

    def _fit(self) -> Dict[str, float]:
        if self.fit is not None:
            return self.fit
        w = self._weights()
        if self.kind == "binary":
            a, b = 0.0, 1.0
            pa, pb = 1.0 / 1.5 ** 2, 1.0

            def objective(a_: float, b_: float) -> float:      # penalised log-likelihood
                o = -0.5 * pa * a_ * a_ - 0.5 * pb * (b_ - 1.0) ** 2
                for (x, y), wi in zip(self.pairs, w):
                    o += wi * bernoulli_logp(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a_ + b_ * x)))), y)
                return o

            def derivs(a_: float, b_: float) -> Tuple[float, float, float, float, float]:
                ga, gb = -pa * a_, -pb * (b_ - 1.0)
                haa, hab, hbb = pa, 0.0, pb
                for (x, y), wi in zip(self.pairs, w):
                    p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a_ + b_ * x))))
                    ga += wi * (y - p)
                    gb += wi * (y - p) * x
                    v = wi * p * (1 - p)
                    haa += v
                    hab += v * x
                    hbb += v * x * x
                return ga, gb, haa, hab, hbb
            cur = objective(a, b)
            for _ in range(30):                                   # damped Newton (backtracking line search)
                ga, gb, haa, hab, hbb = derivs(a, b)
                det = haa * hbb - hab * hab
                if det <= 1e-12:
                    break
                da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
                step, moved = 1.0, False
                while step > 1e-4:
                    na, nb = a + step * da, b + step * db
                    nv = objective(na, nb)
                    if nv >= cur - 1e-12:
                        a, b, cur, moved = na, nb, nv, True
                        break
                    step *= 0.5
                if not moved or (abs(step * da) + abs(step * db)) < 1e-8:
                    break
            _, _, haa, hab, hbb = derivs(a, b)
            det = max(haa * hbb - hab * hab, 1e-12)
            self.fit = {"a": a, "b": b, "vaa": hbb / det, "vab": -hab / det, "vbb": haa / det}
            return self.fit
        ys = [y for _, y in self.pairs]
        s0 = (sum((y - sum(ys) / len(ys)) ** 2 for y in ys) / max(len(ys) - 1, 1)) if len(ys) > 1 else 1.0
        # the prior noise scale never collapses: two equal outcomes must not make the next one impossible (counts:
        # at least the Poisson variance of the mean outcome; real: at least 1 % of the outcomes' second moment)
        m2 = sum(y * y for y in ys) / len(ys)
        floor = max(1.0, sum(ys) / len(ys)) if self.kind == "count" else max(1e-6, 0.01 * m2)
        s0 = max(s0, floor)
        pa, pb = 1.0 / (9.0 * s0 + 1.0), 1.0
        nu0 = 2.0
        sw = sum(w)
        sx = sum(wi * x for (x, _), wi in zip(self.pairs, w))
        sy = sum(wi * y for (_, y), wi in zip(self.pairs, w))
        sxx = sum(wi * x * x for (x, _), wi in zip(self.pairs, w))
        sxy = sum(wi * x * y for (x, y), wi in zip(self.pairs, w))
        nv = s0
        a, b, A = 0.0, 1.0, (pa, 0.0, pb)
        for _ in range(4):
            A = (pa + sw / nv, sx / nv, pb + sxx / nv)
            r0, r1 = sy / nv, pb * 1.0 + sxy / nv
            det = A[0] * A[2] - A[1] * A[1]
            a = (A[2] * r0 - A[1] * r1) / det
            b = (A[0] * r1 - A[1] * r0) / det
            rss = sum(wi * (y - a - b * x) ** 2 for (x, y), wi in zip(self.pairs, w))
            nv = max(0.25 * floor, (nu0 * s0 + rss) / (nu0 + sw))
        det = A[0] * A[2] - A[1] * A[1]
        self.fit = {"a": a, "b": b, "vaa": A[2] / det, "vab": -A[1] / det, "vbb": A[0] / det, "noise": nv}
        return self.fit

    @property
    def n(self) -> int:
        return len(self.pairs)

    def slope(self) -> float:
        return float(self._fit()["b"]) if self.pairs else 1.0

    def mean(self, x: float) -> float:
        """The calibrated predictive mean at the model's mean x (x itself before ``MIN_PAIRS`` pairs)."""
        if len(self.pairs) < self.MIN_PAIRS:
            return float(x)
        f, z = self._fit(), self._x(self.kind, x)
        eta = f["a"] + f["b"] * z
        if self.kind == "binary":
            v = f["vaa"] + 2 * z * f["vab"] + z * z * f["vbb"]
            return 1.0 / (1.0 + math.exp(-eta / math.sqrt(1.0 + math.pi * v / 8.0)))
        return eta

    def logp(self, x: float, y: float) -> float:
        if self.kind == "binary":
            return bernoulli_logp(self.mean(x), y)
        if not self.pairs:
            m, var = float(x), max(1.0, abs(float(x)))
        else:
            f, z = self._fit(), self._x(self.kind, x)
            m = f["a"] + f["b"] * z
            var = f["noise"] + f["vaa"] + 2 * z * f["vab"] + z * z * f["vbb"]
        if self.kind == "count":                              # negative binomial: the right tail of counts
            mm = max(m, 0.05)
            return count_logp(mm, max(var, 1.05 * mm), y)
        sd = math.sqrt(max(var, 1e-9))
        return -0.5 * math.log(2 * math.pi * sd * sd) - 0.5 * ((float(y) - m) / sd) ** 2

    def state_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "forget": self.forget, "pairs": [list(p) for p in self.pairs]}

    @classmethod
    def from_state(cls, d: Mapping[str, Any]) -> "CalibrationMap":
        c = cls(str(d["kind"]), float(d["forget"]))
        c.pairs = [(float(a), float(b)) for a, b in d["pairs"]]
        return c


class LocalCalibrator:
    """Context-dependent reliability of CAM's registered predictions (amendment 2026-11-29c section 2). Per outcome
    family f (canonical metric), per (f, operation) and per (f, operation, latent region), two :class:`StartMixture`
    evidences against the family's conservative reference, each with prior mass pi0 / 2: the model's registered
    predictive distribution ("raw") and its online recalibration (:class:`CalibrationMap`, "cal"). Reliabilities are
    posterior probabilities in the Bayes mixture {reference, raw, cal}:

        rho_raw = A_raw / (A_raw + A_cal + 1 - pi0),   rho_cal = A_cal / (...)

    shrunk level by level toward the parent context. Under the null (the reference is the true predictive
    distribution) A_raw + A_cal is a nonnegative martingale from pi0, so P(exists t: rho_raw + rho_cal >= tau) <=
    pi0 (1 - tau) / ((1 - pi0) tau) per level. The decision uses the BMA mean
    rho_raw x + rho_cal cal(x) + (1 - rho_raw - rho_cal) m_f. Scores against the simple baselines are diagnostics."""

    BASELINES = ("reference", "hier", "last")
    FORECASTERS = ("raw", "cal")

    def __init__(self, pi0: float = 0.05, grid: int = 12, n0: float = 8.0):
        self.pi0, self.grid, self.n0 = float(pi0), int(grid), float(n0)
        self.base: Dict[str, FamilyBaselines] = {}
        self.maps: Dict[str, CalibrationMap] = {}
        self.ev: Dict[str, StartMixture] = {}          # key "<forecaster>|<context>"
        self.logs: Dict[str, Dict[str, float]] = {}    # per family: cumulative log score of forecasters and baselines
        self.binary_pairs: Dict[str, List[Tuple[float, float]]] = {}   # (p, y) for AUC / calibration diagnostics

    @staticmethod
    def _keys(f: str, op: str, region: Any) -> Tuple[str, str, str]:
        return f, f"{f}|{op}", f"{f}|{op}|{region}"

    def _e(self, w: str, k: str) -> StartMixture:
        key = f"{w}|{k}"
        e = self.ev.get(key)
        if e is None:
            e = self.ev[key] = StartMixture(self.pi0 / 2.0, self.grid)
        return e

    def _level(self, k: str) -> Optional[Tuple[float, float, float]]:
        er, ec = self.ev.get(f"raw|{k}"), self.ev.get(f"cal|{k}")
        if er is None or ec is None:
            return None
        lr, lc, lb = er.log_mass(), ec.log_mass(), math.log(1.0 - self.pi0)
        mx = max(lr, lc, lb)
        a, c, b = math.exp(lr - mx), math.exp(lc - mx), math.exp(lb - mx)
        return a / (a + c + b), c / (a + c + b), float(er.n)

    def reliabilities(self, f: str, op: str, region: Any) -> Tuple[float, float]:
        """(rho_raw, rho_cal) of a context, shrunk toward its parents; (pi0/2, pi0/2) without evidence."""
        kg, ko, kr = self._keys(f, op, region)
        g = self._level(kg)
        if g is None:
            return self.pi0 / 2.0, self.pi0 / 2.0
        cur = (g[0], g[1])
        for k in (ko, kr):
            lv = self._level(k)
            if lv is not None:
                cur = (shrink(lv[0], lv[2], cur[0], self.n0), shrink(lv[1], lv[2], cur[1], self.n0))
        return cur

    def reliability(self, f: str, op: str, region: Any) -> float:
        """Total trust rho_raw + rho_cal of a context."""
        r, c = self.reliabilities(f, op, region)
        return r + c

    def calibrated(self, f: str, x: float) -> float:
        m = self.maps.get(f)
        return float(x) if m is None else m.mean(x)

    def slope(self, f: str) -> float:
        m = self.maps.get(f)
        return 1.0 if m is None else m.slope()

    def target(self, f: str, level: bool = False) -> Optional[float]:
        """The shrinkage target of family f: its running mean, or for a level family (the objective metric after
        the action, not attributed to the action) its last observed value, so that Q is the predicted change."""
        b = self.base.get(f)
        if b is None:
            return None
        return b.g.last if (level and b.g.last is not None) else b.target()

    def last(self, f: str) -> Optional[float]:
        b = self.base.get(f)
        return None if b is None else b.g.last

    def target_se(self, f: str) -> float:
        """Standard error of the family's running mean (the reference's own uncertainty)."""
        b = self.base.get(f)
        if b is None or b.g.n == 0:
            return 0.0
        return math.sqrt(b._g_var() / b.g.n)

    def observe(self, f: str, kind: str, op: str, key: str, region: Any, model_logp: float, y: float,
                x_model: Optional[float] = None) -> Dict[str, float]:
        """Score one resolved prediction (raw: its registered log-likelihood; cal: the calibration map fitted on
        earlier outcomes, at the prediction's mean ``x_model``), before its outcome enters the baselines and the
        map, then update them."""
        b = self.base.get(f)
        if b is None:
            b = self.base[f] = FamilyBaselines(kind)
        cm = self.maps.get(f)
        if cm is None:
            cm = self.maps[f] = CalibrationMap(kind)
        lp = {w: b.logp(w, y, op, key) for w in self.BASELINES}
        x = float(x_model) if x_model is not None and math.isfinite(float(x_model)) else None
        # the recalibrated forecaster is the registered one until its map has a few pairs to fit
        lp_cal = cm.logp(x, y) if (x is not None and cm.n >= CalibrationMap.MIN_PAIRS) else float(model_logp)
        lr = {"raw": float(model_logp) - lp["reference"], "cal": lp_cal - lp["reference"]}
        for k in self._keys(f, op, region):
            for w in self.FORECASTERS:
                self._e(w, k).update(lr[w])
        acc = self.logs.setdefault(f, {"n": 0.0, "model": 0.0, "cal": 0.0, **{w: 0.0 for w in self.BASELINES}})
        acc["n"] += 1.0
        acc["model"] += float(model_logp)
        acc["cal"] = acc.get("cal", 0.0) + lp_cal
        for w in self.BASELINES:
            acc[w] += lp[w]
        if kind == "binary" and x is not None:
            pairs = self.binary_pairs.setdefault(f, [])
            pairs.append((x, float(y)))
            if len(pairs) > 2048:
                pairs.pop(0)
        b.add(float(y), op, key)
        if x is not None:
            cm.add(x, float(y))
        return {"log_lr_raw": lr["raw"], "log_lr_cal": lr["cal"], **{f"logp_{w}": v for w, v in lp.items()},
                "model_logp": float(model_logp)}

    def skill(self) -> Dict[str, Dict[str, Any]]:
        """Per family: mean log score gain (nats / outcome) of the registered prediction ("model") and of its
        recalibration ("cal") over each baseline, the reliabilities, n, the calibration slope and, for binary
        families, the AUC of the model's probabilities."""
        out: Dict[str, Dict[str, Any]] = {}
        for f, acc in self.logs.items():
            n = max(acc["n"], 1.0)
            lv = self._level(f)
            d: Dict[str, Any] = {"n": int(acc["n"]), "rho_raw": lv[0] if lv else None,
                                 "rho_cal": lv[1] if lv else None, "slope": self.slope(f)}
            d["reliability"] = (lv[0] + lv[1]) if lv else None
            for w in self.BASELINES:
                d[f"gain_vs_{w}"] = (acc["model"] - acc[w]) / n
                d[f"cal_gain_vs_{w}"] = (acc.get("cal", acc["model"]) - acc[w]) / n
            pairs = self.binary_pairs.get(f)
            if pairs:
                d["auc"] = auc(pairs)
            out[f] = d
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {"pi0": self.pi0, "grid": self.grid, "n0": self.n0,
                "base": {k: v.state_dict() for k, v in self.base.items()},
                "maps": {k: v.state_dict() for k, v in self.maps.items()},
                "ev": {k: v.state_dict() for k, v in self.ev.items()}, "logs": self.logs,
                "binary_pairs": {k: [list(p) for p in v] for k, v in self.binary_pairs.items()}}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.pi0, self.grid, self.n0 = float(d["pi0"]), int(d["grid"]), float(d["n0"])
        self.base = {k: FamilyBaselines.from_state(v) for k, v in d["base"].items()}
        self.maps = {k: CalibrationMap.from_state(v) for k, v in d.get("maps", {}).items()}
        self.ev = {k: StartMixture.from_state(v) for k, v in d["ev"].items()}
        self.logs = {k: dict(v) for k, v in d["logs"].items()}
        self.binary_pairs = {k: [(float(a), float(b)) for a, b in v] for k, v in d.get("binary_pairs", {}).items()}


def auc(pairs: Sequence[Tuple[float, float]]) -> Optional[float]:
    pos = [p for p, y in pairs if y >= 0.5]
    neg = [p for p, y in pairs if y < 0.5]
    if not pos or not neg:
        return None
    wins = 0.0
    for a in pos:
        for b in neg:
            wins += 1.0 if a > b else (0.5 if a == b else 0.0)
    return wins / (len(pos) * len(neg))


# ================================================================================================ relevance
class RelevanceCheck:
    """Consistency of a declared goal-relevant outcome family with the independent verifier: on every signed reading
    of the objective metric, the change since the previous reading (Delta V_k) and the sum of the family's realised
    outcomes resolved in between (Y_k) enter a Bayesian regression through the origin Delta V = r Y + e (prior
    r ~ N(r0, s0^2), noise variance by a scaled-inverse-chi^2 plug-in). ``status``: "validated" when at least
    ``min_segments`` segments are in and LCB_1sd(r) > 0, "contradicted" when UCB_1sd(r) < 0 (or the posterior
    mean <= 0 with the LCB below -s0 / 2), else "unvalidated"."""

    def __init__(self, r0: float = 1.0, s0: float = 1.0, min_segments: int = 3):
        self.r0, self.s0, self.min_segments = float(r0), float(s0), int(min_segments)
        self.segments: List[Tuple[float, float]] = []     # (Y_k, Delta V_k)
        self.pending = 0.0
        self.last_value: Optional[float] = None
        self.last_ts: Optional[float] = None

    def add_outcome(self, y: float) -> None:
        self.pending += float(y)

    def verified(self, value: float, ts: float, key: str = "") -> bool:
        """A signed reading of the objective metric (``key``: the objective it belongs to; a new objective starts a
        new chain of segments, its metric is not a continuation of the last one); True when a segment was closed."""
        v = float(value)
        if key != getattr(self, "last_key", ""):
            self.last_key, self.last_value, self.last_ts, self.pending = key, None, None, 0.0
        if self.last_ts is not None and ts <= self.last_ts:
            return False
        closed = False
        if self.last_value is not None:
            if self.pending != 0.0 or v != self.last_value:
                self.segments.append((self.pending, v - self.last_value))
                self.segments = self.segments[-512:]
                closed = True
            self.pending = 0.0 if closed else self.pending
        else:
            self.pending = 0.0
        self.last_value, self.last_ts = v, float(ts)
        return closed

    def posterior(self) -> Tuple[float, float]:
        prec0 = 1.0 / self.s0 ** 2
        sxx = sum(y * y for y, _ in self.segments)
        sxy = sum(y * d for y, d in self.segments)
        nv = 1.0
        mean = self.r0
        for _ in range(3):
            prec = prec0 + sxx / nv
            mean = (prec0 * self.r0 + sxy / nv) / prec
            res = sum((d - mean * y) ** 2 for y, d in self.segments)
            scale = max(1e-6, sum(d * d for _, d in self.segments) / max(len(self.segments), 1))
            nv = max(1e-6 * scale, (2.0 * scale + res) / (2.0 + len(self.segments)))
        return mean, math.sqrt(1.0 / (prec0 + sxx / nv))

    @property
    def status(self) -> str:
        m, sd = self.posterior()
        if len(self.segments) >= self.min_segments and m - sd > 0:
            return "validated"
        if len(self.segments) >= self.min_segments and (m + sd < 0 or (m <= 0 and m - sd < -self.s0 / 2)):
            return "contradicted"
        return "unvalidated"

    def state_dict(self) -> Dict[str, Any]:
        return {"r0": self.r0, "s0": self.s0, "min_segments": self.min_segments,
                "segments": [list(s) for s in self.segments], "pending": self.pending,
                "last_value": self.last_value, "last_ts": self.last_ts, "last_key": getattr(self, "last_key", "")}

    @classmethod
    def from_state(cls, d: Mapping[str, Any]) -> "RelevanceCheck":
        r = cls(float(d["r0"]), float(d["s0"]), int(d["min_segments"]))
        r.segments = [(float(a), float(b)) for a, b in d["segments"]]
        r.pending = float(d["pending"])
        r.last_value = None if d["last_value"] is None else float(d["last_value"])
        r.last_ts = None if d["last_ts"] is None else float(d["last_ts"])
        r.last_key = str(d.get("last_key", ""))
        return r


# ================================================================================================ value model
class BayesLinear:
    """Recency-weighted Bayesian linear regression y = w0 + sum_f w_f x_f + e over a growing set of named features
    (a feature missing from an observation is its fill value), Gaussian prior per coefficient, noise variance by a
    scaled-inverse-chi^2 plug-in. ``prior(f) -> (mean, sd or None)``: sd None = empirical scale sd(y) / sd(x_f)."""

    def __init__(self, forget: float = 0.99, max_obs: int = 1024):
        self.forget, self.max_obs = float(forget), int(max_obs)
        self.names: List[str] = []
        self.obs: List[Tuple[Dict[str, float], float]] = []
        self._fit: Optional[Dict[str, Any]] = None
        self._sub: Dict[Any, Dict[str, Any]] = {}

    def add(self, x: Mapping[str, float], y: float) -> None:
        xx = {str(k): float(v) for k, v in x.items() if math.isfinite(float(v))}
        for k in xx:
            if k not in self.names:
                self.names.append(k)
        self.obs.append((xx, float(y)))
        if len(self.obs) > self.max_obs:
            self.obs.pop(0)
        self._fit = None
        self._sub = {}

    def __len__(self) -> int:
        return len(self.obs)

    def fit(self, prior: Any, fill: Mapping[str, float], scale: Optional[Mapping[str, float]] = None,
            only: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """``only``: fit on that subset of the features (the others left out of the model, not set to 0)."""
        key = None if only is None else tuple(sorted(set(only)))
        cache = self._fit if isinstance(self._fit, dict) else None
        if cache is not None and cache.get("_key") == key:
            return cache
        if key is not None and isinstance(getattr(self, "_sub", None), dict) and key in self._sub:
            return self._sub[key]
        import torch
        names = [f for f in self.names if key is None or f in key]
        n, F = len(self.obs), len(names)
        X = torch.ones(n, F + 1, dtype=torch.float64)
        y = torch.tensor([o[1] for o in self.obs], dtype=torch.float64)
        for i, (x, _) in enumerate(self.obs):
            for j, f in enumerate(names):
                X[i, j + 1] = x.get(f, float(fill.get(f, 0.0)))
        w = torch.tensor([self.forget ** (n - 1 - i) for i in range(n)], dtype=torch.float64)
        sy = float(y.std()) if n > 1 else 1.0
        sy = sy if sy > 1e-9 else 1.0
        m0 = torch.zeros(F + 1, dtype=torch.float64)
        p0 = torch.zeros(F + 1, dtype=torch.float64)
        m0[0], p0[0] = float(y.mean()) if n else 0.0, 1.0 / (10.0 * sy) ** 2
        for j, f in enumerate(names):
            mu, sd = prior(f)
            if sd is None:                               # a 1-sd change of the family's outcome may explain ~1 sd(y)
                sx = (scale or {}).get(f)
                if sx is None:
                    sx = float(X[:, j + 1].std()) if n > 1 else 1.0
                sd = sy / max(float(sx), 1e-3)
            m0[j + 1], p0[j + 1] = float(mu), 1.0 / max(float(sd), 1e-6) ** 2
        P0 = torch.diag(p0)
        nv = sy * sy
        mean, cov = m0.clone(), torch.linalg.inv(P0)
        for _ in range(4):
            A = P0 + (X * w[:, None]).T @ X / nv
            cov = torch.linalg.inv(A)
            mean = cov @ (P0 @ m0 + (X * w[:, None]).T @ y / nv)
            r = y - X @ mean
            nv = max(1e-9 * sy * sy, float((2.0 * sy * sy + (w * r * r).sum()) / (2.0 + w.sum())))
        out = {"names": names, "mean": mean.tolist(), "cov": cov.tolist(), "noise": nv, "n": n, "_key": key}
        if key is None:
            self._fit = out
        else:
            if not isinstance(getattr(self, "_sub", None), dict):
                self._sub = {}
            self._sub[key] = out
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {"forget": self.forget, "max_obs": self.max_obs, "names": list(self.names),
                "obs": [[x, y] for x, y in self.obs]}

    @classmethod
    def from_state(cls, d: Mapping[str, Any]) -> "BayesLinear":
        b = cls(float(d["forget"]), int(d["max_obs"]))
        b.names = list(d["names"])
        b.obs = [({k: float(v) for k, v in x.items()}, float(y)) for x, y in d["obs"]]
        b._sub = {}
        return b


DECLARED_KEY = "__declared__"         # relevance observations: the declared families' predicted consequence
INTERACTION = "*declared"             # feature suffix: an undeclared binary family times that prediction


class ValueModel:
    """The goal-conditioned action value Q (amendment 2026-11-29c section 5), learned from the realised goal signal
    of every closed decision (the declared attributed goal consequence, itself checked against the verifier by
    :class:`RelevanceCheck`), with reliability and relevance kept apart:

        relevance   g_t = r0 + r_f c_f,t (per family)  c: the REALISED consequence of the chosen action for each
                                                     undeclared family (execution, refusal, novelty, ...); a family
                                                     is relevant (validated, with its sign) when r_f - kappa sd > 0 or
                                                     r_f + kappa sd < 0 after ``min_obs`` decisions (kappa 2); prior N(0, sd(g) /
                                                     sd(c_f)); never assumed
        value       g_t = w0 + sum_f w_f x_f(a_t)    x: CAM's calibrated (BMA) PREDICTIONS of each family made before
                                                     acting; the declared family's coefficient has prior N(1, 0.5^2),
                                                     the others N(0, empirical scale); prequential stacking, so a
                                                     prediction already contained in another gets no double weight

    Q(a) = sum_f w_f x_f(a) over the declared family and the undeclared families whose relevance is validated (the
    main policy); experiments draw w from its posterior over every family (bounded exploration of an unvalidated
    proxy)."""

    def __init__(self, min_obs: int = 8, forget: float = 0.99, kappa: float = 2.0):
        self.min_obs, self.kappa = int(min_obs), float(kappa)
        self.rel = BayesLinear(forget)
        self.val = BayesLinear(forget)
        self.declared: List[str] = []
        self.fill: Dict[str, float] = {}
        self._rel_cache: Optional[Dict[str, Dict[str, Any]]] = None
        self.scale: Dict[str, float] = {}
        self.transfer = False
        self.transfer_kappa = 1.0                              # a transferred relevance acts at +-1 sd (bounded budget)
        self.prior_rel: Dict[str, Tuple[float, float]] = {}   # transferred relevance priors (mean, sd)
        self.prior_val: Dict[str, Tuple[float, float]] = {}   # transferred stacking-weight priors
        self.dropped: List[str] = []                           # transferred priors the new evidence contradicted

    def note_family(self, f: str, declared: bool, fill: float, scale: Optional[float] = None) -> None:
        """``scale``: the sd of the family's observed outcomes (sets the empirical prior scale of its weight)."""
        if declared and f not in self.declared:
            self.declared.append(f)
        self.fill[f] = float(fill)
        if scale is not None and math.isfinite(float(scale)):
            if abs(self.scale.get(f, -1.0) - float(scale)) > 1e-9:
                self.val._fit, self.val._sub = None, {}
                self._rel_cache = None
            self.scale[f] = max(float(scale), 1e-3)

    def add(self, x_pred: Mapping[str, float], c_real: Mapping[str, float], g: float) -> None:
        self.val.add(x_pred, g)
        self.rel.add({f: v for f, v in c_real.items() if f not in self.declared}, g)
        self._rel_cache = None

    def _rel_prior(self, f: str) -> Tuple[float, Optional[float]]:
        return 0.0, None

    def _val_prior(self, f: str) -> Tuple[float, Optional[float]]:
        if f in self.declared:
            return (1.0, 0.5)
        if self.transfer and f in self.prior_val:
            return self.prior_val[f]
        return (0.0, None)

    def relevance(self) -> Dict[str, Dict[str, Any]]:
        """Per undeclared family: the posterior mean / sd of r_f in g = r0 + r_f c_f + e (one family at a time: its
        marginal association with the goal signal, identified even when families are collinear, e.g. executed and
        refused) and its status."""
        if self._rel_cache is not None:
            return self._rel_cache
        out: Dict[str, Dict[str, Any]] = {}
        for f in self.rel.names:
            if f == DECLARED_KEY:
                continue
            one = BayesLinear(self.rel.forget, self.rel.max_obs)
            inter = f.endswith(INTERACTION)
            for x, g in self.rel.obs:
                if f in x:
                    # an interaction (family x declared prediction) is tested beside the declared prediction itself:
                    # does executing / refusing change the goal signal GIVEN what the action was predicted to produce
                    one.add({DECLARED_KEY: x.get(DECLARED_KEY, 0.0), f: x[f]} if inter else {f: x[f]}, g)
            if len(one) < 2:
                continue
            fit = one.fit(self._rel_prior, self.fill, self.scale)
            j = fit["names"].index(f) + 1
            m, sd = fit["mean"][j], math.sqrt(max(fit["cov"][j][j], 0.0))
            st = "unvalidated"
            k = self.kappa
            if len(one) >= self.min_obs:
                st = "validated+" if m - k * sd > 0 else ("validated-" if m + k * sd < 0 else "unvalidated")
            row = {"r": m, "sd": sd, "status": st, "n": len(one)}
            if self.transfer and f in self.prior_rel:
                pm, psd = self.prior_rel[f]
                if len(one) >= self.min_obs and m * pm < 0 and abs(m) > sd:
                    self.prior_rel.pop(f)                      # the new objective's own evidence contradicts it
                    self.prior_val.pop(f, None)
                    self.dropped.append(f)
                    self._fit_reset()
                elif not st.startswith("validated"):
                    prec = 1.0 / max(sd, 1e-9) ** 2 + 1.0 / max(psd, 1e-9) ** 2
                    mc = (m / max(sd, 1e-9) ** 2 + pm / max(psd, 1e-9) ** 2) / prec
                    sc = 1.0 / math.sqrt(prec)
                    kt = self.transfer_kappa
                    if mc - kt * sc > 0 or mc + kt * sc < 0:
                        row = {"r": mc, "sd": sc, "status": "transferred" + ("+" if mc > 0 else "-"), "n": len(one),
                               "own": [m, sd]}
            out[f] = row
        if self.transfer:                                      # a prior with no own evidence yet
            kt = self.transfer_kappa
            for f, (pm, psd) in self.prior_rel.items():
                if f not in out and (pm - kt * psd > 0 or pm + kt * psd < 0):
                    out[f] = {"r": pm, "sd": psd, "status": "transferred" + ("+" if pm > 0 else "-"), "n": 0}
        self._rel_cache = out
        return out

    def _fit_reset(self) -> None:
        self.val._fit, self.val._sub = None, {}

    def transferred_only(self, coef: Mapping[str, float]) -> bool:
        """True when Q's undeclared families are all held on a transferred prior (none validated by own evidence)."""
        rel = self.relevance()
        und = [f for f in coef if f not in self.declared]
        return bool(und) and all(rel.get(f, {}).get("status", "").startswith("transferred") for f in und)

    def coefficients(self, sample: bool = False, rng: Optional[random.Random] = None) -> Dict[str, float]:
        """Coefficients of Q: the declared families and the validated undeclared ones (posterior mean), or with
        ``sample`` one posterior draw over every family (experiments)."""
        if len(self.val) < 2:
            out0 = {f: 1.0 for f in self.declared}
            if self.transfer:                             # a transferred family before any observation of its own
                rel0 = self.relevance()
                for f, (wm, _) in self.prior_val.items():
                    if rel0.get(f, {}).get("status", "").startswith("transferred"):
                        out0[f] = (rng or random).gauss(*self.prior_val[f]) if sample else wm
            return out0
        fit = self.val.fit(self._val_prior, self.fill, self.scale)
        names, mean, cov = fit["names"], fit["mean"], fit["cov"]
        if sample:
            import torch
            mu = torch.tensor(mean[1:], dtype=torch.float64)
            cv = torch.tensor(cov, dtype=torch.float64)[1:, 1:]
            L = torch.linalg.cholesky(cv + 1e-12 * torch.eye(len(names), dtype=torch.float64))
            g = torch.Generator().manual_seed((rng or random).randrange(1 << 30))
            draw = mu + L @ torch.randn(len(names), generator=g, dtype=torch.float64)
            out = {f: float(v) for f, v in zip(names, draw)}
            for f in self.declared:                       # a declared family not yet in any observation: its prior
                if f not in out:
                    out[f] = (rng or random).gauss(1.0, 0.5)
            return out
        rel = self.relevance()
        ok = ("validated", "transferred") if self.transfer else ("validated",)
        keep = [f for f in names if f in self.declared or rel.get(f, {}).get("status", "").startswith(ok)]
        # the main policy's Q is fitted on its own families only: a collinear family left out of Q (unvalidated)
        # must not take the weight of one that is in it
        sub = self.val.fit(self._val_prior, self.fill, self.scale, only=keep)
        out = {f: float(sub["mean"][j + 1]) for j, f in enumerate(sub["names"])}
        for f in self.declared:                           # a declared family not yet in any observation: prior mean
            out.setdefault(f, 1.0)
        if self.transfer:
            for f, (wm, _) in self.prior_val.items():     # a transferred family not yet in any observation
                if rel.get(f, {}).get("status", "").startswith("transferred") and f not in out:
                    out[f] = wm
        return out

    def param_var(self, x: Mapping[str, float], keep: Iterable[str]) -> float:
        """Posterior variance of sum_f w_f x_f over the families in ``keep`` (parameter uncertainty of Q)."""
        if len(self.val) < 2:
            return 0.0
        keep = set(keep)
        fit = self.val.fit(self._val_prior, self.fill, self.scale, only=[f for f in self.val.names if f in keep])
        idx = [(j + 1, x.get(f, self.fill.get(f, 0.0))) for j, f in enumerate(fit["names"]) if f in keep]
        return max(0.0, sum(a * b * fit["cov"][i][k] for i, a in idx for k, b in idx))

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"n": len(self.val), "declared": list(self.declared), "relevance": self.relevance()}
        if len(self.val) >= 2:
            fit = self.val.fit(self._val_prior, self.fill, self.scale)
            out["value_coef"] = {f: [fit["mean"][j + 1], math.sqrt(max(fit["cov"][j + 1][j + 1], 0.0))]
                                 for j, f in enumerate(fit["names"])}
        return out

    def state_dict(self) -> Dict[str, Any]:
        return {"min_obs": self.min_obs, "rel": self.rel.state_dict(), "val": self.val.state_dict(),
                "declared": list(self.declared), "fill": dict(self.fill), "scale": dict(self.scale),
                "prior_rel": {k: list(v) for k, v in self.prior_rel.items()},
                "prior_val": {k: list(v) for k, v in self.prior_val.items()}, "dropped": list(self.dropped)}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.min_obs = int(d["min_obs"])
        self.rel, self.val = BayesLinear.from_state(d["rel"]), BayesLinear.from_state(d["val"])
        self._rel_cache = None
        self.declared, self.fill = list(d["declared"]), {k: float(v) for k, v in d["fill"].items()}
        self.scale = {k: float(v) for k, v in d.get("scale", {}).items()}
        self.prior_rel = {k: (float(a), float(b)) for k, (a, b) in d.get("prior_rel", {}).items()}
        self.prior_val = {k: (float(a), float(b)) for k, (a, b) in d.get("prior_val", {}).items()}
        self.dropped = list(d.get("dropped", []))


# ================================================================================================ policy
def _softmax(x: Sequence[float]) -> List[float]:
    m = max(x)
    e = [math.exp(v - m) if v > -math.inf else 0.0 for v in x]
    s = sum(e)
    return [v / s for v in e]


PRIOR_POOLS = ("flat", "classes", "generated")


def _class_key(a: Any) -> str:
    steps = getattr(a, "steps", None) or []
    if steps:
        return "steps:" + str(getattr(steps[0], "operation", ""))
    return str(getattr(a, "operation", ""))


def _generated(a: Any) -> bool:
    return "backbone" in str(getattr(a, "provenance", "") or "").split("+")


def prior_distribution(log_prior: Sequence[float], feasible: Sequence[bool], actions: Sequence[Any], *,
                       pool: str = "flat", strength: float = 1.0, temperature: float = 1.0,
                       votes: Optional[Sequence[Optional[float]]] = None) -> Tuple[List[float], Dict[str, Any]]:
    """pi0 over the candidates (0 for an infeasible one) and what it was built from (``TrustConfig.prior_pool``).
    Classes are operations (a sequence: its first step's), the unit the prior's head scores; a class's log score
    is its best member's prior_logp / T, its mass is split within it by the members' own scores."""
    if pool not in PRIOR_POOLS:
        raise ValueError(f"unknown la.prior_pool {pool!r} (one of {PRIOR_POOLS})")
    T = max(float(temperature), 1e-6)
    n = len(log_prior)
    lp = [(float(l) / T if f else -math.inf) for l, f in zip(log_prior, feasible)]
    if not any(f for f in feasible):
        return [0.0] * n, {"pool": pool}
    if pool == "flat":
        return _softmax(lp), {"pool": pool}
    keys = [_class_key(a) for a in actions]
    members: Dict[str, List[int]] = {}
    for i, (k, f) in enumerate(zip(keys, feasible)):
        if f:
            members.setdefault(k, []).append(i)
    names = list(members)
    pc = _softmax([max(lp[i] for i in members[k]) for k in names])
    ps = [0.0] * n
    for k, w in zip(names, pc):
        within = _softmax([lp[i] for i in members[k]])
        for i, v in zip(members[k], within):
            ps[i] = w * v
    info: Dict[str, Any] = {"pool": pool, "classes": len(names)}
    if pool == "classes":
        return ps, info
    cnt = [1.0 if (f and _generated(a)) else 0.0 for a, f in zip(actions, feasible)]
    if votes is not None and any(v is not None for v in votes):
        # the generator's evidence is its samples' votes (LCL, 2026-11-30): a sample's first call counts 1, its
        # later calls (planned next steps) 0.25 - one sample listing seven calls no longer outweighs three samples
        # that chose the same action now
        cnt = [float(v) if (f and _generated(a) and v is not None) else c
               for a, f, v, c in zip(actions, feasible, votes, cnt)]
        info["votes"] = True
    N = sum(cnt)
    m = max(float(strength), 1e-9)
    info.update(generated=int(N), strength=m)
    if N <= 0:
        return ps, info
    return [(m * p + c) / (m + N) for p, c in zip(ps, cnt)], info


def sharpen(p: Sequence[float], t: float) -> List[float]:
    """p^(1/t), renormalised; t <= 0: the mode (ties split evenly)."""
    if t >= 1.0:
        return list(p)
    if t <= 1e-6:
        top = max(p)
        idx = [i for i, v in enumerate(p) if v >= top * (1.0 - 1e-9) and v > 0]
        return [1.0 / len(idx) if i in idx else 0.0 for i in range(len(p))]
    return _softmax([math.log(v) / t if v > 0 else -math.inf for v in p])


def sharpen_classes(p: Sequence[float], keys: Sequence[str], t: float, within: bool = True) -> List[float]:
    """The class masses M_c = sum of p over a class, sharpened (:func:`sharpen`), then split within each class by the
    members' shares p(a) / M_c, themselves sharpened with the same t when ``within`` (otherwise unchanged)."""
    if t >= 1.0:
        return list(p)
    mass: Dict[str, List[int]] = {}
    for i, k in enumerate(keys):
        mass.setdefault(k, []).append(i)
    names = list(mass)
    tot = [sum(float(p[i]) for i in mass[k]) for k in names]
    sm = sharpen(tot, t)
    out = [0.0] * len(p)
    for k, m, w in zip(names, tot, sm):
        if m <= 0:
            continue
        share = [float(p[i]) / m for i in mass[k]]
        if within:
            share = sharpen(share, t)
        for i, v in zip(mass[k], share):
            out[i] = w * v
    return out


def kl(p: Sequence[float], q: Sequence[float]) -> float:
    return sum(a * (math.log(a) - math.log(b)) for a, b in zip(p, q) if a > 0)


def tilt(p0: Sequence[float], v: Sequence[float], alpha: float) -> List[float]:
    lp = [math.log(a) + alpha * b if a > 0 else -math.inf for a, b in zip(p0, v)]
    return _softmax(lp)


def kl_tilt(p0: Sequence[float], v: Sequence[float], budget: float, alpha_max: float, iters: int = 60
            ) -> Tuple[List[float], float, float]:
    """(pi, alpha, KL(pi || p0)): pi ∝ p0 exp(alpha v) with the largest alpha in [0, alpha_max] whose KL is <= budget
    (KL is nondecreasing in alpha). Candidates with p0 = 0 stay at 0."""
    if budget <= 0 or alpha_max <= 0:
        return list(p0), 0.0, 0.0
    sup = [i for i, a in enumerate(p0) if a > 0]
    vs = [v[i] for i in sup]
    if not vs or max(vs) - min(vs) < 1e-12:
        return list(p0), 0.0, 0.0
    top = tilt(p0, v, alpha_max)
    k_top = kl(top, p0)
    if k_top <= budget:
        return top, float(alpha_max), k_top
    lo, hi = 0.0, float(alpha_max)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if kl(tilt(p0, v, mid), p0) <= budget:
            lo = mid
        else:
            hi = mid
    p = tilt(p0, v, lo)
    return p, lo, kl(p, p0)


def latent_regions(z: Any, bits: int, seed: int = 0) -> List[int]:
    """Region id of every row of z [N, D] (torch tensor or nested list): the signs of ``bits`` fixed random
    projections (seeded, the same for every decision of a lifetime)."""
    if bits <= 0:
        return [0] * len(z)
    rows = [list(map(float, r)) for r in (z.tolist() if hasattr(z, "tolist") else z)]
    if not rows:
        return []
    d = len(rows[0])
    rng = random.Random(f"la-regions:{seed}:{d}")
    w = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(bits)]
    out = []
    for r in rows:
        code = 0
        for b in range(bits):
            # absolute projection (not centred over the set: a candidate's region must not depend on its rivals)
            if sum(r[j] * w[b][j] for j in range(d)) > 0:
                code |= 1 << b
        out.append(code)
    return out


class Scale:
    """Historical scale of the realised goal consequence of a decision: recency-weighted mean and RMS deviation
    with ``n0`` prior pseudo-observations at sd ``sd0`` (never the spread of one candidate set)."""

    def __init__(self, n0: float = 4.0, sd0: float = 1.0, forget: float = 0.98):
        self.n0, self.sd0, self.forget = float(n0), float(sd0), float(forget)
        self.w, self.m, self.v = 0.0, 0.0, 0.0

    def add(self, y: float) -> None:
        y = float(y)
        self.w = self.forget * self.w + 1.0
        d = y - self.m
        self.m += d / self.w
        self.v = self.forget * self.v + d * (y - self.m)

    @property
    def mean(self) -> float:
        return self.m

    @property
    def sd(self) -> float:
        return math.sqrt((self.n0 * self.sd0 ** 2 + self.v) / (self.n0 + self.w))

    def state_dict(self) -> Dict[str, Any]:
        return {"n0": self.n0, "sd0": self.sd0, "forget": self.forget, "w": self.w, "m": self.m, "v": self.v}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        for k in ("n0", "sd0", "forget", "w", "m", "v"):
            setattr(self, k, float(d[k]))


class PolicyComparison:
    """Anytime-valid comparison of a target policy with the prior from logged decisions (module docstring)."""

    def __init__(self, cap: float = 0.5, alpha: float = 0.05):
        self.better = BettingTest(alpha, sign=1, cap=cap)
        self.worse = BettingTest(alpha, sign=-1, cap=cap)
        self.n = 0
        self.sum_x = 0.0

    @staticmethod
    def increment(pt: Sequence[float], p0: Sequence[float], pb: Sequence[float], chosen: int, y: float,
                  m: Optional[Sequence[float]] = None) -> Optional[float]:
        """Normalised doubly robust increment. With a control variate m(a) in [-1, 1] fixed before the outcome
        (e.g. the operation's running mean of the transformed outcome; m = 0 gives plain importance sampling),

            d_t = sum_a (pi_T - pi0)(a) m(a) + (pi_T - pi0)(a_t) / p_b(a_t) (y~_t - m(a_t))

        has E[d_t | past] = sum_a (pi_T - pi0)(a) E[y~ | a] = (V_T - V_0)(s_t) for ANY predictable m (y~ in [-1, 1]),
        and |d_t| <= B_t = max_a (|DM - r_a m_a| + |r_a|), r_a = (pi_T - pi0)(a) / p_b(a) (the exact worst case over
        the action drawn and the outcome), so x = d / B is in [-1, 1] with the sign of the conditional advantage
        preserved; a good m only removes variance."""
        mm = [max(-1.0, min(1.0, float(v))) for v in (m if m is not None else [0.0] * len(pt))]
        ratio = max((abs(a - c) / q for a, c, q in zip(pt, p0, pb) if q > 0), default=0.0)
        if ratio < 1e-9 or pb[chosen] <= 0:
            return None
        dm = sum((a - c) * v for a, c, v in zip(pt, p0, mm))
        # the exact worst case over every action that could be drawn and every outcome y~ in [-1, 1]
        b = max(abs(dm - (a - c) / q * v) + abs(a - c) / q for a, c, q, v in zip(pt, p0, pb, mm) if q > 0)
        yy = max(-1.0, min(1.0, float(y)))
        x = (dm + (pt[chosen] - p0[chosen]) / pb[chosen] * (yy - mm[chosen])) / b
        return max(-1.0, min(1.0, x))

    def update(self, x: float) -> None:
        self.better.update(x)
        self.worse.update(x)
        self.n += 1
        self.sum_x += x

    @property
    def w_plus(self) -> float:
        return self.better.wealth

    @property
    def w_minus(self) -> float:
        return self.worse.wealth

    def summary(self) -> Dict[str, Any]:
        return {"n": self.n, "mean_x": self.sum_x / self.n if self.n else 0.0, "wealth_better": self.w_plus,
                "wealth_worse": self.w_minus, "better_shown": self.better.rejected, "worse_shown": self.worse.rejected}

    def state_dict(self) -> Dict[str, Any]:
        return {"better": self.better.state_dict(), "worse": self.worse.state_dict(), "n": self.n, "sum_x": self.sum_x}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.better.load_state_dict(d["better"])
        self.worse.load_state_dict(d["worse"])
        self.n, self.sum_x = int(d["n"]), float(d["sum_x"])


class ExperimentBudget:
    """Which eligible decisions are experiments. rate_t = clip(rate_max / max(1, W-_X), rate_min, rate_max); an
    eligible decision is an experiment when u < rate_t and n_exp < rate_max * n_eligible + 1 (n_eligible counting
    this decision), so n_exp <= rate_max * n_eligible + 1 at every time."""

    def __init__(self, rate_max: float = 0.1, rate_min: float = 0.02, seed: int = 0):
        if not 0.0 <= rate_min <= rate_max <= 1.0:
            raise ValueError("0 <= rate_min <= rate_max <= 1")
        self.rate_max, self.rate_min = float(rate_max), float(rate_min)
        self.n_eligible, self.n_exp = 0, 0
        self.rng = random.Random(f"la-exp:{seed}")

    def rate(self, w_minus: float) -> float:
        return max(self.rate_min, min(self.rate_max, self.rate_max / max(1.0, float(w_minus))))

    def draw(self, w_minus: float) -> Tuple[bool, float]:
        self.n_eligible += 1
        r = self.rate(w_minus)
        u = self.rng.random()
        ok = u < r and self.n_exp + 1 <= self.rate_max * self.n_eligible + 1
        if ok:
            self.n_exp += 1
        return ok, r

    def state_dict(self) -> Dict[str, Any]:
        st = self.rng.getstate()
        return {"rate_max": self.rate_max, "rate_min": self.rate_min, "n_eligible": self.n_eligible,
                "n_exp": self.n_exp, "rng": [st[0], list(st[1]), st[2]]}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        self.rate_max, self.rate_min = float(d["rate_max"]), float(d["rate_min"])
        self.n_eligible, self.n_exp = int(d["n_eligible"]), int(d["n_exp"])
        st = d.get("rng")
        if st:
            self.rng.setstate((st[0], tuple(st[1]), st[2]))


# ================================================================================================ the orchestrator
def is_level(family: str) -> bool:
    """A family whose metric is not attributed to one action (no action placeholder): its predictions are levels of
    a metric after the action (e.g. the objective metric), its consequence is the change of that level."""
    from .heads import ACTION_PLACEHOLDER, ARTIFACT_PLACEHOLDER
    return ACTION_PLACEHOLDER not in family and ARTIFACT_PLACEHOLDER not in family     # RF: an artifact is attributed


def _kind_of(family: str) -> str:
    return {"bernoulli": "binary", "neg_binomial": "count", "poisson": "count", "normal": "real",
            "student_t": "real"}.get(family, "")


def candidate_components(ev: Any) -> List[Dict[str, Any]]:
    """The scoreable predictions of one ``CandidateEvaluation``: family (canonical metric), kind, goal relevance,
    predictive mean, epistemic sd, prediction id."""
    from .heads import canonical_query
    out = []
    aid = getattr(ev.action, "action_id", "")
    for p in getattr(ev, "predictions", None) or []:
        kind = _kind_of(getattr(p.dist, "family", ""))
        if not kind or p.dist.mean is None:
            continue
        m = float(p.dist.mean)
        if not math.isfinite(m):
            continue
        f = canonical_query(p.query, [aid, getattr(p, "action_id", "")]).metric
        out.append({"family": f, "kind": kind, "goal": bool(p.query.goal_relevant), "mean": m,
                    "epi": float(p.dist.epistemic_std or 0.0), "pid": p.prediction_id})
    return out


class EarnedTrust:
    """State and decision function of rule ``calibrated_residual`` (module docstring). The agent calls
    :meth:`decide` (through ``DecisionMaker``), :meth:`note` for the executed choice, :meth:`refresh` with the
    prediction registry every cycle and :meth:`verified` with every signed reading of the objective metric."""

    def __init__(self, cfg: Optional[TrustConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or TrustConfig()
        if seed is not None:
            self.cfg.seed = int(seed)
        c = self.cfg
        self.cal = LocalCalibrator(c.prior_trust, c.grid, c.shrink_n0)
        self.scale = Scale(c.scale_prior_n, c.scale_prior_sd, c.scale_forget)
        self.relevance: Dict[str, RelevanceCheck] = {}
        self.learned = PolicyComparison(c.bet_cap)          # pi_L (the residual policy in force) vs pi0
        self.raw = PolicyComparison(c.bet_cap)              # pi_X (raw knowledge, experiments) vs pi0
        self.budget = ExperimentBudget(c.exp_rate, min(c.exp_min_rate, c.exp_rate), c.seed)
        self.rng = random.Random(f"la-sample:{c.seed}")
        self.value = ValueModel(c.value_min_obs, kappa=c.relevance_kappa)
        self.value.transfer = bool(c.relevance_transfer)
        self.value.transfer_kappa = float(c.transfer_kappa)
        self._seq, self._next = 0, 1                        # decision sequence numbers (tests apply in this order)
        self._closed: Dict[int, Tuple[str, Optional[Dict[str, Any]]]] = {}
        self._ops: Dict[str, List[float]] = {}               # operation -> [weight, weighted sum of y]
        self.pending: Dict[str, Dict[str, Any]] = {}
        self.history: List[Dict[str, Any]] = []             # compact per-decision trajectory (weights, KL, outcome)
        self.counters: Dict[str, int] = {}
        self.experiments_allowed = True                     # the task's setting (agent: data_permissions)
        self.knowledge: Dict[str, Dict[str, Any]] = {}       # action -> its latest calibrated prediction (digest)

    # ---- helpers ----------------------------------------------------------------------------------------------
    def _count(self, k: str, n: int = 1) -> None:
        self.counters[k] = self.counters.get(k, 0) + n

    def relevance_of(self, f: str, declared: bool) -> Tuple[float, str]:
        if not declared:
            return 0.0, "undeclared"
        rc = self.relevance.get(f)
        if rc is None:
            rc = self.relevance[f] = RelevanceCheck(1.0, self.cfg.relevance_prior_sd, self.cfg.relevance_min_segments)
        st = rc.status
        return (0.0 if st == "contradicted" else 1.0), st

    def kl_budget(self, validated: bool) -> float:
        c = self.cfg
        d = c.kl0 * min(max(1.0, self.learned.w_plus), c.kl_max / c.kl0) / max(1.0, self.learned.w_minus)
        return d if validated else min(d, c.kl0)

    # ---- decision ---------------------------------------------------------------------------------------------
    def decide(self, evaluations: Sequence[Any], log_prior: Sequence[float], feasible: Sequence[bool], *,
               temperature: float = 1.0) -> Tuple[List[float], Dict[str, Any]]:
        """Probabilities (before the exploration floor) over the candidates and everything used."""
        c = self.cfg
        n = len(evaluations)
        T = max(float(temperature), 1e-6)
        votes = [((e.extras or {}).get("gen_votes_first", 0.0) + 0.25 * (e.extras or {}).get("gen_votes_later", 0.0))
                 if "gen_votes_first" in (e.extras or {}) else None for e in evaluations] if c.sample_votes else None
        p0, prior_info = prior_distribution(log_prior, feasible, [e.action for e in evaluations], pool=c.prior_pool,
                                            strength=c.prior_strength, temperature=T, votes=votes)
        sig = max(self.scale.sd, 1e-9)
        comps = [candidate_components(e) for e in evaluations]
        regions = [int((e.extras or {}).get("la_region", 0)) for e in evaluations]
        q, u, qraw, uraw = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
        rel_used: Dict[str, Any] = {}
        validated_any, any_goal = False, False
        rho_list: List[Optional[float]] = [None] * n
        feats: List[Dict[str, float]] = [{} for _ in range(n)]       # BMA predicted consequence per family
        feats_raw: List[Dict[str, float]] = [{} for _ in range(n)]   # its recalibrated (rho = 1) version
        epis: List[Dict[str, float]] = [{} for _ in range(n)]
        for i, (e, cs) in enumerate(zip(evaluations, comps)):
            op = e.action.operation
            for cp in cs:
                f = cp["family"]
                r, st = self.relevance_of(f, cp["goal"])
                declared = r > 0.0
                if declared:
                    any_goal = True
                    validated_any = validated_any or st == "validated"
                    rel_used[f] = st
                elif cp["goal"]:
                    continue                              # a declared family the verifier contradicts
                lvl = is_level(f)
                tgt = self.cal.target(f, level=lvl)
                if declared:
                    self.value.note_family(f, True, 0.0)  # known as goal-relevant from its first prediction
                if tgt is None:
                    continue                              # no outcome of the family observed yet: nothing known
                r_raw, r_cal = self.cal.reliabilities(f, op, regions[i])
                rho = r_raw + r_cal
                if declared:
                    rho_list[i] = rho if rho_list[i] is None else min(rho_list[i], rho)
                mu_cal = self.cal.calibrated(f, cp["mean"])
                b_f = abs(self.cal.slope(f))
                # BMA over {reference, raw model, recalibrated model}, in the family's own units. Attributed
                # declared family ("absolute" zero point): the expected consequence (an action without it has 0);
                # level family: the predicted change; undeclared family: its expected value (fill: the reference).
                base = tgt if (lvl or (declared and c.zero_point == "family")) else 0.0
                feats[i][f] = r_raw * (cp["mean"] - base) + r_cal * (mu_cal - base) + (1.0 - rho) * (tgt - base)
                feats_raw[i][f] = mu_cal - base
                epis[i][f] = (r_raw + r_cal * b_f) * cp["epi"] + (1.0 - rho) * self.cal.target_se(f) * (tgt != base)
                self.value.note_family(f, declared, 0.0 if (declared or lvl) else tgt - base,
                                       math.sqrt(self.cal.base[f]._g_var()) if f in self.cal.base else None)
        if c.interactions:                                   # attributed consequences need the action to work out:
            for i, cs in enumerate(comps):                     # p_f(a) x the declared predicted consequence of a
                decl = sum(v for f, v in feats[i].items() if f in self.value.declared and not is_level(f))
                decl_raw = sum(v for f, v in feats_raw[i].items() if f in self.value.declared and not is_level(f))
                for cp in cs:
                    f = cp["family"]
                    if cp["kind"] == "binary" and not cp["goal"] and f in feats[i]:
                        feats[i][f + INTERACTION] = feats[i][f] * decl
                        feats_raw[i][f + INTERACTION] = feats_raw[i][f] * decl_raw
                        epis[i][f + INTERACTION] = epis[i].get(f, 0.0) * abs(decl)
                        self.value.note_family(f + INTERACTION, False, 0.0, None)
        coef = self.value.coefficients()
        for i in range(n):
            x = {f: feats[i].get(f, self.value.fill.get(f, 0.0)) for f in coef}
            q[i] = sum(coef[f] * x[f] for f in coef)
            u[i] = math.sqrt(sum((coef[f] * epis[i].get(f, 0.0)) ** 2 for f in coef)
                             + self.value.param_var(x, coef))
            qraw[i] = sum(coef[f] * feats_raw[i].get(f, self.value.fill.get(f, 0.0)) for f in coef)
            uraw[i] = math.sqrt(sum((coef[f] * epis[i].get(f, 0.0)) ** 2 for f in coef))
        transferred_only = (not validated_any) and self.value.transferred_only(coef)
        validated_any = validated_any or any(f not in self.value.declared for f in coef)
        for i, e in enumerate(evaluations):                # the latest calibrated prediction of each offered action
            if rho_list[i] is not None and feasible[i]:
                self.knowledge[_content_key(e.action)] = {
                    "text": f"{e.action.operation}({_args_text(e.action)})", "rho": float(rho_list[i]),
                    "pred": sum(feats[i].get(f, 0.0) for f in self.value.declared), "q": q[i]}
        if len(self.knowledge) > 512:
            for k in list(self.knowledge)[:len(self.knowledge) - 512]:
                del self.knowledge[k]
        vals = [(q[i] - c.kappa_u * u[i]) / sig for i in range(n)]
        centre = sum(p * v for p, v in zip(p0, vals))
        v = [max(-c.adv_clip, min(c.adv_clip, x - centre)) for x in vals]
        budget = self.kl_budget(validated_any)
        if transferred_only:                                # authority from an earlier objective's evidence alone
            budget = min(budget, c.transfer_kl_factor * c.kl0)
        pi_l, alpha, k_l = kl_tilt(p0, v, budget, c.alpha_max)
        info: Dict[str, Any] = {
            "pi0": p0, "pi_learned": pi_l, "alpha": alpha, "kl": k_l, "kl_budget": budget, "Q": q, "U": u, "V": v,
            "Q_raw": qraw, "sigma": sig, "y_mean": self.scale.mean, "reliability": rho_list, "regions": regions,
            "relevance": rel_used, "validated": validated_any, "experiment": False, "coef": coef,
            "features": feats, "prior": prior_info,
            "wealth_learned": [self.learned.w_plus, self.learned.w_minus],
            "wealth_raw": [self.raw.w_plus, self.raw.w_minus]}
        probs = pi_l
        eligible = (c.experiments and self.experiments_allowed and any_goal
                    and sum(1 for f in feasible if f) >= 2)
        if eligible:
            go, rate = self.budget.draw(self.raw.w_minus)
            info["experiment_rate"] = rate
            if go:
                # posterior sampling of the untrusted (rho = 1) knowledge: one draw per candidate
                cs_ = self.value.coefficients(sample=True, rng=self.rng) or coef
                xs = [sum(cs_[f] * (feats_raw[i].get(f, self.value.fill.get(f, 0.0))
                                    + epis[i].get(f, 0.0) * self.rng.gauss(0.0, 1.0)) for f in cs_) / sig
                      for i in range(n)]
                cx = sum(p * x for p, x in zip(p0, xs))
                vx = [max(-c.adv_clip, min(c.adv_clip, x - cx)) for x in xs]
                pi_x, ax, kx = kl_tilt(p0, vx, max(c.exp_kl, budget), c.alpha_max)
                probs = [0.5 * a + 0.5 * b for a, b in zip(pi_x, p0)]
                info.update(experiment=True, pi_experimental=pi_x, alpha_experimental=ax, kl_experimental=kx,
                            V_experimental=vx)
                self._count("experiments")
        if not info["experiment"] and c.follow_temperature < 1.0:
            info["pi_rule"] = probs                             # the distribution before sharpening (recorded)
            if c.sharpen_level in ("class", "class_split"):
                probs = sharpen_classes(probs, [_class_key(e.action) for e in evaluations], c.follow_temperature,
                                        within=c.sharpen_level == "class")
            elif c.sharpen_level == "candidate":
                probs = sharpen(probs, c.follow_temperature)
            else:
                raise ValueError(f"unknown la.sharpen_level {c.sharpen_level!r} (candidate | class | class_split)")
            info["sharpen_level"] = c.sharpen_level
        self._count("decisions")
        return probs, info

    def note(self, decision_id: str, chosen: int, probabilities: Sequence[float], evaluations: Sequence[Any],
             info: Mapping[str, Any]) -> None:
        """Remember the executed choice: its registered predictions (to score when they resolve) and the numbers of
        the off-policy tests (fixed before the outcome)."""
        e = evaluations[chosen]
        comps = candidate_components(e)
        region = (info.get("regions") or [0] * len(evaluations))[chosen]
        goal = [cp["pid"] for cp in comps if self.relevance_of(cp["family"], cp["goal"])[0] > 0]
        self._seq += 1
        self.pending[decision_id] = {
            "op": e.action.operation, "key": _content_key(e.action), "region": region,
            "comps": {cp["pid"]: {"family": cp["family"], "kind": cp["kind"], "goal": cp["goal"],
                                  "mean": cp["mean"]} for cp in comps},
            "goal_pids": goal, "done": [], "values": {}, "chosen": int(chosen),
            "pb": [float(x) for x in probabilities], "pi0": list(info["pi0"]), "pi_l": list(info["pi_learned"]),
            "m_y": [self._op_mean(ev.action.operation) for ev in evaluations],
            "pi_x": list(info["pi_experimental"]) if info.get("experiment") else None,
            "y_mean": float(info["y_mean"]), "sigma": float(info["sigma"]), "age": 0,
            "x": dict((info.get("features") or [{}] * len(evaluations))[chosen]), "seq": self._seq,
            "alpha": float(info["alpha"]), "kl": float(info["kl"]), "experiment": bool(info.get("experiment"))}

    # ---- outcomes ---------------------------------------------------------------------------------------------
    def result(self, decision_id: str, issued: Iterable[str]) -> int:
        """The executed result of a noted decision: ``issued`` = the canonical metrics of the outcomes the environment
        declared for it. An attributed goal family (with an action placeholder) the environment did not declare is
        an outcome that will never be reported because nothing was produced: its realised value is 0 (a level
        family is left to its reading). Returns the number of goal predictions closed this way."""
        st = self.pending.get(decision_id)
        if st is None:
            return 0
        issued = set(issued)
        n = 0
        for pid in st["goal_pids"]:
            f = st["comps"][pid]["family"]
            if pid not in st["done"] and not is_level(f) and f not in issued:
                st["done"].append(pid)
                st["values"][pid] = 0.0
                n += 1
        if n:
            self._count("attributed_absent", n)
        return n

    def refresh(self, registry: Any) -> int:
        """Score every newly resolved prediction of a pending decision; close a decision when its goal-relevant
        predictions are final (its realised goal consequence y feeds the scale, the relevance checks and the
        off-policy tests). Returns the number of predictions scored."""
        scored = 0
        for did in list(self.pending):
            st = self.pending[did]
            st["age"] += 1
            for pid, cp in st["comps"].items():
                if pid in st["done"]:
                    continue
                try:
                    rec = registry.get(pid)
                except Exception:  # noqa: BLE001 — unknown id (e.g. a registry of another run): never scored
                    st["done"].append(pid)
                    continue
                if rec.resolved_at is None:
                    continue
                st["done"].append(pid)
                if rec.nll is None or rec.resolved_value is None or str(rec.resolved_status) != "observed":
                    continue
                y = float(rec.resolved_value)
                before = self.cal.last(cp["family"]) if is_level(cp["family"]) else None
                self.cal.observe(cp["family"], cp["kind"], st["op"], st["key"], st["region"], -float(rec.nll), y,
                                 cp["mean"])
                # the realised consequence: the attributed outcome, or a level family's change since its last reading
                yc = y - (before if before is not None else y) if is_level(cp["family"]) else y
                st["values"][pid] = yc
                scored += 1
                if cp["goal"]:
                    rc = self.relevance.get(cp["family"])
                    if rc is not None:
                        rc.add_outcome(yc)
            final = all(pid in st["done"] for pid in st["goal_pids"])
            lag = self._seq - int(st.get("seq", self._seq))
            if final or st["age"] > self.cfg.stale_refreshes or lag > self.cfg.max_lag:
                # a decision whose goal outcome never arrives (e.g. a reading nobody takes) is closed without a test
                # increment once max_lag later decisions exist: the decision-ordered tests must not stall on it
                self._closed[int(st.get("seq", -1))] = (did, st if final else None)
                del self.pending[did]
        self._drain()
        if scored:
            self._count("scored", scored)
        return scored

    def _op_mean(self, op: str) -> Optional[float]:
        o = self._ops.get(op)
        return None if not o or o[0] <= 0 else o[1] / o[0]

    def _drain(self) -> None:
        """Apply closed decisions to the sequential tests in DECISION order (an increment's bet may use only
        increments of earlier decisions: the test stays a supermartingale when outcomes arrive out of order)."""
        while self._next in self._closed:
            did, st = self._closed.pop(self._next)
            if st is not None:
                self._close(did, st)
            self._next += 1
        if len(self._closed) > 4096 and not self.pending:   # a gap that can never fill (e.g. a restore): skip it
            self._next = min(self._closed)
            self._drain()

    def _close(self, did: str, st: Dict[str, Any]) -> None:
        y = sum(st["values"].get(pid, 0.0) for pid in st["goal_pids"])   # realised goal consequence (0 if none)
        tr = lambda v: (v - st["y_mean"]) / (self.cfg.y_clip * max(st["sigma"], 1e-9))   # noqa: E731
        yt = tr(y)
        m = [tr(v) if v is not None else 0.0 for v in st.get("m_y") or [None] * len(st["pi0"])] \
            if self.cfg.ope_dr else None
        xl = PolicyComparison.increment(st["pi_l"], st["pi0"], st["pb"], st["chosen"], yt, m)
        if xl is not None:
            self.learned.update(xl)
        o = self._ops.setdefault(st["op"], [0.0, 0.0])    # the control variate: per-operation running mean of y
        o[0] = 0.98 * o[0] + 1.0
        o[1] = 0.98 * o[1] + y
        if st["pi_x"] is not None:
            xx = PolicyComparison.increment(st["pi_x"], st["pi0"], st["pb"], st["chosen"], yt, m)
            if xx is not None:
                self.raw.update(xx)
        if st["goal_pids"] or self.value.declared:
            self.scale.add(y)
        # the goal signal is known when the decision has no goal-relevant outcome (an action without an attributed
        # outcome contributes 0) or when at least one of its goal-relevant outcomes was observed (an unobservable one,
        # e.g. the objective metric the verifier reads only at its audits, is unknown, not 0)
        observed = (not st["goal_pids"]) or any(pid in st["values"] for pid in st["goal_pids"])
        if self.value.declared and observed:             # a goal signal exists and this decision's is known: Q learns
            real: Dict[str, float] = {}
            for pid, v in st["values"].items():
                f = st["comps"][pid]["family"]
                if f not in self.value.declared:
                    real[f] = v
            if self.cfg.interactions:
                xd = sum(v for f, v in (st.get("x") or {}).items() if f in self.value.declared and not is_level(f))
                real[DECLARED_KEY] = xd
                for f in list(real):
                    if f != DECLARED_KEY and st["comps"].get(next((p for p in st["values"]
                                                                   if st["comps"][p]["family"] == f), ""), {}
                                                            ).get("kind") == "binary":
                        real[f + INTERACTION] = real[f] * xd
            self.value.add(st.get("x") or {}, real, y)
        self.history.append({"decision_id": did, "y": y, "alpha": st["alpha"], "kl": st["kl"],
                             "experiment": st["experiment"], "x_learned": xl})
        self.history = self.history[-4096:]

    def verified(self, value: float, ts: float, key: str = "") -> None:
        """A signed reading of the objective metric of objective ``key`` (closes a segment of every relevance
        check)."""
        for rc in self.relevance.values():
            rc.verified(value, ts, key)

    def transfer_from(self, state: Mapping[str, Any]) -> Dict[str, Any]:
        """Relevance as lifetime knowledge: the undeclared families whose relevance an earlier objective validated
        (``state``: an earlier ``EarnedTrust.state_dict``) become shrunk, sd-inflated priors of this one's relevance
        and stacking weights (``la.relevance_transfer``). Own evidence updates them; a contradicting sign drops them.
        Declared families and every calibration statistic start fresh. Returns what was transferred."""
        c = self.cfg
        old = ValueModel(c.value_min_obs, kappa=c.relevance_kappa)
        if not state.get("value"):
            return {}
        old.load_state_dict(state["value"])
        rel = old.relevance()
        coef = old.summary().get("value_coef", {})
        got: Dict[str, Any] = {}
        for f, r in rel.items():
            if not r["status"].startswith("validated"):
                continue
            m, sd = float(r["r"]), float(r["sd"])
            self.value.prior_rel[f] = (c.transfer_shrink * m, math.sqrt(sd ** 2 + (c.transfer_inflate * m) ** 2))
            if f in coef:
                w, sw = coef[f]
                self.value.prior_val[f] = (c.transfer_shrink * w, math.sqrt(sw ** 2 + (c.transfer_inflate * w) ** 2))
            self.value.note_family(f, False, old.fill.get(f, 0.0), old.scale.get(f))
            got[f] = {"relevance_prior": self.value.prior_rel[f], "weight_prior": self.value.prior_val.get(f)}
        self.value._rel_cache = None
        self.value._fit_reset()
        self._count("transferred_families", len(got))
        return got

    def digest_text(self) -> str:
        """Data lines for the proposer (``CamLiveAgent.set_digest_block``): the actions whose goal-relevant
        consequence CAM predicts reliably (reliability >= ``digest_min_reliability``), highest and lowest predicted
        consequence first. No instruction; empty while nothing is reliable."""
        c = self.cfg
        rows = [k for k in self.knowledge.values() if k["rho"] >= c.digest_min_reliability]
        if not rows:
            return ""
        rows.sort(key=lambda k: -k["pred"])
        n = max(1, c.digest_lines)
        pick = rows[:n - n // 3] + [r for r in rows[::-1][:n // 3] if r not in rows[:n - n // 3]]
        return "\n".join(f"predicted goal-relevant outcome of {k['text']}: {k['pred']:.3g} (reliability {k['rho']:.2f})"
                         for k in pick)

    # ---- reporting / persistence --------------------------------------------------------------------------------
    def summary(self) -> Dict[str, Any]:
        return {"skill": self.cal.skill(), "value": self.value.summary(), "learned_vs_prior": self.learned.summary(),
                "raw_vs_prior": self.raw.summary(),
                "relevance": {f: {"status": r.status, "segments": len(r.segments), "posterior": r.posterior()}
                              for f, r in self.relevance.items()},
                "scale": {"mean": self.scale.mean, "sd": self.scale.sd}, "counters": dict(self.counters),
                "budget": {"n_eligible": self.budget.n_eligible, "n_exp": self.budget.n_exp},
                "pending": len(self.pending)}

    def state_dict(self) -> Dict[str, Any]:
        return {"cfg": dataclasses.asdict(self.cfg), "cal": self.cal.state_dict(), "scale": self.scale.state_dict(),
                "relevance": {k: v.state_dict() for k, v in self.relevance.items()},
                "learned": self.learned.state_dict(), "raw": self.raw.state_dict(),
                "budget": self.budget.state_dict(), "pending": self.pending, "history": self.history[-512:],
                "counters": dict(self.counters), "knowledge": self.knowledge, "value": self.value.state_dict(),
                "seq": [self._seq, self._next], "closed": {str(k): list(v) for k, v in self._closed.items()},
                "ops": self._ops}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        if not d:
            return
        self.cal.load_state_dict(d["cal"])
        self.scale.load_state_dict(d["scale"])
        self.relevance = {k: RelevanceCheck.from_state(v) for k, v in d.get("relevance", {}).items()}
        self.learned.load_state_dict(d["learned"])
        self.raw.load_state_dict(d["raw"])
        self.budget.load_state_dict(d["budget"])
        self.pending = {k: dict(v) for k, v in d.get("pending", {}).items()}
        self.history = list(d.get("history", []))
        self.counters = dict(d.get("counters", {}))
        self.knowledge = {k: dict(v) for k, v in d.get("knowledge", {}).items()}
        if d.get("value"):
            self.value.load_state_dict(d["value"])
        self._seq, self._next = (int(x) for x in d.get("seq", [0, 1]))
        self._closed = {int(k): (v[0], v[1]) for k, v in d.get("closed", {}).items()}
        self._ops = {k: [float(a), float(b)] for k, (a, b) in d.get("ops", {}).items()}
        for st in self.pending.values():                    # pending decisions of an older state: give them a seq
            if "seq" not in st:
                self._seq += 1
                st["seq"] = self._seq


def _args_text(a: Any) -> str:
    import json
    return json.dumps(getattr(a, "arguments", {}) or {}, sort_keys=True, default=str)[:160]


def _content_key(a: Any) -> str:
    try:
        from .candidates import content_key
        return content_key(a)
    except Exception:  # noqa: BLE001
        return f"{getattr(a, 'operation', '')}:{sorted((getattr(a, 'arguments', {}) or {}).items())!r}"
