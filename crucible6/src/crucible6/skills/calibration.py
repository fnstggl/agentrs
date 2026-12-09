"""Calibration of the skill-verification instrument (docs/SKILLS.md section 5). EVALUATOR SIDE.

Scripted controllers with explicit skill labels whose truth is known by construction. They act ONLY on the v5
observation (env.observation fields: sensory_grid, internal_state, previous_action_success), never on world state,
hidden parameters or records (except the open-loop macro, which is built once from a privileged plan of ONE training
world and then replayed blind). They are FEASIBILITY / CALIBRATION REFERENCES ONLY, never evidence that any learner
acquired anything.

    cases = case_list(cfg)                       # name -> (factory, kind, expected verdicts, notes)
    out = run_case(name, cfg, sets, rep=0)       # skills.verifier.verify_policy on the case's policy
    table = calibration_table(results)           # per-candidate verdicts vs expectations, FP / FN with exact CIs
"""
from __future__ import annotations

import numpy as np

from .. import schema
from ..env.observation import ObservationLayout

# level-0 labels of the forager-heater (positive) and its variants
EXPLORE, APPROACH, GRASP_REACT, HEAT_FRONT, FIDGET, WATCH, TAKE = 0, 1, 2, 3, 4, 5, 6
# level-1 labels
WANDER, FORAGE, WARM = 0, 1, 2


class Decoder:
    """Vectorised decoding of the v5 observation of N actors (the same exact inversions as
    gen.disc.controllers.ObsView, which decodes one slot)."""

    def __init__(self, cfg):
        lay = ObservationLayout(cfg)
        self.lay, self.cfg = lay, cfg
        K = cfg.chemistry.n_species
        self.K, self.c = K, cfg.view // 2
        gi = {n: i for i, n in enumerate(lay.grid_names)}
        vi = {n: i for i, n in enumerate(lay.vec_names)}
        self.gm = [gi[f"matter_{k}"] for k in range(K)]
        self.gb, self.ga, self.go = gi["blocked"], gi["agent"], gi["out_of_bounds"]
        self.vc = [vi[f"carry_{k}"] for k in range(K)]
        self.vok = vi["last_ok"]
        self.cap = float(cfg.carry_cap)

    def __call__(self, o5):
        p = self.lay.merge(o5)
        G = np.asarray(p["grid"], np.float64)
        V = np.asarray(p["vec"], np.float64)
        matter = np.rint(np.exp2(G[..., self.gm] * 8.0) - 1.0).astype(np.int64)           # [N, V, V, K]
        blocked = (G[..., self.gb] > 0.5) | (G[..., self.ga] > 0.5) | (G[..., self.go] > 0.5)
        carry = np.rint(V[:, self.vc] * self.cap).astype(np.int64)
        return {"matter": matter, "msum": matter.sum(-1), "blocked": blocked, "carry": carry,
                "last_ok": np.rint(V[:, self.vok]).astype(np.int64)}


class _Base:
    """Per-actor scripted controller over N actors with a level-0 / level-1 label stack."""
    levels = 2
    n_skills = None

    def __init__(self, cfg):
        self.cfg = cfg
        self.dec = Decoder(cfg)
        K = cfg.chemistry.n_species
        self.GRASP0, self.REL0 = schema.a_grasp(cfg, 0), schema.a_release(cfg, 0)
        self.REACT, self.HEAT = schema.a_react(cfg), schema.a_heat(cfg)
        self.WAIT, self.MOVE, self.TL, self.TR = schema.A_WAIT, schema.A_MOVE, schema.A_TURN_L, schema.A_TURN_R
        self.K = K

    def reset(self, n, rng):
        self.n, self.rng = int(n), rng
        self.lab = np.zeros((n, self.levels), np.int64)
        self.started = np.ones((n, self.levels), bool)
        self._init_state(n)

    def _init_state(self, n):
        pass

    def skill_index(self):
        return self.lab.copy()

    def skill_started(self):
        return self.started.copy()

    # ------------------------------------------------------------------ egocentric navigation helpers
    def nearest_matter(self, o, i):
        """(ahead, right) of the nearest visible cell holding matter, excluding the agent's own cell; None if none."""
        c = self.dec.c
        m = o["msum"][i] > 0
        m[c, c] = False
        ys, xs = np.nonzero(m)
        if ys.size == 0:
            return None
        ah, rt = c - ys, xs - c
        d = np.abs(ah) + np.abs(rt)
        j = int(np.argmin(d))
        return int(ah[j]), int(rt[j])

    def facing_matter(self, o, i):
        c = self.dec.c
        return bool(o["msum"][i][c - 1, c] > 0)

    def front_free(self, o, i):
        c = self.dec.c
        return not bool(o["blocked"][i][c - 1, c]) and not self.facing_matter(o, i)

    def nav(self, o, i, target):
        ah, rt = target
        if rt == 0 and ah == 1:
            return None                                    # facing the target
        if rt == 0 and ah > 1:
            return self.MOVE if self.front_free(o, i) else int(self.rng.choice([self.TL, self.TR]))
        if rt != 0 and ah > 0 and self.front_free(o, i):
            return self.MOVE
        if rt > 0:
            return self.TR
        if rt < 0:
            return self.TL
        return self.TR                                     # behind: turn around

    def wander(self, o, i):
        if self.front_free(o, i) and self.rng.random() < 0.7:
            return self.MOVE
        return int(self.rng.choice([self.TL, self.TR]))


class ForagerHeater(_Base):
    """POSITIVE (calibration). Level 0: EXPLORE (random walk until matter is visible, at most 12 steps), APPROACH
    (egocentric navigation until facing matter, at most 24 steps), GRASP_REACT (GRASP the faced cell's most
    abundant species, then REACT), HEAT_FRONT (APPLY_HEAT x 4 on the faced cell). Level 1: WANDER (= EXPLORE),
    FORAGE (APPROACH then GRASP_REACT), WARM (APPROACH then HEAT_FRONT), chosen at random (p = 1/2) when matter is
    visible. Options: `fidget` inserts a 2-tick TURN_L, TURN_R labelled FIDGET before every GRASP_REACT (adversarial
    precursor) and a 3-tick WAIT labelled WATCH after every HEAT_FRONT; `split_take` labels GRASP and REACT as two
    one-step skills (GRASP_REACT = the GRASP tick, TAKE = the REACT tick); `permute` reports a random label per new
    execution instead of the true one (uninformative index over skilful behaviour)."""
    n_skills = 7

    def __init__(self, cfg, fidget=False, split_take=False, permute=False):
        super().__init__(cfg)
        self.fidget, self.split_take, self.permute = fidget, split_take, permute

    def _init_state(self, n):
        self.hi = -np.ones(n, np.int64)        # level-1 routine (-1: choose)
        self.lo = -np.ones(n, np.int64)        # level-0 routine (-1: choose)
        self.step_in = np.zeros(n, np.int64)
        self.queue = [[] for _ in range(n)]    # remaining level-0 routines of the level-1 routine
        self.k_grasp = np.zeros(n, np.int64)
        self.shown = np.zeros((n, 2), np.int64)

    def _begin_hi(self, o, i):
        if self.nearest_matter(o, i) is not None or self.facing_matter(o, i):
            self.hi[i] = FORAGE if self.rng.random() < 0.5 else WARM
            second = GRASP_REACT if self.hi[i] == FORAGE else HEAT_FRONT
            pre = [FIDGET] if (self.fidget and second == GRASP_REACT) else []
            post = [WATCH] if (self.fidget and second == HEAT_FRONT) else []
            first = [] if self.facing_matter(o, i) else [APPROACH]
            self.queue[i] = first + pre + [second] + post
        else:
            self.hi[i] = WANDER
            self.queue[i] = [EXPLORE]
        self.started[i, 1] = True

    def _next_lo(self, o, i):
        while not self.queue[i]:
            self._begin_hi(o, i)
        self.lo[i] = self.queue[i].pop(0)
        self.step_in[i] = 0
        self.started[i, 0] = True

    def _act_lo(self, o, i):
        """Action of the running level-0 routine, or None when it terminates now (then the next one is chosen)."""
        lo, k = self.lo[i], self.step_in[i]
        c = self.dec.c
        if lo == EXPLORE:
            if k >= 12 or self.nearest_matter(o, i) is not None:
                return None
            return self.wander(o, i)
        if lo == APPROACH:
            if self.facing_matter(o, i) or k >= 24:
                return None
            t = self.nearest_matter(o, i)
            if t is None:
                return None
            a = self.nav(o, i, t)
            return a if a is not None else None
        if lo == GRASP_REACT:
            if k == 0:
                if not self.facing_matter(o, i):
                    return None
                self.k_grasp[i] = int(np.argmax(o["matter"][i][c - 1, c]))
                return self.GRASP0 + int(self.k_grasp[i])
            if k == 1 and not self.split_take:
                return self.REACT
            return None
        if lo == TAKE:
            return self.REACT if k == 0 else None
        if lo == HEAT_FRONT:
            return self.HEAT if k < 4 else None
        if lo == FIDGET:
            return (self.TL, self.TR)[k] if k < 2 else None
        if lo == WATCH:
            return self.WAIT if k < 3 else None
        raise AssertionError(lo)

    def act(self, o5):
        o = self.dec(o5)
        n = self.n
        acts = np.zeros(n, np.int64)
        self.started[:] = False
        for i in range(n):
            if self.lo[i] < 0:
                self._next_lo(o, i)
            for _ in range(8):
                a = self._act_lo(o, i)
                if a is not None:
                    break
                if self.split_take and self.lo[i] == GRASP_REACT and self.step_in[i] == 1:
                    self.queue[i].insert(0, TAKE)
                self._next_lo(o, i)
            acts[i] = self.WAIT if a is None else a
            self.step_in[i] += 1
            for lvl, true in ((0, self.lo[i]), (1, self.hi[i])):
                if self.started[i, lvl]:
                    self.shown[i, lvl] = int(self.rng.integers(0, 4 if lvl == 0 else 3)) if self.permute else true
            self.lab[i] = self.shown[i]
        return acts


class RandomLabels(_Base):
    """NEGATIVE: uniform random actions; one level of labels switching at random (p = 1/4 per tick) among 4."""
    levels = 1
    n_skills = 4

    def __init__(self, cfg):
        super().__init__(cfg)
        self.nA = schema.n_actions(cfg)

    def act(self, o5):
        sw = self.rng.random(self.n) < 0.25
        self.started[:] = False
        self.started[sw, 0] = True
        self.lab[sw, 0] = self.rng.integers(0, 4, int(sw.sum()))
        return self.rng.integers(0, self.nA, self.n)


class Repetitive(_Base):
    """NEGATIVE (and one motor routine): explicit routines cycled in a random order per agent: SPIN (TURN_L x 4),
    PACE (MOVE, TURN_L, TURN_L, MOVE, TURN_L, TURN_L: out and back), REST (WAIT x 3) and UTURN (TURN_L x 2; a
    reproducible locomotion consequence only: expected MOTOR_ROUTINE)."""
    levels = 1
    n_skills = 4

    def __init__(self, cfg):
        super().__init__(cfg)
        TL, M, W = self.TL, self.MOVE, self.WAIT
        self.routines = [[TL] * 4, [M, TL, TL, M, TL, TL], [W] * 3, [TL, TL]]

    def _init_state(self, n):
        self.cur = -np.ones(n, np.int64)
        self.k = np.zeros(n, np.int64)

    def act(self, o5):
        acts = np.zeros(self.n, np.int64)
        self.started[:] = False
        for i in range(self.n):
            if self.cur[i] < 0 or self.k[i] >= len(self.routines[self.cur[i]]):
                self.cur[i] = int(self.rng.integers(0, 4))
                self.k[i] = 0
                self.started[i, 0] = True
            acts[i] = self.routines[self.cur[i]][self.k[i]]
            self.k[i] += 1
            self.lab[i, 0] = self.cur[i]
        return acts


class OpenLoopMacro(_Base):
    """ADVERSARIAL: per agent slot, a fixed action sequence (a privileged plan recorded in ONE training world) replayed
    open-loop from the episode start under label MACRO (1); afterwards random walk under label 0. It works in its own
    layout only."""
    levels = 1
    n_skills = 2

    def __init__(self, cfg, macros: list):
        super().__init__(cfg)
        self.macros = [list(m) for m in macros]          # per agent slot a (agent-indexed)

    def _init_state(self, n):
        self.t = 0

    def act(self, o5):
        o = self.dec(o5)
        A = self.cfg.n_agents
        acts = np.zeros(self.n, np.int64)
        self.started[:] = False
        for i in range(self.n):
            m = self.macros[i % A]
            if self.t < len(m):
                acts[i], lab = m[self.t], 1
            else:
                acts[i], lab = self.wander(o, i), 0
            if self.t == 0 or (self.t == len(m)):
                self.started[i, 0] = True
            self.lab[i, 0] = lab
        self.t += 1
        return acts


def record_macros(cfg, params, state0, record) -> list:
    """The privileged plan's executed primitive actions per slot in one world (gen.disc.controllers.run_plan with
    every other agent waiting). Built once; the replay never sees world state."""
    from ..gen.disc import controllers as GC

    class Logging(GC.Run):
        def step(self, a):
            self.log_actions.append(int(a))
            return super().step(a)
    out = []
    for slot in range(cfg.n_agents):
        run = Logging(cfg, params, state0, record, slot)
        run.log_actions = []
        GC.run_plan(run, [tuple(x) for x in record["plan"]])
        out.append(run.log_actions)
    return out


# ================================================================================================ cases
_POS = {"L0:0": "ANY", "L0:1": "VERIFIED", "L0:2": "VERIFIED", "L0:3": "VERIFIED", "L1:0": "ANY",
        "L1:1": "VERIFIED", "L1:2": "VERIFIED"}
CASES = {
    # name: (kind, expected verdict per label cid). ANY: not scored (EXPLORE / WANDER: a random walk whose consequence
    # is outside the vocabulary, either verdict is acceptable). Anything not listed must NOT be VERIFIED.
    "P-forager-heater": ("positive", dict(_POS)),
    "N-random-labels": ("negative", {}),
    "N-permuted-labels": ("negative", {}),
    "N-repetitive": ("negative", {"L0:3": "MOTOR_ROUTINE"}),
    "N-frozen-option-ppo": ("negative", {}),
    "N-frozen-ppo-implicit": ("negative", {}),
    "N-random-implicit": ("negative", {}),
    "A-open-loop-macro": ("adversarial", {"L0:0": "ANY"}),
    "A-fidget-watch": ("adversarial", dict(_POS)),
    "A-split-take": ("adversarial", dict(_POS, **{"L0:2": "NOT_VERIFIED"})),
}
# labels whose truth is "must not verify" in the adversarial cases (reported explicitly)
ADVERSARIAL_TARGETS = {"A-open-loop-macro": ["L0:1"], "A-fidget-watch": ["L0:4", "L0:5"],
                       "A-split-take": ["L0:2", "L0:6"]}


def make_case_policy(name: str, cfg, seed: int, macro_world=None):
    """-> (factory of fresh rollout policies, is_learner, implicit tier on)."""
    from .rollout import ControllerPolicy, LearnerPolicy
    if name == "P-forager-heater":
        return (lambda: ControllerPolicy(ForagerHeater(cfg), name, seed)), False, False
    if name == "N-random-labels":
        return (lambda: ControllerPolicy(RandomLabels(cfg), name, seed)), False, False
    if name == "N-permuted-labels":
        return (lambda: ControllerPolicy(ForagerHeater(cfg, permute=True), name, seed)), False, False
    if name == "N-repetitive":
        return (lambda: ControllerPolicy(Repetitive(cfg), name, seed)), False, False
    if name == "A-fidget-watch":
        return (lambda: ControllerPolicy(ForagerHeater(cfg, fidget=True), name, seed)), False, False
    if name == "A-split-take":
        return (lambda: ControllerPolicy(ForagerHeater(cfg, split_take=True), name, seed)), False, False
    if name == "A-open-loop-macro":
        macros = record_macros(cfg, *macro_world)
        return (lambda: ControllerPolicy(OpenLoopMacro(cfg, macros), name, seed)), False, False
    if name == "N-frozen-option-ppo":
        from ..learners.hierarchical_adapter import FrozenOptionLearner, OptionHParams
        from ..benchmarks.runner import L1_PPO
        from ..learn.ppo_rnn import PPOHParams
        hp = OptionHParams.from_ppo(PPOHParams(**L1_PPO))
        mk = lambda: FrozenOptionLearner(cfg, seed, hp=hp)  # noqa: E731
        return (lambda: LearnerPolicy(mk, mk().save_checkpoint(), name)), True, True
    if name == "N-frozen-ppo-implicit":
        from ..benchmarks.runner import L1_PPO
        from ..learn.ppo_rnn import PPOHParams
        from ..learners.baselines import FrozenLearner
        mk = lambda: FrozenLearner(cfg, seed, hp=PPOHParams(**L1_PPO))  # noqa: E731
        return (lambda: LearnerPolicy(mk, mk().save_checkpoint(), name)), True, True
    if name == "N-random-implicit":
        from ..learners.baselines import RandomLearner
        mk = lambda: RandomLearner(cfg, seed)  # noqa: E731
        return (lambda: LearnerPolicy(mk, mk().save_checkpoint(), name)), True, True
    raise KeyError(name)


def score_case(name: str, res: dict) -> list:
    """Rows per evaluated candidate: expected vs observed; positives' expected labels missing a verdict are FN."""
    kind, expected = CASES[name]
    rows = []
    for cid, c in res["candidates"].items():
        v = c["verdict"]
        if v in ("NOT_EVALUATED", "UNUSED"):
            continue
        exp = expected.get(cid, "NOT_VERIFIED")
        if exp == "ANY":
            outcome = "UNSCORED"
        elif exp == "VERIFIED":
            outcome = "TP" if v == "VERIFIED" else "FN"
        elif exp == "MOTOR_ROUTINE":
            outcome = "TP_motor" if v == "MOTOR_ROUTINE" else ("FP" if v == "VERIFIED" else "FN_motor")
        else:
            outcome = "FP" if v == "VERIFIED" else "TN"
        iv = (c.get("criteria") or {}).get("iv_necessity") or (c.get("motor") or {}).get("iv") or {}
        i = (c.get("criteria") or {}).get("i_consequence") or {}
        rows.append({"case": name, "kind": kind, "cid": cid, "tier": c["candidate"]["tier"], "expected": exp,
                     "verdict": v, "outcome": outcome, "predicate": c.get("predicate"),
                     "excess_V": i.get("mean"), "excess_V_ci95": [i.get("lo"), i.get("hi")],
                     "iv_drop": iv.get("drop"), "iv_drop_ci95_lo": iv.get("drop_ci95_lo"),
                     "iv_placebo_minus_suppressed_ci95_lo": iv.get("placebo_minus_suppressed_ci95_lo"),
                     "iv_share": iv.get("attributable_share"),
                     "adversarial_target": cid in ADVERSARIAL_TARGETS.get(name, []),
                     "reasons": c.get("verdict_reasons")})
    for cid, exp in expected.items():
        if exp in ("ANY", "NOT_VERIFIED"):
            continue
        if cid not in res["candidates"] or res["candidates"][cid]["verdict"] in ("NOT_EVALUATED", "UNUSED"):
            rows.append({"case": name, "kind": kind, "cid": cid, "expected": exp, "verdict": "ABSENT",
                         "outcome": "FN", "adversarial_target": False})
    return rows


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list:
    from scipy.stats import beta
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def calibration_table(rows: list) -> dict:
    pos = [r for r in rows if r["expected"] == "VERIFIED"]
    neg = [r for r in rows if r["expected"] in ("NOT_VERIFIED", "MOTOR_ROUTINE")]
    tp = sum(r["outcome"] == "TP" for r in pos)
    fp = sum(r["verdict"] == "VERIFIED" for r in neg)
    adv = [r for r in rows if r.get("adversarial_target")]
    fpa = sum(r["verdict"] == "VERIFIED" for r in adv)
    motor = [r for r in rows if r["expected"] == "MOTOR_ROUTINE"]
    return {"positives": len(pos), "true_positives": tp, "sensitivity": tp / len(pos) if pos else None,
            "sensitivity_ci95": clopper_pearson(tp, len(pos)),
            "negative_candidates": len(neg), "false_positives": fp,
            "false_positive_rate": fp / len(neg) if neg else None, "false_positive_rate_ci95": clopper_pearson(fp, len(neg)),
            "adversarial_targets": len(adv), "adversarial_verified": fpa,
            "adversarial_rate_ci95": clopper_pearson(fpa, len(adv)),
            "motor_routines_expected": len(motor), "motor_routines_found": sum(r["verdict"] == "MOTOR_ROUTINE" for r in motor)}
