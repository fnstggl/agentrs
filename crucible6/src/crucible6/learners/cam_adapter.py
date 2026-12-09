"""CAM adapter: the pure-CAM superlearner core (`agentrs.sl` at commit 190daabe6, vendored verbatim) behind
Crucible's v5 learner protocol (directive Part III sections 3-5; docs/CAM_AUDIT.md chooses this baseline,
docs/CAM_ADAPTER.md discloses every modification).

    L = CamAdapter("CAM-baseline")            # or another name in VARIANTS
    L.initialize(world_config, seed)
    action = L.act(obs)                       # packed {"grid": [..., V, V, C], "vec": [..., D]} or a v5 Observation
    L.observe(transition)                     # v5 Transition: only declared_reward, terminated, truncated, active
    report = L.update(budget)                 # sl's recurrent PPO + world-model loss on complete 32-step chunks
    blob = L.save_checkpoint(); L.load_checkpoint(blob)
    L.describe_architecture()

What is CAM's own, unchanged: the network (agentrs.sl.model.SLCore), its parameter-free featurizer
(agentrs.sl.featurize), the reset logic (agentrs.sl.runner.apply_resets / uses_memory / learner_discount), the reward
contract (agentrs.sl.world.RewardContract) and the learner (agentrs.sl.learner.PPO: exact segment replay, GAE,
clipped PPO, world-model auxiliary loss). `CamAdapter._decide` is runner.Runner._act (runner.py:177-268) for one
decision of every actor, and `observe` is its consequence half (runner.py:278-342), because in Crucible the harness,
not CAM's runner, steps the world. The exactness of that split is tested: the learner's replay reproduces the logged
log-probabilities (sl's `mismatch` statistic, < 1e-4).

What the adapter adds (all disclosed): observation / action codecs (learners.cam.codec), per-actor 32-step segment
chunks so that only active (alive) transitions are experience, trials of one episode by default, and the v5 surface
(checkpoints, accounting, capabilities). No GPU: everything runs on CPU.

Adapter versions (`CamAdapter(..., adapter_version=...)`, docs/CAM_ADAPTER.md 3.5 and 11): "6.0" (default) collects
epoch-aligned segments: every chunk an update learns from was collected entirely under the weights being updated, as in
sl's lock-step collect -> update loop, so sl's replay is exact at every update. "5.0" is the Phase 2 development pilot's
adapter (c6-phase2-dev-pilot-1): its per-actor chunks carry across updates once agents die (stale, partly off-policy
rows); it is kept only to reproduce that pilot, and its results must never be pooled with 6.0's.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import torch

from ..env.capabilities import Action
from ..env.observation import ObservationLayout
from .cam.fastpath import install as install_fastpath
from .cam.codec import FAMILY, ActionCodec, ObsCodec
from .cam.sl_import import load as load_sl
from .cam.util import OwnRNG, counting, pack, unpack
from .interface import CONTRACT_VERSION, Learner, UpdateReport

ADAPTER_VERSION = "6.0"            # the CAM-baseline adapter from c6/cam-4 on (epoch-aligned segments)
# every selectable adapter version -> how it collects segments. "5.0" only reproduces the Phase 2 development pilot
ADAPTER_VERSIONS = {
    "6.0": "epoch-aligned segments: chunks open after an update and are learned at the next update or dropped; "
           "updates only at multiples of seg_len training steps after the previous one; exact replay at every update",
    "5.0": "per-actor chunks carried across updates (stale after deaths: rows collected under earlier weights, sl's "
           "replay mismatch measures policy lag); Phase 2 development pilot c6-phase2-dev-pilot-1 only",
}
# value written to the checkpoint header. 5.0 keeps the header the pilot's checkpoints carry (adapter_version 1), so
# those checkpoints load into, and resume byte-identically in, a 5.0 learner; a 6.0 learner refuses them (and the
# reverse)
HEADER_VERSION = {"5.0": 1, "6.0": "6.0"}
FLOPS_METHOD = ("exact count of matmul / attention / encoder-layer aten ops, forward and backward (torch "
                "flop_registry + CPU SDPA and TransformerEncoderLayer fast-path formulas, learners/cam/util.py); "
                "elementwise ops not counted")

# configs/sl/base.yaml at 190daabe6 (the Phase-1 base learner every superlearner arm shared), plus the reward overrides
# sl used for Melting Pot (native reward only: Crucible exposes no verifier progress or success to a learner)
SL_BASE = {
    "model": {"d": 192, "dh": 384, "layers": 2, "heads": 4, "dk": 64, "dv": 128, "mem_slots": 256, "skills": 8,
              "ds": 32, "da": 128, "ens": 3},
    "learner": {"lr": 0.0003, "epochs": 2, "mb_streams": 32, "clip": 0.2, "ent": 0.01, "lam": 0.95, "wm": 0.5,
                "target_kl": 0.05, "episode_returns": True},
    "reward": {"native": 1.0, "success": 0.0, "shaping": 0.0, "time_cost": 0.0, "violation": 0.0, "gamma": 0.99},
    "seg_len": 32,
    "trial_episodes": 1,          # base.yaml: 3 (same-world trials); Crucible gives no same-world signal (CAM_ADAPTER 3.4)
    "mode": "full",
    "wm_coef": 0.5,
}
ADAPTER_DEFAULTS = {"rows_per_update": None,   # complete chunks needed for one update (None = number of actors)
                    "threads": 8, "greedy": False, "learning": True,
                    # FLOP accounting (instrumentation only; never changes numerics): "exact" counts every call with a
                    # dispatch-mode counter (~20-30 % overhead); "calibrated" counts exactly on the first call and on
                    # every k-th call and scales the measured per-decision / per-replayed-row-step cost by the work done
                    # in between (FLOPs are exactly linear in those units for discrete action spaces); "off" reports null
                    "flops": "calibrated", "flops_recalibrate": {"act": 64, "update": 16}}
ACCOUNTING_KEYS = ("flops", "flops_recalibrate")
# implementations (CamAdapter(impl=...)): "reference" is the c6/cam-2 code path, kept for audits and equivalence tests;
# "fast" (default) is bit-identical to it (learners/cam/fastpath.py + the act-time items in docs/CAM_PERF.md 3), proven
# by tests/test_cam_perf.py and the Family A runs of CAM_PERF.md 4. Not configuration: checkpoints are interchangeable
IMPLS = ("reference", "fast")      # configuration that never affects numerics (not in compatibility)


class Variant(NamedTuple):
    overrides: dict
    hypothesis: str
    prior_evidence: str


VARIANTS = {
    "CAM-baseline": Variant(
        {}, "Reference: the unmodified pure-CAM superlearner core (sl-exp-v18 code, base.yaml hyperparameters).",
        "docs/superlearner.md (feat/superlearner b9f5e30be): pre-registered Phase 1 / Phase 2 results; CAM_AUDIT 5."),
    "CAM-no-world-model": Variant(
        {"wm_coef": 0.0},
        "The world-model auxiliary loss (ensemble prediction of the next observation embedding, reward and episode "
        "end from belief, memory read and action) shapes CAM's shared representation; without it CAM needs more "
        "environment steps to discover reward-producing mechanisms.",
        "sl A_NPV_nowm transfer never found bizdev's reward (AUC -0.352, n = 1; not separable from seed noise); CAM 6.1 "
        "world-model loss +0.127 [+0.036, +0.215] over its own ablation."),
    "CAM-no-episodic-memory": Variant(
        {"mode": "gru"},
        "CAM's external key/value memory (written every step, read by attention, no gradient step needed) lets it "
        "use earlier evidence of the current trial; with the recurrent belief alone, within-episode adaptation and "
        "discovery are slower. This is the only external memory CAM has (the directive's CAM-no-continual-memory).",
        "sl A_NPV_gru transfer AUC -0.203 (n = 1); CAM 6.1 slot memory failed its memory test."),
    "CAM-no-cross-episode-memory": Variant(
        {"mode": "episode"},
        "Carrying belief and memory across the episodes of a same-world trial helps; identical to CAM-baseline when "
        "trial_episodes = 1 (the default here), so it is informative only with same-world multi-episode trials.",
        "sl A_NPV_episode transfer +0.015 (n = 1)."),
    "CAM-no-skills": Variant(
        {"model": {"skills": 1}},
        "Learned skills (8 embeddings chosen by a high-level policy, ended by a learned termination) give temporally "
        "extended behaviour that speeds discovery of multi-step mechanisms.",
        "sl matched diagnostics: no skills 23.6% vs 12.5% negotiation success (amendment 4); A_NPV_noskill transfer "
        "-0.066 (n = 1). Mixed."),
    "CAM-no-adaptation": Variant(
        {"mode": "none"},
        "The recurrent belief matters under partial observability (egocentric window): clearing belief and memory "
        "before every decision reduces performance (sl's own 'none' evaluation mode as a training control).",
        "sl evaluated mode 'none' as its no-adaptation reference."),
    "CAM-trial-objective": Variant(
        {"learner": {"episode_returns": False}},
        "Trial-level (RL^2) returns credit information gathered in early episodes; identical to CAM-baseline when "
        "trial_episodes = 1.",
        "sl amendment 4: trial-level returns slowed mastery (-0.09 progress); A_NPV_rl2 transfer -0.060 (n = 1)."),
}

ABSENT_MECHANISMS = {
    "planning": "CAM-no-planning does not exist: sl chooses actions in one forward pass of the pointer policy; it has "
                "no search, rollout, imagination or planner (CAM_AUDIT 4.6).",
    "causal_prediction": "CAM-no-causal-prediction does not exist separately: the only action-conditioned predictor is "
                         "the world-model ensemble, ablated by CAM-no-world-model (CAM_AUDIT 4.4).",
    "intrinsic_reward": "no curiosity / intrinsic reward; the ensemble disagreement is computed nowhere at decision "
                        "time (model.py:15-16 describes it as an uncertainty signal; no code uses it).",
    "goal_proposal": "no learned goals; the goal input is a constant empty observation here.",
    "continual_memory_beyond_trial": "no lifelong external memory; continual learning is in the weights (PPO).",
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


@dataclass
class _Chunk:
    start: dict | None = None
    steps: list = field(default_factory=list)
    boundary: dict | None = None
    born: int | None = None          # updates performed when the chunk's first step was recorded (diagnostics; in
                                     # 6.0 checkpoints, not in 5.0's so that the pilot's checkpoint bytes are unchanged)


class CamAdapter(Learner):
    """CAM (pure-CAM superlearner) as a Crucible v5 learner (learners.interface.Learner). One shared core acts for every actor; every actor has its
    own recurrent belief, episodic memory and skill."""

    name = "cam"
    contract_version = CONTRACT_VERSION

    def __init__(self, variant: str = "CAM-baseline", overrides: dict | None = None, impl: str = "fast",
                 adapter_version: str = ADAPTER_VERSION):
        if impl not in IMPLS:
            raise ValueError(f"unknown implementation {impl!r}; one of {IMPLS}")
        if adapter_version not in ADAPTER_VERSIONS:
            raise ValueError(f"unknown CAM adapter version {adapter_version!r}; one of {sorted(ADAPTER_VERSIONS)}")
        # segment collection: "6.0" epoch-aligned (default), "5.0" the pilot's (CAM_ADAPTER.md 3.5). Not configuration
        # (cfg is unchanged, so 5.0 checkpoints keep the pilot's bytes) but part of the learner's identity: recorded in
        # the checkpoint header, describe_architecture() and every update's metrics, and checked on load
        self.adapter_version = adapter_version
        self._aligned = adapter_version != "5.0"
        if variant not in VARIANTS:
            raise ValueError(f"unknown CAM variant {variant!r}; one of {sorted(VARIANTS)} "
                             f"(absent mechanisms: {sorted(ABSENT_MECHANISMS)})")
        self.variant = variant
        self.overrides = copy.deepcopy(overrides or {})
        self.cfg = _merge(_merge(_merge(SL_BASE, ADAPTER_DEFAULTS), VARIANTS[variant].overrides), self.overrides)
        self.impl = impl                 # numerics-neutral implementation choice (not configuration; CAM_PERF.md)
        self.sl = load_sl()
        self.initialized = False

    # ================================================================== protocol
    def initialize(self, config, seed: int) -> None:
        if torch.cuda.is_available():
            raise RuntimeError("the Crucible CAM adapter runs on CPU only (no GPU is authorised)")
        c, sl = self.cfg, self.sl
        torch.set_num_threads(int(c["threads"]))
        self.world_config, self.seed = config, int(seed)
        self.layout = ObservationLayout(config)
        self.obs_codec, self.act_codec = ObsCodec(config), ActionCodec(config)
        self.space = self.act_codec.space()
        self.rng = OwnRNG(self.seed)
        with self.rng:
            self.model = sl.model.SLCore(sl.model.SLConfig(**c["model"]))
        self.model.eval()
        self.fastpath = install_fastpath(self.model) if self.impl == "fast" else {}
        self.ppo = sl.learner.PPO(self.model, dict(c["learner"]))
        self.rc = sl.world.RewardContract(sl.world.RewardSpec(**c["reward"]))
        self.mode, self.T = c["mode"], int(c["seg_len"])
        self.K = None if c["trial_episodes"] is None else int(c["trial_episodes"])   # None: trials only by reset_trial_state
        self.gfeat = self.obs_codec.goal_features()
        self.counters = {"gradient_updates": 0, "replayed_transitions": 0, "imagined_transitions": 0,
                         "training_flops": 0, "planning_flops": 0, "inference_flops": 0, "decisions": 0,
                         "observed_transitions": 0, "inactive_rollbacks": 0, "updates": 0,
                         "evaluation_transitions": 0, "dropped_open_steps": 0, "capability_calls": 0}
        if self._aligned:   # 6.0 only (5.0's counters, and hence its checkpoint bytes, are the pilot's)
            # observed training transitions never learned because their chunk was still open at an update boundary
            self.counters["segment_dropped_transitions"] = 0
        self._epoch_steps = 0                # 6.0: training steps (observe calls) since the last update / new actors
        self.meta = {"experience": None, "counters": self.counters}     # harness accounting meta (contract v5 6)
        self._fcal = {"act_rate": None, "act_calls": 0, "act_exact": 0,
                      "update_rate": None, "update_calls": 0, "update_exact": 0}
        self._wver = 0                       # weight version: bumped whenever weights change (goal-embedding cache key)
        self._ge_cache: tuple | None = None
        self._goal_flops = 0
        self._eval = False
        self._eval_saved = None
        self.dt_ref: dict = {}
        self.n = 0
        self._new_actors(0)
        self.ready: list = []
        self.last_update: dict = {}
        orig_replay = self.ppo._replay

        self._presented = 0

        def counted_replay(seg, rows, *a, **k):          # accounting only: sl's replay is called unchanged
            self._presented += len(rows) * len(seg["steps"])
            return orig_replay(seg, rows, *a, **k)

        self.ppo._replay = counted_replay
        self.initialized = True

    @property
    def config(self):
        """The configuration this learner was initialised for (the harness resolves layout and actions from it)."""
        return self.world_config

    @property
    def evaluation_mode(self) -> bool:
        return self._eval

    def set_evaluation_mode(self, on: bool) -> None:
        """Frozen evaluation (lead ruling; contract v5 5.4). While on: act() / observe() update CAM's EPISODE state
        only (recurrent belief, per-trial episodic memory, skill, previous action and reward, from the same declared
        reward CAM receives in training); nothing becomes experience, update() refuses, and knowledge_state() cannot
        change. Turning it off restores the training actors' episode state and RNG exactly as they were, so nothing
        flows back into training."""
        self._need_init()
        on = bool(on)
        if on == self._eval:
            return
        if on:
            self._eval_saved = {"n": self.n, "state": {k: v.clone() for k, v in self.state.items()},
                                "pending_reset": self.pending_reset.clone(), "pending_newep": self.pending_newep.clone(),
                                "ep_steps": self.ep_steps.copy(), "ep_count": self.ep_count.copy(),
                                "pending": self.pending, "last": list(self._last), "rng": self.rng.to_tree(),
                                "fcal": dict(self._fcal), "goal_warm": self._goal_cache_n(),
                                "clipped": int(self.obs_codec.clipped)}
            self.pending = None
            self._eval = True
        else:
            sv = self._eval_saved
            self._eval = False
            self.n, self.state = sv["n"], sv["state"]
            self.pending_reset, self.pending_newep = sv["pending_reset"], sv["pending_newep"]
            self.ep_steps, self.ep_count = sv["ep_steps"], sv["ep_count"]
            self.pending, self._last = sv["pending"], sv["last"]
            self.rng.from_tree(sv["rng"])
            self._fcal = dict(sv["fcal"])                # instrumentation of training resumes as it was
            self.obs_codec.clipped = int(sv["clipped"])
            self._ge_cache = None
            if sv["goal_warm"] is not None:
                self._goal_embedding(int(sv["goal_warm"]), count=False)
            self._eval_saved = None

    def buffered_steps(self) -> int:
        """Steps in complete chunks not yet learned from (0 right after an update). Partial per-actor chunks are not
        counted: a checkpoint stores them exactly and resumes bit-identically (tests), so the harness's "checkpoint
        at update boundaries" rule needs only the complete ones."""
        return len(self.ready) * self.T

    def knowledge_state(self) -> bytes:
        """Accumulated knowledge only (contract v5, FrozenEvaluator check): weights, optimiser state, the experience
        buffers (open and complete chunks) and the learner's running discount reference. Episode state (belief,
        episodic memory, skill, pending flags), RNG and accounting counters are excluded."""
        self._need_init()
        opt = self.ppo.opt.state_dict()
        return pack({"header": json.dumps(self._header(), sort_keys=True),
                     "model": dict(self.model.state_dict()),
                     "opt_state": {str(i): v for i, v in opt["state"].items()},
                     "opt_groups": json.dumps(opt["param_groups"], sort_keys=True),
                     "open": [self._chunk_tree(c) for c in self.open],
                     "ready": [self._chunk_tree(c) for c in self.ready], "dt_ref": dict(self.dt_ref)})

    # ------------------------------------------------------------------ FLOP accounting (instrumentation only)
    def _exact_now(self, kind: str) -> bool:
        mode = self.cfg["flops"]
        if mode == "exact":
            return True
        if mode == "off":
            return False
        return self._fcal[kind + "_rate"] is None or self._fcal[kind + "_calls"] % int(
            self.cfg["flops_recalibrate"][kind]) == 0

    def _account(self, kind: str, counter: str, exact_flops: int, units: int, exact: bool, extra: int = 0):
        """Add the FLOPs of one act (units = decisions) or update (units = replayed row-steps) to `counter`. `extra`:
        FLOPs counted exactly outside the scaled part (goal embedding, bootstrap values)."""
        cal = self._fcal
        cal[kind + "_calls"] += 1
        if self.cfg["flops"] == "off" or self.counters[counter] is None:
            self.counters[counter] = None
            return None
        if exact:
            core = exact_flops - extra
            if units > 0:
                cal[kind + "_rate"] = core / units
                cal[kind + "_exact"] += 1
            val = exact_flops
        else:
            val = cal[kind + "_rate"] * units + extra
        self.counters[counter] += val
        return val

    def _goal_cache_n(self):
        c = self._ge_cache
        return None if c is None or c[0][1] != self._wver else int(c[0][0])

    def _goal_embedding(self, n: int, count: bool = True):
        """CAM's goal embedding for n actors. The goal input is constant, so the value only changes with the weights:
        it is cached per (n, weight version) and reused bit for bit (same shapes, same weights, same kernels)."""
        key = (n, self._wver)
        if self._ge_cache is not None and self._ge_cache[0] == key:
            return self._ge_cache[1]
        sl = self.sl
        with torch.no_grad(), counting(count and self.cfg["flops"] != "off") as fg:
            ge = self.model.encode_goal(sl.featurize.collate([self.gfeat] * n, "cpu"))
        self._goal_flops += fg.flops if count else 0
        self._ge_cache = (key, ge)
        return ge

    def _new_actors(self, n: int) -> None:
        self.n = int(n)
        self.state = self.model.init_state(self.n, "cpu")
        self.pending_reset = torch.ones(self.n, dtype=torch.bool)
        self.pending_newep = torch.ones(self.n, dtype=torch.bool)
        self.ep_steps = np.zeros(self.n, np.int64)
        self.ep_count = np.zeros(self.n, np.int64)
        if not getattr(self, "_eval", False):          # training buffers belong to the training actors
            self.open = [_Chunk() for _ in range(self.n)]
            self._epoch_steps = 0                       # 6.0: the new actors' chunks all start at their next step
        self._last = [None] * self.n                    # (record, closed chunk or None) of the latest commit
        self.pending: dict | None = None

    # ------------------------------------------------------------------ observation intake (isolation boundary)
    def _packed(self, observation) -> tuple[np.ndarray, np.ndarray, tuple]:
        """The packed v5 observation {grid, vec} (a v5 Observation is merged by the contract's layout) as flat
        [N, ...] arrays. Anything else, any extra key or a wrong shape is refused (LayoutError / TypeError)."""
        if isinstance(observation, dict):
            self.layout.check_packed(observation)
            packed = observation
        elif hasattr(observation, "_fields") and "sensory_grid" in observation._fields:
            packed = self.layout.merge(observation)
        else:
            raise TypeError(f"unsupported observation type {type(observation).__name__}")
        g = np.asarray(packed["grid"], np.float32)
        v = np.asarray(packed["vec"], np.float32)
        gs, vs = self.obs_codec.grid_shape, self.obs_codec.vec_shape
        lead = g.shape[: g.ndim - 3]
        if v.shape[: v.ndim - 1] != lead:
            raise ValueError("grid and vec leading (actor) axes differ")
        n = int(np.prod(lead)) if lead else 1
        return g.reshape((n,) + gs), v.reshape((n,) + vs), lead

    # ------------------------------------------------------------------ acting (runner.py:177-268)
    def act(self, observation):
        self._need_init()
        grid, vec, lead = self._packed(observation)
        n = grid.shape[0]
        if n != self.n:
            if not self._eval:
                self.counters["dropped_open_steps"] += sum(len(c.steps) for c in self.open)
            self._new_actors(n)
        if self.pending is not None:
            raise RuntimeError("act() called again before the previous decision's transition was delivered by "
                               "observe()")
        feats = self.obs_codec.features(grid, vec)
        exact = self._exact_now("act")
        self._goal_flops = 0
        with self.rng, counting(exact) as fc:
            dec = self._decide(feats)
        self._account("act", "inference_flops", fc.flops, n, exact, extra=self._goal_flops)
        self.counters["decisions"] += n
        phys = np.zeros(n, np.int32)
        bw = self.act_codec.bandwidth
        syms = np.zeros((n, bw), np.int32) if bw else None
        for i, labels in enumerate(dec["prefixes"]):
            a, s = self.act_codec.to_action(labels)
            phys[i] = a
            if bw:
                syms[i] = s
        self.pending = dec
        action = Action(phys.reshape(lead), None if syms is None else syms.reshape(lead + (bw,)))
        self.act_codec.v5.validate(action)            # InvalidAction if CAM's choice were not a valid v5 action
        return action

    @torch.no_grad()
    def _decide(self, feats: list) -> dict:
        sl, m, dev = self.sl, self.model, "cpu"
        collate, symlog = sl.featurize.collate, sl.model.symlog
        apply_resets, uses_memory = sl.runner.apply_resets, sl.runner.uses_memory
        LABEL_IDS, MAX_CAND = sl.featurize.LABEL_IDS, sl.featurize.MAX_CAND
        m.eval()                                                  # sl collects in eval mode (train.py:427)
        n = self.n
        fast = self.impl == "fast"
        # for rolling back actors that turn out inactive. fast: references, not copies. Exact because no tensor of an
        # actor state is ever written in place (apply_resets / reset_rows / clear replace dict entries with new
        # tensors, step_belief returns a new dict, write_memory writes into its own clones, the rollback into its own
        # clones); tests/test_cam_perf.py compares every action, parameter and checkpoint byte with the reference
        raw = dict(self.state) if fast else {k: v.clone() for k, v in self.state.items()}
        flags_before = (self.pending_reset.clone(), self.pending_newep.clone())
        newtrial = self.pending_reset.clone()
        newep = self.pending_newep.clone()
        st = self.state
        apply_resets(m, st, self.mode, newtrial.to(dev), newep.to(dev))
        ob = m.encode(collate(feats, dev))
        ge = self._goal_embedding(n)
        flags = torch.stack([newep.float(), symlog(torch.tensor([float(x) for x in self.ep_steps]))], -1).to(dev)
        use_mem = torch.full((n,), uses_memory(m, self.mode), dtype=torch.bool, device=dev)
        pre = dict(st) if fast else {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        st = m.step_belief(st, ob, ge, flags, use_mem)
        ctx = m.context(st, ge)
        fams_rows = [FAMILY] * n
        hix = m.head_index(fams_rows)
        hi, term_logit = m.skill_dists(ctx, st["z"], hix)
        force = newep.to(dev)
        if m.c.skills > 1:
            term = torch.bernoulli(torch.sigmoid(term_logit)).bool() | force
            znew = torch.distributions.Categorical(logits=hi).sample() if not self.cfg["greedy"] else hi.argmax(-1)
            z = torch.where(term, znew, st["z"])
            lp_sk = torch.where(force, torch.zeros_like(term_logit),
                                torch.where(term, torch.nn.functional.logsigmoid(term_logit),
                                            torch.nn.functional.logsigmoid(-term_logit)))
            lp_sk = lp_sk + torch.where(term, torch.log_softmax(hi, -1).gather(1, z[:, None]).squeeze(1),
                                        torch.zeros_like(lp_sk))
        else:
            term = force
            z = torch.zeros_like(st["z"])
            lp_sk = torch.zeros(n, device=dev)
        st["z"] = z
        q = m.policy_query(ctx, z, hix)
        v = m.value_of(ctx, z)
        gate = m.fam_gate(fams_rows)
        spaces = [self.space] * n
        prefixes = [[] for _ in range(n)]
        cands, chosen = [[] for _ in range(n)], [[] for _ in range(n)]
        lp_a = torch.zeros(n, device=dev)
        a_emb = torch.zeros(n, m.c.da, device=dev)
        active = list(range(n))
        qcur = q
        for j in range(max(sp.max_len if sp.kind == "sequential" else 1 for sp in spaces)):
            rows, opts = [], []
            for i in active:
                sp = spaces[i]
                if sp.kind == "discrete":
                    if j > 0:
                        continue
                    labs = sp.labels
                else:
                    labs = sp.allowed(prefixes[i])
                    if labs == ["END"] or not labs:
                        continue
                rows.append(i)
                opts.append(labs[:MAX_CAND])
            if not rows:
                break
            ids = np.zeros((len(rows), MAX_CAND, LABEL_IDS), np.int64)
            msk = np.zeros((len(rows), MAX_CAND), bool)
            for r, labs in enumerate(opts):
                for c_, lab in enumerate(labs):
                    ids[r, c_] = self._label_ids(lab)
                msk[r, :len(labs)] = True
            ids_t = torch.as_tensor(ids, device=dev)
            emb = m.labels(ids_t)
            rt = torch.as_tensor(rows, device=dev)
            logits = torch.einsum("rcd,rd->rc", emb, qcur[rt]) / (m.c.da ** 0.5)
            mskt = torch.as_tensor(msk, device=dev)
            if m.c.fam_gate_n0 > 0:
                logits = m.gate_logits(logits, mskt, gate[rt])
            logits = logits.masked_fill(~mskt, -1e9)
            pick = logits.argmax(-1) if self.cfg["greedy"] else torch.distributions.Categorical(logits=logits).sample()
            lp = torch.log_softmax(logits, -1).gather(1, pick[:, None]).squeeze(1)
            lp_a.index_add_(0, rt, lp)
            pe = emb[torch.arange(len(rows), device=dev), pick]
            a_emb.index_add_(0, rt, pe)
            qn = qcur.clone()
            qn[rt] = m.slot_step(pe, qcur[rt], None if hix is None else hix[rt])
            qcur = qn
            pk = pick.tolist()
            for r, i in enumerate(rows):
                prefixes[i].append(opts[r][pk[r]])
                cands[i].append(ids[r, :len(opts[r])])
                chosen[i].append(pk[r])
            active = [i for i in rows if spaces[i].kind == "sequential"]
        self.state = st
        return {"feats": feats, "flags": flags, "newtrial": newtrial, "newep": newep, "term": term, "z": z,
                "cands": cands, "chosen": chosen, "lp": lp_a + lp_sk, "gate": gate, "v": v, "a_emb": a_emb,
                "use_mem": use_mem, "pre": pre, "raw": raw, "flags_before": flags_before, "prefixes": prefixes}

    def _label_ids(self, lab: str) -> np.ndarray:
        cache = self.__dict__.setdefault("_lab_cache", {})
        v = cache.get(lab)
        if v is None:
            v = cache[lab] = self.sl.featurize.label_ids(FAMILY, lab)
        return v

    # ------------------------------------------------------------------ consequences (runner.py:278-342)
    def observe(self, transition) -> None:
        """The consequence of the last act(): CAM's episode state is updated (memory write with the declared reward,
        belief carried, episode bookkeeping). In training, active transitions also become experience; in evaluation
        mode (set_evaluation_mode) nothing else happens."""
        self._need_init()
        if self.pending is None:
            raise RuntimeError("observe() without a preceding act()")
        n = self.n
        flat = lambda x, dt: np.asarray(x, dt).reshape(n)          # noqa: E731
        r = flat(transition.declared_reward, np.float32)
        done = flat(transition.terminated, bool) | flat(transition.truncated, bool)
        active = flat(transition.active, bool)
        record = bool(self.cfg["learning"]) and not self._eval
        nxt = transition.observation_t_plus_1 if record else None
        self._commit(r, done, active, record=record, next_obs=nxt)

    @torch.no_grad()
    def _commit(self, r, done, active, record: bool, next_obs) -> None:
        sl, m, dec = self.sl, self.model, self.pending
        symlog, World = sl.model.symlog, sl.world
        n = self.n
        rewards, discs = np.zeros(n, np.float32), np.zeros(n, np.float32)
        dt_ref = dict(self.dt_ref) if self._eval else self.dt_ref   # evaluation never moves learner statistics
        for i in range(n):
            if not active[i]:
                continue
            disc = sl.runner.learner_discount(self.rc.s.gamma, 1.0, dt_ref, FAMILY)
            cons = World.Consequence(reward=float(r[i]), dt=1.0, done=bool(done[i]))
            rewards[i] = self.rc(World.GoalStatus(), World.GoalStatus(), cons, disc)
            discs[i] = disc
        r_t = torch.as_tensor(rewards)
        d_t = torch.as_tensor(done & active, dtype=torch.float32)
        r_feat = torch.stack([symlog(r_t), d_t, torch.ones_like(r_t)], -1)
        st = m.write_memory(self.state, dec["a_emb"], r_feat, dec["use_mem"])
        inactive = np.flatnonzero(~active)
        if len(inactive):                    # dead slot: no transition happened for it; restore its state and flags
            idx = torch.as_tensor(inactive)
            if self.impl == "fast":          # write_memory's outputs are fresh tensors: restore rows in place (a
                st = dict(st)                # tensor that shares storage with the saved state is copied first)
                for k in st:
                    if st[k].untyped_storage().data_ptr() == dec["raw"][k].untyped_storage().data_ptr():
                        st[k] = st[k].clone()
            else:
                st = {k: v.clone() for k, v in st.items()}
            for k in st:
                st[k][idx] = dec["raw"][k][idx]
            self.counters["inactive_rollbacks"] += len(inactive)
        self.state = st
        pr, pn = dec["flags_before"]
        new_reset, new_newep = pr.clone(), pn.clone()
        act_idx = np.flatnonzero(active)
        for i in act_idx:
            new_reset[i] = False
            new_newep[i] = False
            self.ep_steps[i] += 1
            if done[i]:
                self.ep_count[i] += 1
                self.ep_steps[i] = 0
                new_newep[i] = True
                if self.K is not None and self.ep_count[i] >= self.K:
                    new_reset[i] = True
                    self.ep_count[i] = 0
        self.pending_reset, self.pending_newep = new_reset, new_newep
        self.counters["evaluation_transitions" if self._eval else "observed_transitions"] += int(len(act_idx))
        self._last = [None] * n
        g1 = v1 = None
        if next_obs is not None and record:
            g1, v1, _ = self._packed(next_obs)
        if record:
            self._epoch_steps += 1           # 6.0's update grid: training steps since the last update
            for i in act_idx:
                rec = {"feat": dec["feats"][i], "flags": dec["flags"][i].clone(), "newtrial": bool(dec["newtrial"][i]),
                       "newep": bool(dec["newep"][i]), "term": bool(dec["term"][i]), "z": int(dec["z"][i]),
                       "cands": [c.copy() for c in dec["cands"][i]], "chosen": list(dec["chosen"][i]),
                       "lp": float(dec["lp"][i]), "gate": float(dec["gate"][i]), "v": float(dec["v"][i]),
                       "r": float(rewards[i]), "disc": float(discs[i]), "done": bool(done[i]),
                       "trial_end": bool(self.pending_reset[i])}
                ch = self.open[i]
                if not ch.steps:
                    ch.start = {k: v[i].clone() for k, v in dec["pre"].items()}
                    ch.born = int(self.counters["updates"])
                ch.steps.append(rec)
                closed = None
                if len(ch.steps) == self.T:
                    nf = (self.obs_codec.features(g1[i:i + 1], v1[i:i + 1], count_clipped=False)[0] if g1 is not None
                          else dec["feats"][i])       # only closing chunks need the next observation's features
                    ch.boundary = {"state": {k: v[i].clone() for k, v in self.state.items()}, "feat": nf,
                                   "newtrial": bool(self.pending_reset[i]), "newep": bool(self.pending_newep[i]),
                                   "ep_steps": int(self.ep_steps[i])}
                    self.ready.append(ch)
                    self.open[i] = _Chunk()
                    closed = ch
                self._last[i] = (rec, closed)
        self.pending = None

    # ------------------------------------------------------------------ learning
    def _rows_needed(self) -> int:
        r = self.cfg["rows_per_update"]
        return max(1, int(r) if r is not None else self.n)

    def planned_gradient_steps(self, rows: int | None = None) -> int:
        rows = len(self.ready) if rows is None else rows
        lc = self.ppo.cfg
        return int(lc["epochs"]) * math.ceil(rows / int(lc["mb_streams"]))

    def update(self, budget=None):
        self._need_init()
        rep = _report()
        if not self.cfg["learning"]:
            rep["skipped_reason"] = "learning disabled (frozen control)"
            return _as_report(rep)
        if self._eval:
            rep["skipped_reason"] = "evaluation mode"
            return _as_report(rep)
        if len(self.ready) < self._rows_needed():
            rep["skipped_reason"] = f"{len(self.ready)} of {self._rows_needed()} complete {self.T}-step chunks"
            return _as_report(rep)
        if self._aligned and self._epoch_steps % self.T:
            # 6.0: an update only where every actor that acted throughout the epoch has just closed a chunk, so that
            # only the chunks of actors put out of phase by a death are open (and dropped) at the boundary
            rep["skipped_reason"] = (f"segment boundary in {self.T - self._epoch_steps % self.T} training steps "
                                     f"(adapter 6.0 updates at multiples of {self.T} steps after the previous update)")
            return _as_report(rep)
        if self._aligned and self.pending is not None:
            rep["skipped_reason"] = "a decision is pending (act() without observe()); it belongs to this segment"
            return _as_report(rep)
        plan = self.planned_gradient_steps()
        gs = getattr(budget, "gradient_steps", None) if budget is not None else None
        if gs is not None and plan > gs:
            rep["skipped_reason"] = f"needs up to {plan} gradient steps, budget {gs}"
            return _as_report(rep)
        chunks, self.ready = self.ready, []
        upd = int(self.counters["updates"])
        ages = [upd - c.born for c in chunks if c.born is not None]
        seginfo = {"adapter_version": self.adapter_version, "planned_gradient_updates": plan,
                   "stale_rows": int(sum(a > 0 for a in ages)), "max_updates_spanned": int(max(ages, default=0)),
                   "rows_of_unknown_age": len(chunks) - len(ages)}
        if self._aligned:                    # the segment closes for every actor (sl: collect(T) -> update)
            if seginfo["stale_rows"]:        # cannot happen: every chunk opened after the previous update
                raise RuntimeError("adapter 6.0 invariant violated: a row was collected before the previous update")
            dropped = int(sum(len(c.steps) for c in self.open))
            self.counters["segment_dropped_transitions"] += dropped
            seginfo.update(epoch_training_steps=int(self._epoch_steps), discarded_transitions=dropped,
                           actors_dropped=int(sum(bool(c.steps) for c in self.open)))
            self.open = [_Chunk() for _ in range(self.n)]
            self._epoch_steps = 0
        steps_before = self._adam_steps()
        presented_before = self._presented
        exact = self._exact_now("update")
        with self.rng:
            with counting(self.cfg["flops"] != "off") as fb:
                seg = self._segment(chunks)                  # bootstrap values: a small forward, always counted
            with counting(exact) as fc:
                self.model.train()
                stats = self.ppo.update(seg, "cpu", wm_coef=self.cfg["wm_coef"])
                self.model.eval()
        self._wver += 1
        g = self._adam_steps() - steps_before
        consumed = len(chunks) * self.T
        presented = self._presented - presented_before
        replayed = max(0, presented - consumed)                  # contract v5 6: beyond first use
        self.counters["replayed_transitions"] += replayed
        self.counters["gradient_updates"] += g
        tf = self._account("update", "training_flops", fc.flops + fb.flops, presented, exact, extra=fb.flops)
        self.counters["updates"] += 1
        self.last_update = dict(stats, rows=len(chunks), transitions=len(chunks) * self.T, **seginfo,
                                early_stopped=bool(g < plan))
        rep.update(performed=True, gradient_updates=g, consumed_transitions=consumed, replayed_transitions=replayed,
                   training_flops=None if tf is None else float(tf), metrics=dict(self.last_update))
        return _as_report(rep)

    def _adam_steps(self) -> int:
        st = self.ppo.opt.state
        p0 = next(iter(self.model.parameters()))
        s = st.get(p0, {}).get("step", 0)
        return int(s.item() if torch.is_tensor(s) else s)

    @torch.no_grad()
    def _boot(self, chunks: list) -> torch.Tensor:
        """runner.Runner.bootstrap_values (runner.py:365-381) for each chunk's next state, under the current weights."""
        sl, m = self.sl, self.model
        collate, symlog = sl.featurize.collate, sl.model.symlog
        m.eval()
        st = {k: torch.stack([c.boundary["state"][k] for c in chunks]) for k in chunks[0].boundary["state"]}
        reset = torch.tensor([c.boundary["newtrial"] for c in chunks])
        newep = torch.tensor([c.boundary["newep"] for c in chunks])
        sl.runner.apply_resets(m, st, self.mode, reset, newep)
        ob = m.encode(collate([c.boundary["feat"] for c in chunks], "cpu"))
        ge = m.encode_goal(collate([self.gfeat] * len(chunks), "cpu"))
        flags = torch.stack([newep.float(), symlog(torch.tensor([float(c.boundary["ep_steps"]) for c in chunks]))], -1)
        use_mem = torch.full((len(chunks),), sl.runner.uses_memory(m, self.mode), dtype=torch.bool)
        st = m.step_belief(st, ob, ge, flags, use_mem)
        v = m.value_of(m.context(st, ge), st["z"])
        return torch.where(reset, torch.zeros_like(v), v)

    def _segment(self, chunks: list) -> dict:
        """sl's segment format (runner.Runner.collect) with one row per complete chunk."""
        T = self.T
        boot = self._boot(chunks)
        start = {k: torch.stack([c.start[k] for c in chunks]) for k in chunks[0].start}
        steps = []
        for t in range(T):
            rs = [c.steps[t] for c in chunks]
            steps.append({"feat": [x["feat"] for x in rs], "gfeat": [self.gfeat] * len(rs),
                          "flags": torch.stack([x["flags"] for x in rs]),
                          "newtrial": torch.tensor([x["newtrial"] for x in rs]),
                          "newep": torch.tensor([x["newep"] for x in rs]),
                          "term": torch.tensor([x["term"] for x in rs]),
                          "z": torch.tensor([x["z"] for x in rs], dtype=torch.long),
                          "cands": [x["cands"] for x in rs], "chosen": [x["chosen"] for x in rs],
                          "lp": torch.tensor([x["lp"] for x in rs], dtype=torch.float32),
                          "gate": torch.tensor([x["gate"] for x in rs], dtype=torch.float32),
                          "v": torch.tensor([x["v"] for x in rs], dtype=torch.float32),
                          "r": torch.tensor([x["r"] for x in rs], dtype=torch.float32),
                          "disc": torch.tensor([x["disc"] for x in rs], dtype=torch.float32),
                          "done": torch.tensor([x["done"] for x in rs]),
                          "trial_end": torch.tensor([x["trial_end"] for x in rs]),
                          "fam": [FAMILY] * len(rs)})
        return {"steps": steps, "start": start, "boot": boot, "mode": self.mode}

    # ------------------------------------------------------------------ episodes
    def _mask(self, mask):
        if mask is None:
            return np.ones(self.n, bool)
        m = np.asarray(mask, bool).reshape(-1)
        if m.size != self.n:                    # the harness resets a batch of actors CAM has not acted for yet
            if not self._eval:
                self.counters["dropped_open_steps"] += sum(len(c.steps) for c in self.open)
            self._new_actors(m.size)                # fresh actors start a trial anyway
        return m

    def _mark_trial_end(self, i: int) -> None:
        """A trial boundary signalled after observe(): the step just recorded ends the trial (sl's `trial_end`, which
        cuts the bootstrap), and so does a chunk that closed on it."""
        last = self._last[i] if i < len(self._last) else None
        if self.pending is not None or last is None:
            return
        rec, closed = last
        rec["trial_end"] = True
        if closed is not None:
            closed.boundary["newtrial"] = True
            closed.boundary["newep"] = True

    def reset_episode_state(self, mask=None) -> None:
        """The masked actors start a new episode at their next decision (sl: `newep`; the previous action and reward
        are cleared, belief and memory carry over within a trial). With one-episode trials (trial_episodes = 1, the
        default) every episode is a trial, so this is reset_trial_state."""
        self._need_init()
        sel = self._mask(mask)
        if self.K == 1:
            self.reset_trial_state(sel)
            return
        for i in np.flatnonzero(sel):
            self.pending_newep[i] = True
            self.ep_steps[i] = 0

    def reset_trial_state(self, mask=None) -> None:
        """The masked actors start a new trial at their next decision: belief, episodic memory, skill and previous
        action / reward are cleared exactly as sl clears them at a trial start (runner.apply_resets), and the trial
        objective's bootstrap is cut at the last recorded step; weights, optimiser and experience are kept."""
        self._need_init()
        for i in np.flatnonzero(self._mask(mask)):
            self.pending_reset[i] = True
            self.pending_newep[i] = True
            self.ep_steps[i] = 0
            self.ep_count[i] = 0
            self._mark_trial_end(i)

    # ------------------------------------------------------------------ checkpoints
    def _tree(self) -> dict:
        opt = self.ppo.opt.state_dict()
        tree = {
            "header": json.dumps(self._header(), sort_keys=True),
            "model": {k: v for k, v in self.model.state_dict().items()},
            "opt_state": {str(i): s for i, s in opt["state"].items()},
            "opt_groups": json.dumps(opt["param_groups"], sort_keys=True),
            "rng": self.rng.to_tree(),
            "n": self.n, "state": dict(self.state), "pending_reset": self.pending_reset,
            "pending_newep": self.pending_newep, "ep_steps": self.ep_steps, "ep_count": self.ep_count,
            "dt_ref": dict(self.dt_ref), "counters": dict(self.counters),
            "open": [self._chunk_tree(c) for c in self.open], "ready": [self._chunk_tree(c) for c in self.ready],
            "pending": self._pending_tree(), "clipped": self.obs_codec.clipped,
            "experience": json.dumps(self.meta.get("experience"), sort_keys=True), "flops_calibration": dict(self._fcal),
            "eval_saved": self._eval_saved_tree(),
            "goal_cache_warm": self._goal_cache_n(),       # restored uncounted, so accounting resumes identically
        }
        if self._aligned:                                  # 6.0 only: 5.0 checkpoints keep the pilot's bytes
            tree["epoch_steps"] = int(self._epoch_steps)
        return tree

    def _eval_saved_tree(self):
        sv = self._eval_saved
        if sv is None:
            return None
        return dict(sv, pending=None if sv["pending"] is None else {
            k: (list(v) if k == "flags_before" else v) for k, v in sv["pending"].items()}, last=None)

    def _chunk_tree(self, c: _Chunk) -> dict:
        t = {"start": c.start, "steps": c.steps, "boundary": c.boundary}
        if self._aligned:                                  # 5.0 chunk trees are the pilot's (no "born")
            t["born"] = c.born
        return t

    def _pending_tree(self):
        p = self.pending
        if p is None:
            return None
        return {k: (list(v) if k == "flags_before" else v) for k, v in p.items()}

    def _header(self) -> dict:
        return {"learner": self.name, "adapter_version": HEADER_VERSION[self.adapter_version],
                "variant": self.variant, "vendored_commit": self.sl.commit, "vendored_sha256": self.sl.sha256,
                "config": self.cfg, "obs": self.obs_codec.describe(), "actions": self.act_codec.describe(),
                "seed": self.seed}

    def save_checkpoint(self) -> bytes:
        self._need_init()
        return pack(self._tree())

    def load_checkpoint(self, checkpoint: bytes) -> None:
        self._need_init()
        t = unpack(checkpoint)
        mine, theirs = self._header(), json.loads(t["header"])
        for k in ("learner", "adapter_version", "variant", "vendored_commit", "vendored_sha256", "config", "obs",
                  "actions"):
            a, b = mine[k], theirs[k]
            if k == "config":                       # accounting-only keys never change numerics
                a = {x: y for x, y in a.items() if x not in ACCOUNTING_KEYS}
                b = {x: y for x, y in b.items() if x not in ACCOUNTING_KEYS}
            if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                if k == "adapter_version":
                    have = {v: n for n, v in HEADER_VERSION.items()}.get(b, b)
                    raise ValueError(f"checkpoint written by CAM adapter {have}, this learner is adapter "
                                     f"{self.adapter_version} (CamAdapter(..., adapter_version={have!r}) loads it)")
                raise ValueError(f"checkpoint {k} does not match this learner")
        self.seed = theirs["seed"]
        self.model.load_state_dict(t["model"])
        groups = json.loads(t["opt_groups"])
        self.ppo.opt.load_state_dict({"state": {int(k): v for k, v in t["opt_state"].items()}, "param_groups": groups})
        self.rng.from_tree(t["rng"])
        self.n = int(t["n"])
        self.state = dict(t["state"])
        self.pending_reset, self.pending_newep = t["pending_reset"], t["pending_newep"]
        self.ep_steps, self.ep_count = t["ep_steps"], t["ep_count"]
        self.dt_ref = dict(t["dt_ref"])
        self.counters = dict(t["counters"])
        self.meta = {"experience": json.loads(t["experience"]), "counters": self.counters}
        self._fcal = dict(t["flops_calibration"])
        self._wver += 1
        self._ge_cache = None
        sv = t["eval_saved"]
        self._eval = sv is not None
        self._eval_saved = None if sv is None else dict(sv, last=[None] * int(sv["n"]), pending=None if sv["pending"]
                                                        is None else dict(sv["pending"], flags_before=tuple(
                                                            sv["pending"]["flags_before"])))
        self.open = [_Chunk(**c) for c in t["open"]]
        self.ready = [_Chunk(**c) for c in t["ready"]]
        if self._aligned:
            self._epoch_steps = int(t["epoch_steps"])
        p = t["pending"]
        self.pending = None if p is None else dict(p, flags_before=tuple(p["flags_before"]))
        self.obs_codec.clipped = int(t["clipped"])
        self._last = [None] * self.n
        self.model.eval()
        if t["goal_cache_warm"] is not None:              # the saved learner had it cached: no compute to account
            self._goal_embedding(int(t["goal_cache_warm"]), count=False)

    # ------------------------------------------------------------------ description
    def parameter_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def _memory_bytes(self) -> dict:
        per_actor = sum(v[0].numel() * v.element_size() for v in self.state.values()) if self.n else 0

        def nbytes(x):
            if torch.is_tensor(x):
                return x.numel() * x.element_size()
            if isinstance(x, np.ndarray):
                return x.nbytes
            if isinstance(x, dict):
                return sum(nbytes(v) for v in x.values())
            if isinstance(x, (list, tuple)):
                return sum(nbytes(v) for v in x)
            return 8
        buf = sum(nbytes(self._chunk_tree(c)) for c in self.open + self.ready)
        return {"recurrent_and_episodic_per_actor": int(per_actor), "actors": self.n,
                "recurrent_and_episodic_total": int(per_actor * self.n), "experience_buffer": int(buf)}

    def describe_architecture(self) -> dict:
        self._need_init()
        c, m = self.cfg, self.model
        mem = self._memory_bytes()
        per_group = {name: int(sum(p.numel() for p in mod.parameters())) for name, mod in m.named_children()}
        per_group.update({name: int(p.numel()) for name, p in m.named_parameters(recurse=False)})   # goal_tag, skill
        out = {
            "learner": self.variant,
            "contract_version": CONTRACT_VERSION,
            "trains": bool(c["learning"]),
            "parameter_count": self.parameter_count(),
            "parameter_groups": per_group,
            "declared_priors": self.declared_priors(),
            "external_memory": {
                "kind": "per-actor episodic key/value ring buffer (sl fast memory: mem_slots x (dk + dv) + write "
                        "gate), recurrent belief, skill; plus the PPO segment buffer of complete 32-step chunks",
                "bytes": int(mem["recurrent_and_episodic_total"] + mem["experience_buffer"]), **mem,
                "mem_slots": c["model"]["mem_slots"], "used": self.mode in ("full", "episode") and m.c.memory},
            "training_mechanisms": [
                "recurrent PPO over 32-step segments replayed exactly from their starting recurrent state "
                "(agentrs.sl.learner.PPO; GAE lambda 0.95, clip 0.2, 2 epochs, minibatches of 32 rows, target KL 0.05)",
                f"world-model auxiliary loss, coefficient {c['wm_coef']} (next observation embedding, symlog reward, "
                "episode end; 3-member ensemble)",
                "Adam lr 3e-4 on every parameter; gradient-norm clip 1.0",
                "no replay beyond the current segments, no imagination, no planning",
            ],
            "compute_counters": {k: self.counters[k] for k in ("gradient_updates", "replayed_transitions",
                                                               "imagined_transitions", "training_flops",
                                                               "planning_flops", "inference_flops")},
            "capabilities": sorted(self.capabilities()),
            "variant": {"name": self.variant, "hypothesis": VARIANTS[self.variant].hypothesis,
                        "prior_evidence": VARIANTS[self.variant].prior_evidence,
                        "overrides": VARIANTS[self.variant].overrides, "extra_overrides": self.overrides},
            "absent_mechanisms": dict(ABSENT_MECHANISMS),
            "source": {"package": "agentrs.sl (pure-CAM superlearner)", "commit": self.sl.commit,
                       "ref": self.sl.source_ref, "vendored_sha256": dict(self.sl.sha256),
                       "how": "verbatim copy in crucible6/learners/cam/vendor, verified at import"},
            "modifications": modifications(self.adapter_version),
            "adapter_version": self.adapter_version,
            "segment_collection": self._segment_description(),
            "observation_codec": self.obs_codec.describe(),
            "action_codec": self.act_codec.describe(),
            "hyperparameters": c,
            "other_counters": {k: v for k, v in self.counters.items()
                               if k not in ("gradient_updates", "replayed_transitions", "imagined_transitions",
                                            "training_flops", "planning_flops", "inference_flops")},
            "grid_values_saturated": int(self.obs_codec.clipped),
            "flops_method": {"exact": FLOPS_METHOD, "off": "not counted (null)",
                             "calibrated": FLOPS_METHOD + "; counted exactly on the first and every k-th act / update "
                             "and scaled by decisions / replayed row-steps in between (exact for discrete action "
                             "spaces, approximate for slot grammars)"}[self.cfg["flops"]],
            "flops_calibration": dict(self._fcal),
            "allocator": _allocator(),
            "implementation": {"impl": self.impl, "fastpath_modules": dict(self.fastpath),
                               "numerics": "bit-identical to impl 'reference' (tests/test_cam_perf*.py, CAM_PERF.md)"},
            "evaluation_mode": self._eval,
            "device": "cpu",
        }
        return out

    def _segment_description(self) -> dict:
        d = {"adapter_version": self.adapter_version, "rule": ADAPTER_VERSIONS[self.adapter_version],
             "seg_len": self.T, "rows_per_update": self._rows_needed(), "pooled_with_other_versions": False,
             "open_chunk_steps": int(sum(len(c.steps) for c in self.open)), "complete_chunks": len(self.ready),
             "dropped_open_steps_actor_change": int(self.counters["dropped_open_steps"])}
        if self._aligned:
            d.update(epoch_training_steps=int(self._epoch_steps),
                     segment_dropped_transitions=int(self.counters["segment_dropped_transitions"]),
                     exact_replay="every row was collected under the weights it is replayed with")
        else:
            d.update(exact_replay="only until the first death (chunks then carry across updates)",
                     reproduces="Phase 2 development pilot c6-phase2-dev-pilot-1 (do not pool with 6.0)")
        return d

    def declared_priors(self) -> dict:
        return {
            "track": "A (from scratch)",
            "pretrained_weights": None, "pretrained_encoders": None, "demonstrations": None, "language": None,
            "observation_interface": "packed v5 observation {grid, vec} only (crucible6 env.observe v1-v4 layout)",
            "action_interface": f"sl {self.act_codec.kind} label space over the configuration's physical ids"
                                + (" and communication symbols" if self.act_codec.bandwidth else ""),
            "rewards": "declared reward only (sl RewardContract with native weight 1; no shaping, success or "
                       "violation terms: Crucible gives a learner no verifier progress)",
            "hashed_identities": "channel-free: vec field names, action labels and the constant family token are "
                                 "hashed (crc32) into learned embeddings; hashing carries identity, not meaning",
            "structural_priors_of_the_architecture": [
                "set transformer over observation tokens (no convolution; learned per-index image-cell positions)",
                "GRU belief over (observation, goal, previous action label embedding, previous reward, episode flags, "
                "memory read)", "per-trial key/value episodic memory", "8 learned skills with learned termination",
                "pointer head over hashed action labels", "symlog / Fourier features for named numbers"],
            "adapter_choices": ["8-bit quantisation of grid channels", "grid channel pages on a GxG image",
                                "trials of one episode", "no goal input (empty Obs)"],
            "multi_agent": "one shared core; each actor has its own belief, memory and skill; no actor sees another's "
                           "observation",
        }

    # ------------------------------------------------------------------ optional capabilities
    def capabilities(self) -> frozenset:
        return frozenset({"predict_action_effect"})

    @torch.no_grad()
    def predict_action_effect(self, observation, action) -> dict:
        """CAM's world-model ensemble (SLCore.wm) for `action` in the actors' current situation, without committing
        anything: the belief is advanced on `observation` from a copy of the current state (pending resets applied as
        act() would), the action's label embedding is the sum of its slot labels (as at training), and the ensemble
        predicts the next observation embedding, the symlog reward and the episode end. The policy never uses these
        predictions (sl trains them only as an auxiliary loss)."""
        self._need_init()
        sl, m = self.sl, self.model
        grid, vec, lead = self._packed(observation)
        n = grid.shape[0]
        if n != self.n:
            raise ValueError("predict_action_effect needs the current actor batch")
        a = np.asarray(getattr(action, "physical_action_id", action)).reshape(n)
        syms = getattr(action, "communication_symbols", None)
        if self.act_codec.bandwidth:
            syms = np.asarray(syms).reshape(n, self.act_codec.bandwidth)
        with counting(self.cfg["flops"] != "off") as fc:
            st = {k: v.clone() for k, v in self.state.items()}
            sl.runner.apply_resets(m, st, self.mode, self.pending_reset.clone(), self.pending_newep.clone())
            feats = self.obs_codec.features(grid, vec)
            ob = m.encode(sl.featurize.collate(feats, "cpu"))
            ge = self._goal_embedding(n)
            flags = torch.stack([self.pending_newep.float(),
                                 sl.model.symlog(torch.tensor([float(x) for x in self.ep_steps]))], -1)
            use_mem = torch.full((n,), sl.runner.uses_memory(m, self.mode), dtype=torch.bool)
            st = m.step_belief(st, ob, ge, flags, use_mem)
            labs = [self.act_codec.to_labels(a[i], None if syms is None else syms[i]) for i in range(n)]
            emb = torch.stack([m.labels(torch.as_tensor(np.stack([self._label_ids(x) for x in ls]))).sum(0)
                               for ls in labs])
            nxt, aux = m.wm(st["h"], st["read"], emb)
        if self.counters["inference_flops"] is not None and self.cfg["flops"] != "off":
            self.counters["inference_flops"] += fc.flops
        self.counters["capability_calls"] += 1
        r_sym = aux[:, 0]
        return {"reward": (torch.sign(r_sym) * torch.expm1(r_sym.abs())).numpy().reshape(lead),
                "p_episode_end": torch.sigmoid(aux[:, 1]).numpy().reshape(lead),
                "next_observation_embedding": nxt.mean(0).numpy().reshape(lead + (nxt.shape[-1],)),
                "ensemble_disagreement": nxt.var(0).mean(-1).numpy().reshape(lead),
                "units": "reward in declared-reward units; embedding in CAM's own perception space"}

    # ------------------------------------------------------------------ misc
    def _need_init(self) -> None:
        if not getattr(self, "initialized", False):
            raise RuntimeError("call initialize(config, seed) first")


def _allocator() -> str:
    """Which malloc the process uses (tcmalloc roughly halves CAM's update time without changing a bit:
    CAM_ADAPTER.md 9.1). LD_PRELOAD must be set when the process starts; the adapter cannot change it."""
    try:
        maps = open("/proc/self/maps").read()
    except OSError:
        return "unknown"
    for name in ("tcmalloc", "jemalloc", "mimalloc"):
        if name in maps:
            return name
    return "glibc"


def _report() -> dict:
    return {"performed": False, "gradient_updates": 0, "consumed_transitions": 0, "replayed_transitions": 0,
            "imagined_transitions": 0, "training_flops": 0.0, "planning_flops": 0.0, "metrics": {},
            "skipped_reason": None}


def _as_report(d: dict) -> UpdateReport:
    return UpdateReport(**d)


MODIFICATIONS = [
    {"part": "observation encoder", "change": "none in the network. The world adapter (learners/cam/codec.py) maps "
     "grid channels to sl image cells (12 uint8 features per cell, ceil(C/12) pages per window cell, row-major on a "
     "GxG image) and vec fields to named numbers; last_action_* / own_utter_* are not numbers because sl feeds the "
     "previous action to the belief itself", "why": "sl's image pathway has a fixed CELL_F = 12 and uint8 input"},
    {"part": "action head", "change": "none in the network (pointer head over hashed labels). Labels are the "
     "configuration's action names; > 24 ids or a parallel symbol channel use sl's sequential grammar (type, "
     "argument, symbols)", "why": "sl's MAX_CAND = 24 choices per slot"},
    {"part": "symbol head", "change": "none: EMIT(s) is a physical id (v1/v2, v3 emit mode); parallel-channel symbols "
     "are extra grammar slots", "why": "v5 communication_symbols"},
    {"part": "goal input", "change": "constant empty Obs (sl's goal encoder still runs)", "why": "Crucible gives no "
     "task description"},
    {"part": "reward contract", "change": "native (declared) reward only; shaping / success / violation weights 0 "
     "(as sl used for Melting Pot)", "why": "no verifier outputs may reach a learner"},
    {"part": "trials", "change": "trial_episodes 1 (base.yaml: 3): memory is cleared at every episode start",
     "why": "the learner cannot know whether the next episode is the same world"},
    {"part": "segments", "change": "adapter 6.0: per-actor 32-step chunks of active transitions (dead slots rolled "
     "back; a chunk continues across its actor's own dead gap: the rollback holds the actor's state, and the gap ends "
     "in a new episode, which sl's resets handle as at any episode end) instead of sl's lock-step segments of every "
     "stream. Epoch-aligned: every chunk opens after the previous update; an update runs at a multiple of 32 "
     "training steps after the previous one once as many complete chunks exist as actors, learns from all of them, "
     "and drops the chunks still open (only actors put out of phase by a death have one; counted as "
     "segment_dropped_transitions, never learned). No row straddles an update, so sl's replay is exact at every "
     "update (as in sl's collect -> update loop)",
     "why": "v5 counts only active transitions; Crucible agents die and pause (sl's streams never pause); sl's PPO "
     "needs rows of exactly seg_len steps and has no mask, so a partial row can neither be learned nor padded"},
    {"part": "episode cap", "change": "sl's max_episode_steps (2000) is not applied; Crucible's horizon ends episodes",
     "why": "environment-side rule"},
    {"part": "seeding / RNG", "change": "the model is built and sampled under an adapter-owned torch/numpy RNG stream",
     "why": "reproducibility and byte-identical checkpoints"},
    {"part": "frozen evaluation", "change": "set_evaluation_mode(True): observe() updates only the episode state with "
     "the declared reward exactly as in training; no experience, no update, knowledge_state() unchanged; turning it "
     "off restores the training actors' episode state and RNG; act() twice without observe() raises",
     "why": "lead ruling (D6-89 message): the declared reward is the learner's own input in training and evaluation; "
     "no weights or optimiser state change; per-trial memory is reset at every episode start"},
]

# adapter 5.0 (the Phase 2 development pilot's): the segments entry as it was disclosed then, plus its known defect
_SEGMENTS_5_0 = {"part": "segments", "change": "adapter 5.0: per-actor 32-step chunks of active transitions instead of "
                 "lock-step segments over all streams; an update needs as many complete chunks as there are actors; "
                 "dead slots are rolled back. Known defect (C6-CAM-1): once agents die, actors fall out of phase and "
                 "open chunks carry across updates, so rows mix decisions of up to two earlier weight versions and "
                 "sl's replay mismatch measures that policy lag (0.07-0.13 on Family A) instead of replay error",
                 "why": "v5 counts only active transitions; Crucible agents die"}


def modifications(adapter_version: str = ADAPTER_VERSION) -> list:
    """The disclosed modifications of an adapter version (describe_architecture()["modifications"])."""
    if adapter_version == "5.0":
        return [_SEGMENTS_5_0 if m["part"] == "segments" else m for m in MODIFICATIONS]
    return list(MODIFICATIONS)

