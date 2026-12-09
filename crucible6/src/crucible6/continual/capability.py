"""Capability evaluation at checkpoints (docs/CONTINUAL_PROTOCOL.md section 3). EVALUATOR SIDE.

    sets = build_eval_sets(spec, workers=1, private_root=...)     # {capability: {"acq": EvalSet, "ret": EvalSet}}
    ev = CapabilityEvaluator(cfg, sets, make_learner, seed, cache_dir=...)
    rec = ev(checkpoint_bytes, meta)        # the harness's evaluation hook: every capability, every role, CRIT-B

Per checkpoint and capability: a FRESH learner is built from the checkpoint bytes, wrapped in FrozenView and rolled
out on the capability's evaluation worlds (discovery.rollout: fused cores through the jitted engine given only the
policy parameters; object learners through act / observe, episode state only); knowledge_state() must be
byte-identical afterwards. Per-world rates of the capability's metric (Family A `caused`: attributed_detector;
Family C `chain_success`: gen.disc.detect's chain_credit rule on the rollout provenance) are compared with the
learner-independent chance controls (uniform random, 2 seeds; WAIT-only) on the same worlds (CRIT-B,
continual.estimators). Action-sampling keys are fixed per (set, learner seed): common random numbers across
checkpoints. Nothing returns to training; evaluation transitions are counted by the harness as evaluation.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from . import estimators as EST
from .spec import StreamSpec, capability

RANDOM_SEEDS = (0, 1)
KEY_PREFIX = "crucible6/continual/eval"
_CORES: dict = {}          # (core class, hyperparameters) -> the first core seen: one compiled rollout per process


def _shared_core(core):
    k = (type(core).__module__, type(core).__qualname__, json.dumps(core.hparams(), sort_keys=True, default=str))
    return _CORES.setdefault(k, core)


def private_dir(p) -> Path:
    p = Path(p)
    old = os.umask(0o077)
    try:
        p.mkdir(parents=True, exist_ok=True)
        os.chmod(p, 0o700)
    finally:
        os.umask(old)
    return p


def atomic_write(path, data: bytes, mode: int = 0o600) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view):]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


def _jd(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


# ------------------------------------------------------------------------------------------------ world sets
@dataclasses.dataclass
class EvalSet:
    capability: str
    role: str                       # "acq" | "ret" | "novel"
    ws: object                      # discovery.worlds.WorldSet
    records: list                   # evaluator-side mechanism records (one per world)
    episodes: int
    metric: str
    tiled: object = None
    padded: tuple = None
    aux: dict | None = None
    credit: np.ndarray | None = None    # chain_success: [B_tiled, R] credit-reaction table

    @property
    def set_id(self) -> str:
        return self.ws.provenance["set_id"]

    def __len__(self) -> int:
        return len(self.ws)

    def prepare(self) -> "EvalSet":
        if self.tiled is not None:
            return self
        import jax.numpy as jnp
        self.tiled = self.ws.tile(self.episodes) if self.episodes > 1 else self.ws
        self.padded = self.tiled.padded()
        recs = list(self.records) * int(self.episodes)
        if self.metric == "caused":
            from ..discovery import disc_metric as DM
            self.aux = {k: jnp.asarray(v) for k, v in DM.record_aux(recs).items()}
        elif self.metric == "chain_success":
            cr = [sorted(int(x) for x in r["detector"]["credit_reactions"]) for r in recs]
            R = max(max(c) for c in cr) + 1
            tab = np.zeros((len(recs), R), bool)
            for b, c in enumerate(cr):
                tab[b, c] = True
            self.credit = tab
        else:
            raise ValueError(f"unknown metric {self.metric!r}")
        return self

    def describe(self) -> dict:
        return {"capability": self.capability, "role": self.role, "set_id": self.set_id, "n_worlds": len(self),
                "episodes": self.episodes, "metric": self.metric, "seeds_requested": list(self.ws.seeds or []),
                "content_sha256": self.ws.content_sha256()}


def build_set(cid: str, role: str, seeds: list, episodes: int, workers: int = 1, label: str = ""):
    """(EvalSet or (WorldPool, records) for role "train"): gen.disc worlds of a capability for the role's split, at
    the requested development seeds."""
    from ..discovery import worlds as WD
    from ..gen import disc
    from .spec import ROLES
    split = ROLES[role]
    pool, records = disc.build_pool(cid, len(seeds), split, workers=workers, seeds=seeds)
    if role == "train":
        return pool, records
    ws = WD.WorldSet(pool.cfg, [dict(p) for p in pool.params], [dict(s) for s in pool.states],
                     [f"{label}{cid}/{role}/{i}" for i in range(len(pool))], [int(s) for s in pool.seeds],
                     {"kind": "continual evaluation set (development)", "capability": cid, "role": role,
                      "split": split, "salt": "PUBLIC development seeds (gen.disc.dev_seeds, WS-CL tag)",
                      "seeds_used": [int(s) for s in pool.seeds_used]})
    ws.provenance["set_id"] = ws.content_sha256()[:16]
    return EvalSet(cid, role, ws, records, int(episodes), capability(cid).metric)


def seeds_of(obj) -> set:
    """Requested and used seeds of a WorldPool or an EvalSet (for disjointness checks)."""
    if hasattr(obj, "seeds_used"):
        return {int(s) for s in obj.seeds} | {int(s) for s in obj.seeds_used}
    return {int(s) for s in obj.ws.seeds} | {int(s) for s in obj.ws.provenance.get("seeds_used", [])}


def assert_disjoint(named: dict) -> None:
    """named: name -> WorldPool | EvalSet. Raise if any two overlap in requested or used seeds."""
    items = [(k, seeds_of(v)) for k, v in named.items()]
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            both = items[i][1] & items[j][1]
            if both:
                raise ValueError(f"world blocks {items[i][0]} and {items[j][0]} overlap: {sorted(both)[:5]}")


def build_eval_sets(spec: StreamSpec, workers: int = 1, roles=("acq", "ret", "novel")) -> dict:
    out = {}
    for cid in spec.evaluated:
        out[cid] = {}
        for role in roles:
            seeds = spec.seeds(cid, role)
            if seeds:
                out[cid][role] = build_set(cid, role, seeds, spec.episodes, workers)
    return out


# ------------------------------------------------------------------------------------------------ metrics
def chain_success_agents(rec: dict, credit: np.ndarray) -> np.ndarray:
    """[B, A] bool: the agent's cumulative credited chemistry over REACTs of its world's credit reactions turned
    positive during the episode (gen.disc.detect's chain_credit rule) from rollout provenance (valid, r_star,
    credited [T, B, A]); credit [B, R] marks each world's credit reactions."""
    valid = np.asarray(rec["valid"], bool)
    rs = np.asarray(rec["r_star"]).astype(np.int64)
    cred = np.asarray(rec["credited"]).astype(np.int64)
    B = valid.shape[1]
    R = credit.shape[1]
    idx = np.clip(rs, 0, R - 1)
    hit = (rs >= 0) & (rs < R) & credit[np.arange(B)[None, :, None], idx] & valid
    cum = np.cumsum(np.where(hit, cred, 0), axis=0)
    return np.any(cum > 0, axis=0)


def per_world_rates(ep, es: EvalSet) -> np.ndarray:
    """[W]: per world, the mean over E episodes x agents alive at t = 0 of the per-agent-episode indicator of the
    capability's metric; NaN for a world with no agent alive at the start."""
    valid = np.asarray(ep.rec["valid"], bool)
    if es.metric == "caused":
        agent = np.any(np.asarray(ep.rec["disc_agents"], bool) & valid, axis=0)
    else:
        agent = chain_success_agents(ep.rec, es.credit)
    W, E = len(es.ws), int(es.episodes)
    alive0 = valid[0].reshape(E, W, -1)
    a = agent.astype(np.float64).reshape(E, W, -1)
    n = alive0.sum((0, 2))
    return np.where(n > 0, (a * alive0).sum((0, 2)) / np.maximum(n, 1), np.nan)


# ------------------------------------------------------------------------------------------------ evaluator
class CapabilityEvaluator:
    """The harness's evaluation hook for a stream unit (benchmarks.runner calls it on every checkpoint's bytes).
    `sets`: capability -> role -> EvalSet; `make_learner(seed)`: a fresh initialised v5 learner of the unit's
    architecture; `cache_dir`: evaluator-private directory for the chance controls (shared by every unit of a
    replicate: they do not depend on the learner)."""

    def __init__(self, cfg, sets: dict, make_learner, seed: int, cache_dir=None, T: int | None = None,
                 signal: str = "intake", proto: dict = EST.CRIT_B, roles=("acq", "ret"), log=None):
        self.cfg, self.sets, self.make_learner, self.seed = cfg, sets, make_learner, int(seed)
        self.T = int(T or cfg.horizon)
        self.signal, self.proto, self.roles = signal, dict(proto), tuple(roles)
        self.cache_dir = None if cache_dir is None else private_dir(cache_dir)
        self.log = log or (lambda *a: None)
        self._det = None
        self._chance = {}
        for d in sets.values():
            for es in d.values():
                es.prepare()
        self._sets_desc = {c: {r: es.describe() for r, es in d.items()} for c, d in sets.items()}

    # ---------------------------------------------------------------- plumbing
    def describe(self) -> dict:
        return {"evaluator": "crucible6.continual.capability.CapabilityEvaluator", "evaluation_mode": "frozen_weights",
                "weights_frozen": True, "fresh_learner_per_evaluation": True, "ticks": self.T,
                "signal": self.signal, "criterion": dict(self.proto, controls=list(self.proto["controls"])),
                "roles": list(self.roles), "random_seeds": list(RANDOM_SEEDS),
                "sets": {c: {r: {k: v for k, v in d2.items() if k != "seeds_requested"} for r, d2 in d.items()}
                         for c, d in self._sets_desc.items()},
                "key_prefix": KEY_PREFIX,
                "memory_only_adaptation": "not evaluated here: equals frozen_weights for fused cores (recurrent state "
                                          "reset at every episode); object-path k-episode trials are an open item"}

    def _detector(self):
        if self._det is None:
            from ..discovery import disc_metric as DM
            k = ("detector", self.cfg.to_json())
            if _CORES.get(k) is None:
                _CORES[k] = DM.attributed_detector(self.cfg)
            self._det = _CORES[k]
        return self._det

    def _run(self, policy, params, es: EvalSet, label: str):
        from ..discovery import rollout as RO
        det = self._detector() if es.metric == "caused" else None
        ep = RO.run_episode(self.cfg, policy, params, es.tiled, RO.policy_key(label), T=self.T, padded=es.padded,
                            detector=det, aux=es.aux if det is not None else None)
        if ep.checks.get("credit_mismatch", 0) or ep.checks.get("ok_mismatch", 0):
            raise RuntimeError(f"attribution cross-check failed on {es.capability}/{es.role}: {ep.checks}")
        return ep

    def chance(self, es: EvalSet) -> dict:
        """Per-world rates of the chance controls on the set: random (mean over RANDOM_SEEDS) and WAIT-only. Cached
        in memory and in the private cache directory (keyed by set id, episodes, ticks)."""
        key = f"{es.set_id}-E{es.episodes}-T{self.T}"
        if key in self._chance:
            return self._chance[key]
        f = None if self.cache_dir is None else self.cache_dir / f"chance-{key}.json"
        if f is not None and f.exists():
            d = json.loads(f.read_text())
            out = {k: np.asarray(v, np.float64) for k, v in d["per_world"].items()}
        else:
            from ..evalx.l1a2_policies import WaitOnly
            from ..learn import RandomPolicy
            rnd, wait = RandomPolicy(self.cfg, 0), WaitOnly(self.cfg, 0)
            r = np.stack([per_world_rates(self._run(rnd, {}, es, f"{KEY_PREFIX}/{es.set_id}/random/{s}"), es)
                          for s in RANDOM_SEEDS])
            w = per_world_rates(self._run(wait, {}, es, f"{KEY_PREFIX}/{es.set_id}/wait_only/0"), es)
            out = {"random": np.nanmean(r, axis=0), "wait_only": w}
            if f is not None:
                atomic_write(f, json.dumps({"set": es.describe(), "T": self.T, "per_world": out,
                                            "random_seeds": list(RANDOM_SEEDS)}, default=_jd, sort_keys=True).encode())
        self._chance[key] = out
        return out

    def _learner(self, blob: bytes):
        from ..learners.interface import FrozenView
        L = self.make_learner(self.seed)
        L.load_checkpoint(blob)
        before = L.knowledge_state()
        return L, FrozenView(L), before

    def rates(self, blob: bytes, es: EvalSet):
        """Per-world rates of the checkpoint on a set; (rates [W], evaluation transitions, ticks, checks)."""
        from ..discovery import rollout as RO
        from ..learners.interface import EvaluationViolation
        L, fv, before = self._learner(blob)
        core = fv.fused_core()
        label = f"{KEY_PREFIX}/{es.set_id}/learner/{self.seed}"
        try:
            if core is not None:
                shared = _shared_core(core)
                if type(core) is not type(shared) or core.hparams() != shared.hparams():
                    raise RuntimeError("checkpoint core differs from the evaluator's compiled core")
                ep = self._run(shared, core.policy_params(fv.state), es, label)
            else:
                det = self._detector() if es.metric == "caused" else None
                ep = RO.run_object_episode(self.cfg, fv, es.tiled, T=self.T, padded=es.padded, detector=det,
                                           aux=es.aux if det is not None else None, mode=self.signal)
        finally:
            fv.close()
        if L.knowledge_state() != before:
            raise EvaluationViolation(f"knowledge state changed during evaluation on {es.capability}/{es.role}")
        valid = np.asarray(ep.rec["valid"], bool)
        return per_world_rates(ep, es), int(valid.sum()), int(valid.shape[0] * len(es.tiled)), dict(ep.checks)

    # ---------------------------------------------------------------- the hook
    def evaluate(self, blob: bytes, capabilities=None, roles=None) -> dict:
        """{capability: {role: {competence, per_world, chance, criterion}}} plus counts (no harness fields)."""
        t0, c0 = time.time(), time.process_time()
        sha = hashlib.sha256(blob).hexdigest()
        caps = list(capabilities or self.sets)
        roles = tuple(roles or self.roles)
        out, n_tr, n_ticks, per_world = {}, 0, 0, []
        for cid in caps:
            out[cid] = {}
            for role in roles:
                es = self.sets[cid].get(role)
                if es is None:
                    continue
                pw, n, ticks, checks = self.rates(blob, es)
                ch = self.chance(es)
                crit = EST.crit_b(pw, {k: ch[k] for k in self.proto["controls"]},
                                  f"{self.proto['stream_prefix']}/{es.set_id}/s{self.seed}/{sha[:16]}", self.proto)
                out[cid][role] = {"set_id": es.set_id, "n_worlds": len(es), "episodes": es.episodes,
                                  "competence": crit["competence"], "met": crit["met"], "status": crit["status"],
                                  "excess": crit["excess"], "criterion": crit,
                                  "per_world": [None if not np.isfinite(x) else float(x) for x in pw],
                                  "chance": {k: [None if not np.isfinite(x) else float(x) for x in v]
                                             for k, v in ch.items()},
                                  "chance_mean": {k: float(np.nanmean(v)) for k, v in ch.items()},
                                  "knowledge_state_unchanged": True,
                                  "observe_forwarded": checks.get("observe_forwarded")}
                n_tr += n
                n_ticks += ticks
                per_world += [{"world_id": f"{cid}|{role}|{es.ws.aliases[w]}", "n_episodes": es.episodes,
                               "metrics": {"rate": out[cid][role]["per_world"][w]}} for w in range(len(es))]
        return {"capabilities": out, "evaluation_transitions": n_tr, "evaluation_environment_ticks": n_ticks,
                "per_world": per_world, "checkpoint_sha256": sha,
                "cost": {"wall_s": time.time() - t0, "cpu_s": time.process_time() - c0}}

    def __call__(self, checkpoint: bytes, meta: dict | None = None) -> dict:
        r = self.evaluate(checkpoint)
        caps = r["capabilities"]
        return {"checkpoint_sha256": r["checkpoint_sha256"],
                "eval_set_id": "+".join(f"{c}:{ro}:{v['set_id']}" for c, d in caps.items() for ro, v in d.items()),
                "evaluation_transitions": r["evaluation_transitions"],
                "evaluation_environment_ticks": r["evaluation_environment_ticks"], "n_steps": self.T,
                "n_episodes": max((es.episodes for d in self.sets.values() for es in d.values()), default=1),
                "frozen": True, "evaluation_mode": "frozen_weights", "knowledge_state_unchanged": True,
                "metrics": {"capabilities": caps, "evaluator_cost": r["cost"],
                            "headline": {c: {ro: {"competence": v["competence"], "met": v["met"]}
                                             for ro, v in d.items()} for c, d in caps.items()}},
                "per_world": r["per_world"],
                "evaluation_distribution": {"family": "+".join(caps), "split": "development",
                                            "n_worlds": sum(len(es) for d in self.sets.values()
                                                            for es in d.values() if es.role in self.roles),
                                            "development": True},
                "evaluator": dict(self.describe(), wall_s=r["cost"]["wall_s"], cpu_s=r["cost"]["cpu_s"])}
