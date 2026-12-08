"""The declared specification of a Mode B universe (docs/UNIVERSE_MODE_B.md sections 2, 4, 12).

    spec = UniverseSpec(world=generated_world(default_world_config(), seed=7), slots=("ppo",) * 4 + ("random",) * 2)
    spec.sha256()                      # the universe identity (canonical JSON)
    cfg, params, state0, info = resolve_world(spec)

Everything that changes what an experiment IS lives here and is hashed: the world (configuration and seed, or a Mode A
family world), the research condition, the population (kind per slot), the newborn policy, the declared signal mode,
the learner seed and hyperparameters, and the schedule (rollout, epoch, checkpoint). Nothing in a spec is ever given to
a learner; the population layer receives only the slot kinds and network hyperparameters it needs to build its minds.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field

from ..config import M2Config, M3Config, M4Config, WorldConfig

SPEC_FORMAT = "crucible6.universe.spec/1"

# section 12: research conditions. Only `plain_persistent` is implemented; the others are separate declared conditions
# that must never be mixed into it silently, so the runner refuses them until they exist.
CONDITIONS = {
    "plain_persistent": True,
    "autonomous_curriculum": False,
    "learner_generated_challenges": False,
}
SLOT_KINDS = ("ppo", "random")
NEWBORN_POLICIES = ("inherit", "newcomer")
POPULATION_MODES = ("independent",)
BACKENDS = ("ref", "jaxb")
WORLD_SOURCES = ("generated", "family")
TRACKS = ("A",)
PHASES = ("development", "test", "diagnostic")
SIGNAL_MODES = ("observation_only", "viability", "survival", "intake", "team_intake")


def default_world_config(**overrides) -> WorldConfig:
    """The default Mode B world (section 2): a v4 world (m2 + m3 with respawn + m4) of 20 x 20 with 6 agents, the
    default chemistry, sunlight, renewable sources and deposits. Overrides are WorldConfig fields."""
    base = dict(height=20, width=20, n_agents=6, m2=M2Config(), m3=M3Config(respawn=True), m4=M4Config())
    base.update(overrides)
    return WorldConfig(**base)


def generated_world(cfg: WorldConfig, seed: int) -> dict:
    return {"source": "generated", "cfg": json.loads(cfg.to_json()), "seed": int(seed)}


def family_world(family: str, seed: int, split: str = "train") -> dict:
    return {"source": "family", "family": str(family), "seed": int(seed), "split": str(split)}


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class UniverseSpec:
    world: dict
    slots: tuple
    condition: str = "plain_persistent"
    newborn: str = "inherit"
    signal: str = "viability"
    learner_seed: int = 0
    rollout: int = 64                     # ticks per learner update (PPO rollout length T)
    ppo: dict = field(default_factory=dict)   # learn.ppo_rnn.PPOHParams overrides
    population_mode: str = "independent"
    backend: str = "ref"
    checkpoint_every: int = 16384         # joint checkpoint interval (ticks); a multiple of rollout and epoch_ticks
    epoch_ticks: int = 1024               # telemetry epoch
    chunk_ticks: int = 512                # kernel store log segment
    trace_level: int = 1
    track: str = "A"
    phase: str = "development"
    experiment_id: str = ""
    keep_last: int = 2                    # learner-blob retention (section 11)
    keep_every_ticks: int = 0             # 0: keep every checkpoint's learner blob

    def __post_init__(self):
        object.__setattr__(self, "slots", tuple(str(s) for s in self.slots))
        object.__setattr__(self, "ppo", dict(self.ppo))
        object.__setattr__(self, "world", json.loads(_canon(self.world)))

    # ------------------------------------------------------------------ validation
    def check(self, cfg: WorldConfig | None = None) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown research condition {self.condition!r}; declared: {sorted(CONDITIONS)}")
        if not CONDITIONS[self.condition]:
            raise NotImplementedError(f"condition {self.condition!r} is declared but not implemented; it is a separate "
                                      f"research condition and is never mixed into plain_persistent")
        if self.world.get("source") not in WORLD_SOURCES:
            raise ValueError(f"world.source must be one of {WORLD_SOURCES}")
        bad = [s for s in self.slots if s not in SLOT_KINDS]
        if bad or not self.slots:
            raise ValueError(f"slots must be a non-empty tuple over {SLOT_KINDS}, got {self.slots}")
        if self.newborn not in NEWBORN_POLICIES:
            raise ValueError(f"newborn must be one of {NEWBORN_POLICIES}")
        if self.signal not in SIGNAL_MODES:
            raise ValueError(f"signal must be one of {SIGNAL_MODES}")
        if self.population_mode not in POPULATION_MODES:
            raise ValueError(f"population_mode must be one of {POPULATION_MODES}")
        if self.backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        if self.track not in TRACKS or self.phase not in PHASES:
            raise ValueError(f"track must be in {TRACKS}, phase in {PHASES}")
        for name in ("rollout", "checkpoint_every", "epoch_ticks", "chunk_ticks"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.checkpoint_every % self.rollout or self.checkpoint_every % self.epoch_ticks:
            raise ValueError("checkpoint_every must be a multiple of rollout and of epoch_ticks (checkpoints only at "
                             "learner update and epoch boundaries)")
        if self.trace_level not in (0, 1, 2, 3):
            raise ValueError("trace_level must be 0..3")
        if self.keep_last < 1 or self.keep_every_ticks < 0:
            raise ValueError("keep_last >= 1, keep_every_ticks >= 0")
        if not 0 <= int(self.learner_seed) < 2 ** 31:
            raise ValueError("learner_seed must be in [0, 2^31)")
        from ..learn.ppo_rnn import PPOHParams
        names = {f.name for f in dataclasses.fields(PPOHParams)}
        unknown = set(self.ppo) - names
        if unknown:
            raise ValueError(f"unknown PPO hyperparameters {sorted(unknown)}")
        if cfg is not None:
            if len(self.slots) != cfg.n_agents:
                raise ValueError(f"{len(self.slots)} slot kinds for {cfg.n_agents} agent slots")
            m4 = getattr(cfg, "m4", None)
            if m4 is not None and int(m4.measure_noise) > 0:
                raise NotImplementedError("Mode B does not handle MEASURE-noise run secrets (measure_noise > 0)")
            if self.backend == "jaxb" and getattr(cfg, "m3", None) is not None and cfg.m2 is None:
                raise ValueError("jaxb implements v3 on a v2 base only")
            if self.signal == "team_intake" and getattr(cfg, "m3", None) is None:
                raise ValueError("team_intake needs a v3 world")

    # ------------------------------------------------------------------ identity
    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["slots"] = list(self.slots)
        d["format"] = SPEC_FORMAT
        return d

    def to_json(self) -> str:
        return _canon(self.to_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_json(cls, text: str) -> "UniverseSpec":
        d = json.loads(text)
        if d.pop("format", None) != SPEC_FORMAT:
            raise ValueError("not a crucible6 universe spec")
        names = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown spec fields {sorted(unknown)}")
        return cls(**d)

    def ppo_hparams(self):
        from ..learn.ppo_rnn import PPOHParams
        return dataclasses.replace(PPOHParams(n_steps=int(self.rollout)), **self.ppo)


def world_config(spec: UniverseSpec) -> WorldConfig:
    """The WorldConfig of a spec without generating the world (for a family: the family's configuration)."""
    w = spec.world
    if w["source"] == "generated":
        return WorldConfig.from_json(_canon(w["cfg"]))
    from ..gen import disc
    return disc.family_config(w["family"])


def resolve_world(spec: UniverseSpec):
    """(cfg, params, state0, info) of the spec's world. GENERATOR / EVALUATOR side: params hold the hidden laws and a
    family world's mechanism record is returned in info["record"] (evaluator-side only, never written to a file a
    learner could open). info also carries {"source", "seed_requested", "seed_used", "tries"}."""
    w = spec.world
    if w["source"] == "generated":
        from .. import gen
        cfg = world_config(spec)
        params, state0, report, seed_used = gen.generate_admitted(cfg, int(w["seed"]))
        info = {"source": "generated", "seed_requested": int(w["seed"]), "seed_used": int(seed_used),
                "tries": int(report.get("tries", 1)), "record": None}
        return cfg, params, state0, info
    from ..gen import disc
    dw = disc.generate(w["family"], int(w["seed"]), split=w.get("split", "train"))
    info = {"source": "family", "seed_requested": int(dw.seed_requested), "seed_used": int(dw.seed_used),
            "tries": int(dw.summary.get("tries", 1)), "record": dw.record}
    return dw.cfg, dw.params, dw.state0, info


__all__ = ["UniverseSpec", "CONDITIONS", "SLOT_KINDS", "NEWBORN_POLICIES", "default_world_config",
           "generated_world", "family_world", "world_config", "resolve_world"]
