"""Mode B: the persistent open-ended Universe runner (docs/UNIVERSE_MODE_B.md; RECOVERY_DIRECTIVE sections 7, 8, 14, 16).

    from crucible6.universe import Universe, UniverseSpec, default_world_config, generated_world
    spec = UniverseSpec(world=generated_world(default_world_config(), seed=7), slots=("ppo",) * 4 + ("random",) * 2)
    u = Universe.create("/workspace/crucible6-runs/persist/demo", spec)
    u.run(until_tick=65536, wall_limit_s=3600)          # resumable: Universe.open(dir).run(...) after a kill
    from crucible6.universe.branch import Evaluator    # evaluator-side counterfactual branches (read-only main line)

Modules: spec (declared conditions), codec (packed joint action code + kernel step), population (LEARNER side: the
minds), accounting (exact experience counters), telemetry (EVALUATOR side: long-horizon epoch statistics), runner
(the persistent main line over kernel.runner / kernel.store), branch (EVALUATOR side: counterfactual branches).
Engineering infrastructure: a run of it is never by itself evidence of learning or discovery.
"""
from .spec import (CONDITIONS, NEWBORN_POLICIES, SLOT_KINDS, UniverseSpec, default_world_config,  # noqa: F401
                   family_world, generated_world, resolve_world, world_config)
from .codec import ActionCodec, make_step  # noqa: F401
from .accounting import Accounting  # noqa: F401
from .runner import MAIN, Universe, acting_seed, mind_seed, world_observation  # noqa: F401
