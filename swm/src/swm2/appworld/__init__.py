"""AppWorld (StonyBrookNLP/appworld, code Apache-2.0; data v0.1.0 under an encrypted-redistribution licence) as a
step-level development environment for SWM v2 -- DEVELOPMENT ids (train + dev) only.

* ``splits``          -- paths (all outputs under /home/user/swm_ext/p2_appworld), the dev allow-list, reserved counts;
* ``docs``            -- the agent-visible API documentation: action keys ``<app>.<api>``, read/write classes,
                         read-back rules;
* ``env``             -- ``AppWorldEnv`` (ToolEnvironment: list_apps / list_apis / show_api_doc / call_api /
                         complete_task; one world process per instance) and ``AppWorldDev`` (DevEnvironment with the
                         scalar feedback wrapper);
* ``worker``          -- the world process (AppWorld venv);
* ``skills_adapter``  -- ``AppWorldSkillEnv``: the ``swm2.skills.envs.SkillEnv`` protocol (catalogue, fresh instances,
                         effect extraction, read-back probes, audit-only DB diff);
* ``smoke``           -- the paid frozen-executor smoke (no plugins).

Nothing here reads ground truth. LLM-free gold replays live in tests/swm2/appworld/_privileged_gold.py only.
"""
from .splits import ReservedTaskError, dev_ids, is_dev, require_dev, reserved_counts

__all__ = ["ReservedTaskError", "dev_ids", "is_dev", "require_dev", "reserved_counts"]
