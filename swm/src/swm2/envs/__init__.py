"""Step-level development environments for SWM v2 (ARCHITECTURE_V2 §2, ``swm2.envs``).

* ``toy.ToyShopDev``  -- free, deterministic toy shop with hidden mechanics and a drift switch (tests, mechanics);
* ``ab.ABDev``        -- AutomationBench development tasks through the frozen v1 adapter (AB venv only);
* ``protocol``        -- the ``DevEnvironment`` contract and the scalar feedback protocol shared by every condition.
"""
from .ab import ab_action_key, is_dev, normalise_route
from .protocol import DevEnvironment, Feedback, StepEnv, feedback_text, scalar_feedback
from .toy import SCOPE as TOY_SCOPE
from .toy import Request, ToyShopDev, ToyShopEnv

__all__ = ["DevEnvironment", "Feedback", "StepEnv", "feedback_text", "scalar_feedback", "ToyShopDev", "ToyShopEnv",
           "Request", "TOY_SCOPE", "ab_action_key", "is_dev", "normalise_route"]
