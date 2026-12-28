"""A learner that can improve how it learns: worlds with hidden laws, a discovery loop, meta-learning, and an editable improver.

Trusted (never editable): core, engine_*, worlds, driver, stats. Editable only as typed data: the learner program L and the improver
program I (``genome``), interpreted by ``dsl`` and ``learner`` / ``improver``. No proposal is ever executed as code.
"""
