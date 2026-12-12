"""SWM v2 on ServeLearnBench: the official block-protocol ``Method`` adapter (push-only, equal learner budgets) and the
criterion-F measurement on SLB drift windows.

Modules importable anywhere (stdlib + swm2): ``blocks`` (agent-visible projection, L0 replay), ``material`` (L2 block
material and instructions), ``push`` (push-only briefing, v1-equal budget), ``fmeasure`` (criterion F).
``method`` (``SWMv2Method``) needs the ServeLearnBench venv (it subclasses ``servelearnbench.methods.Method``).
"""
