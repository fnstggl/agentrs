"""The online protocol's outcome bit for RE-ATTEMPTS of learning-stream tasks (Team SW, round 3 integration).

This is the ONE place in the NEO harness, outside ``swm2.core.SWMv2.run_task``, that asks the development
environment's evaluator for an outcome. It exists for the SkillWeaver port's evidence class ``reattempt_outcome``
(P2 brief, Team SW, evidence source 2: "Re-attempts with grader outcome on learning-stream tasks ... Record the outcome
bit the online protocol already provides. Do not add new grader access anywhere else"):

* it answers ONLY for the learning-stream refs it was built with; any other ref (practice pool, test_dev, anything)
  raises ``PermissionError`` before the evaluator is touched;
* it returns ONLY the success bit (no score, no grader detail) -- the same bit ``SWMv2.run_task`` gives the learner
  for the stream episode of that task;
* every answer is counted (``calls``), so a run reports how many evaluator calls re-attempts made.

The evaluator runs evaluator-side, exactly as for a stream episode (``dev.evaluate`` on the episode's own env). The
learning code (``swm2.skills.sw_port``) never sees this module: it receives a callable. A build without
re-attempts (``practice_reattempts`` 0, or any build without practice) never constructs it.
``test_swm2_sw_neo.py`` pins this file as the only such call site in ``neo_ab``.
"""
from __future__ import annotations

from typing import Any, Iterable


class StreamOutcomeBit:
    def __init__(self, dev: Any, stream_refs: Iterable[str]) -> None:
        self._dev = dev
        self.stream = frozenset(stream_refs)
        self.calls = 0
        self.refused: list[str] = []

    def __call__(self, ref: str, env: Any, episode: Any) -> bool:
        if ref not in self.stream:
            self.refused.append(str(ref))
            raise PermissionError(f"{ref} is not a learning-stream task: the protocol gives no outcome for it")
        self.calls += 1
        return bool(self._dev.evaluate(ref, env, episode).success)


__all__ = ["StreamOutcomeBit"]
