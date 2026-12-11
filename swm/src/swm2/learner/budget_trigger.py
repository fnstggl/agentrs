"""Budget-burn L1 trigger (P3A recommendation 1).

When an agent has used >= 50 % of its turn budget but has not committed a single write, it
is likely to leave the task without having learned anything.  Firing L1 at that point gives
the in-task learner one more chance to request a commit plan.

The function is LLM-free and environment-agnostic.  It is used by ``InTaskLearner.maybe_note``
(and callers that query the trigger separately) alongside the existing surprise-score threshold.
The check is additive: existing trigger logic is unchanged when the flag is off (default).
"""
from __future__ import annotations


def should_fire_budget_trigger(
    turns_used: int,
    max_turns: int,
    committed_writes: int,
    *,
    threshold: float = 0.5,
) -> bool:
    """Return True when the budget-burn condition is met.

    Parameters
    ----------
    turns_used:
        How many executor turns have been consumed so far in this task.
    max_turns:
        The maximum turns allowed for this task (from the protocol).
    committed_writes:
        How many knowledge-repository writes have been committed (L2 commits) so far
        in this task.  Zero means no learning has been persisted yet.
    threshold:
        The fraction of ``max_turns`` at which the trigger fires (default 0.5, i.e. 50 %).

    Returns
    -------
    bool
        True when ``turns_used >= threshold * max_turns`` **and** ``committed_writes == 0``.
        False in all other cases, including when ``max_turns <= 0``.
    """
    if max_turns <= 0:
        return False
    return turns_used >= threshold * max_turns and committed_writes == 0
