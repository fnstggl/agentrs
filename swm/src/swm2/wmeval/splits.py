"""Split builders. Every builder that returns a train/test pair asserts that no test episode (and, for held-out
task splits, no test task) is in the training set; subset masks are functions of the training set and of the test
transitions' *inputs* (action, args), except the context-dependent mask, which by definition selects on outcomes
(it only selects rows to score; no predictor sees it)."""
from __future__ import annotations

import copy
from collections import defaultdict
from typing import Iterable, Sequence

import numpy as np

from .context import LITERAL_IDS, id_tokens, unit_of
from .data import Episode, Step, arg_ids, arg_pattern, make_step


class LeakageError(AssertionError):
    pass


def assert_no_leakage(train: Sequence[Episode], test: Sequence[Episode], by_task: bool = False) -> None:
    tr_eps = {e.episode for e in train}
    te_eps = {e.episode for e in test}
    if tr_eps & te_eps:
        raise LeakageError(f"episodes in both train and test: {sorted(tr_eps & te_eps)[:3]}")
    tr_uid = {s.uid for e in train for s in e.steps}
    if any(s.uid in tr_uid for e in test for s in e.steps):
        raise LeakageError("a test transition is in the training set")
    if by_task:
        both = {e.task for e in train} & {e.task for e in test}
        if both:
            raise LeakageError(f"tasks in both train and test: {sorted(both)[:3]}")


def train_test(train: Sequence[Episode], test: Sequence[Episode], by_task: bool = False
               ) -> tuple[list[Episode], list[Episode]]:
    assert_no_leakage(train, test, by_task)
    return list(train), list(test)


def kfold_by_task(eps: Sequence[Episode], k: int = 5) -> list[tuple[list[Episode], list[Episode]]]:
    """Grouped k-fold: every task's episodes are all in one fold (deterministic: sorted task names, round robin)."""
    tasks = sorted({e.task for e in eps})
    fold = {t: i % k for i, t in enumerate(tasks)}
    out = []
    for i in range(k):
        out.append(train_test([e for e in eps if fold[e.task] != i], [e for e in eps if fold[e.task] == i],
                              by_task=True))
    return out


def prefixes(stream: Sequence[Episode], ks: Iterable[int]) -> list[tuple[int, list[Episode]]]:
    return [(k, list(stream[:k])) for k in ks if k <= len(stream)]


def combo(s: Step) -> tuple[str, str]:
    return s.action, arg_pattern(s.args)


def steps(eps: Iterable[Episode]) -> list[Step]:
    return [s for e in eps for s in e.steps]


def unseen_combo_masks(train: Sequence[Step], test: Sequence[Step]) -> dict[str, np.ndarray]:
    """Test rows whose (action key, arg-name pattern) never occurred in training; split by whether the key did."""
    combos = {combo(s) for s in train}
    keys = {s.action for s in train}
    new_combo = np.array([combo(s) not in combos for s in test], dtype=bool)
    new_key = np.array([s.action not in keys for s in test], dtype=bool)
    return {"unseen_combo": new_combo, "unseen_key": new_key, "seen_key_new_pattern": new_combo & ~new_key}


def entity_ids(s: Step) -> set[str]:
    return {v for _, v in arg_ids(s.args) if v.lower() not in LITERAL_IDS}


def train_id_set(train: Sequence[Step]) -> set[str]:
    out: set[str] = set()
    for s in train:
        out |= entity_ids(s)
        out |= id_tokens(s.obs)
    return out


def unseen_entity_mask(train: Sequence[Step], test: Sequence[Step]) -> np.ndarray:
    """Seen operation, new ids: the (action key, arg pattern) occurred in training, the call names at least one
    identifier, and none of its identifiers appears anywhere in training (arguments or observations)."""
    combos = {combo(s) for s in train}
    known = train_id_set(train)
    out = []
    for s in test:
        ids = entity_ids(s)
        out.append(combo(s) in combos and bool(ids) and not (ids & known))
    return np.array(out, dtype=bool)


def context_dependent_mask(reference: Sequence[Step], test: Sequence[Step]) -> np.ndarray:
    """Test rows whose (action key, arg pattern) has both outcomes among ``reference`` (normally train + test):
    the cases where a frequency over the action alone cannot be right every time."""
    seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    for s in reference:
        seen[combo(s)].add(s.status)
    return np.array([len(seen[combo(s)]) == 2 for s in test], dtype=bool)


NOT_CONNECTED = ('{{"error": {{"code": 401, "message": "No {app} account is connected to this workspace '
                 '(no credentials configured for this service)."}}}}')


def flip_connectivity(eps: Sequence[Episode], unit: str) -> tuple[list[Episode], list[list[bool]]]:
    """Synthetic dynamics shift: every call to service ``unit`` now answers 401 not-connected. Returns copies of the
    episodes (inputs untouched) and, per episode, which steps were rewritten."""
    out, flags = [], []
    app = unit.split("/")[0]
    for e in eps:
        new_steps, fl = [], []
        for s in e.steps:
            hit = "/" in s.action and unit_of(s.action) == unit
            if hit:
                new_steps.append(make_step(s.source + "+flip", e.episode + "+flip", s.task, s.step, s.turn, s.tool,
                                           s.action, s.args, False, NOT_CONNECTED.format(app=app), None, True))
            else:
                c = copy.copy(s)
                c.source, c.episode, c.logged = s.source + "+flip", e.episode + "+flip", None
                new_steps.append(c)
            fl.append(hit)
        out.append(Episode(e.source + "+flip", e.episode + "+flip", e.task, e.order, new_steps, None, None))
        flags.append(fl)
    return out, flags
