"""The always-awake frequency baseline of the world model: a hierarchical Pitman-Yor (HPY) predictor per target.

For a target ``T`` (status, shape, reward, effect:...) and an action ``a`` the predictive distribution over outcome
values is a two-level Pitman-Yor/Chinese-restaurant estimate (Teh 2006, minimal-path table counts):

* **action level**  ``P_a(v) = max(c_a(v) - d, 0) / (n_a + theta) + (theta + d K_a) / (n_a + theta) * G(v)``
* **target level**  ``G(v) = max(m(v) - d, 0) / (m + theta) + (theta + d K) / (m + theta) * [v unseen for T]``

``c_a(v)`` counts ``v`` among the ``n_a`` arrivals of ``(T, a)`` and ``K_a`` is the number of distinct values seen for
``(T, a)``; ``m(v)`` is the number of *actions* for which ``v`` has been seen (one "table" per (action, value)),
``m`` the number of tables and ``K`` the number of distinct values of ``T``. The mass of a value never seen for ``T``
is reported under the key ``"<new>"`` (the same convention as every frequency baseline in this package: the
unseen-value bucket is the probability given to whatever unseen value occurs).

Why this and not per-(target, action) counts with a fixed unseen mass:

* an action never seen before backs off to what *tools in general* return for ``T`` (most tools return ``ok``);
* the probability of a never-seen value follows the observed rate of new values (``d K`` grows with the number of
  distinct values), so an action that has produced three different error classes in eight calls is expected to
  produce a fourth more often than one that returned ``ok`` thirty times;
* with no data at all every value is new: ``P("<new>") = 1`` (instead of "no prediction").

``d = theta = 1/2`` (the half pseudo-count used by every KT-smoothed baseline here) were fixed by argument before
any measurement; there is no fitted parameter.

The history is kept in *arrival order* (late fields such as episode reward arrive after later transitions), so
``p(T, a, v, at=s)`` recomputes the baseline exactly as it was when the outcome with arrival number ``s`` arrived.
The world model's Bayes factors need that for hypotheses proposed after the fact.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from typing import Iterable

NEW = "<new>"
_INF = 1 << 62


class HPYBaseline:
    def __init__(self, discount: float = 0.5, theta: float = 0.5) -> None:
        if not (0.0 <= discount < 1.0 and theta > -discount):
            raise ValueError("Pitman-Yor parameters need 0 <= d < 1 and theta > -d")
        self.d = float(discount)
        self.theta = float(theta)
        self.seq = 0
        self.arrivals: list[tuple[int, str]] = []          # (transition index, target), arrival order
        self.at: dict[tuple[int, str], int] = {}            # (transition index, target) -> arrival number
        self.vk_at: dict[tuple[int, str], str] = {}         # (transition index, target) -> value key that arrived
        self._n_ta: dict[tuple[str, str], list[int]] = defaultdict(list)        # arrivals of (T, a)
        self._c_tav: dict[tuple[str, str, str], list[int]] = defaultdict(list)  # arrivals of (T, a, v)
        self._tab_ta: dict[tuple[str, str], list[int]] = defaultdict(list)      # first arrival of each v for (T, a)
        self._tab_t: dict[str, list[int]] = defaultdict(list)                   # tables of T
        self._tab_tv: dict[tuple[str, str], list[int]] = defaultdict(list)      # tables of (T, v)
        self._first_t: dict[str, list[int]] = defaultdict(list)                 # first arrival of each v for T
        self._vals_t: dict[str, dict[str, int]] = defaultdict(dict)             # v -> first arrival, for T
        self._vals_ta: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)

    # ------------------------------------------------------------------ updates
    def add(self, i: int, target: str, action: str, vk: str) -> int:
        """Record the arrival of value-key ``vk`` for ``(target, action)`` on transition ``i``. Returns its arrival
        number."""
        s = self.seq
        self.seq += 1
        self.arrivals.append((i, target))
        self.at[(i, target)] = s
        self.vk_at[(i, target)] = vk
        ta = (target, action)
        self._n_ta[ta].append(s)
        self._c_tav[(target, action, vk)].append(s)
        if vk not in self._vals_ta[ta]:
            self._vals_ta[ta][vk] = s
            self._tab_ta[ta].append(s)
            self._tab_t[target].append(s)
            self._tab_tv[(target, vk)].append(s)
        if vk not in self._vals_t[target]:
            self._vals_t[target][vk] = s
            self._first_t[target].append(s)
        return s

    # ------------------------------------------------------------------ queries
    def _g(self, target: str, vk: str, s: int) -> float:
        m = bisect_left(self._tab_t.get(target, ()), s)
        if m == 0:
            return 1.0  # nothing seen for this target: every value is new
        mv = bisect_left(self._tab_tv.get((target, vk), ()), s)
        if mv:
            return (mv - self.d) / (m + self.theta)
        k = bisect_left(self._first_t.get(target, ()), s)
        return (self.theta + self.d * k) / (m + self.theta)

    def p(self, target: str, action: str, vk: str, at: int | None = None) -> float:
        """Predictive probability of value-key ``vk`` (an unseen value gets the ``"<new>"`` mass) for
        ``(target, action)`` given the arrivals before arrival number ``at`` (default: all so far)."""
        s = _INF if at is None else at
        ta = (target, action)
        n = bisect_left(self._n_ta.get(ta, ()), s)
        g = self._g(target, vk, s)
        if n == 0:
            return g
        c = bisect_left(self._c_tav.get((target, action, vk), ()), s)
        k = bisect_left(self._tab_ta.get(ta, ()), s)
        own = (c - self.d) / (n + self.theta) if c else 0.0
        return own + (self.theta + self.d * k) / (n + self.theta) * g

    def p_at(self, i: int, target: str, action: str, vk: str) -> float:
        """The baseline's probability of ``vk`` when transition ``i``'s ``target`` arrived."""
        return self.p(target, action, vk, self.at.get((i, target)))

    def dist(self, target: str, action: str, at: int | None = None) -> dict[str, float]:
        """The full predictive distribution: every value seen for ``target`` (on any action) plus ``"<new>"``."""
        s = _INF if at is None else at
        out = {vk: self.p(target, action, vk, at) for vk, first in self._vals_t.get(target, {}).items() if first < s}
        out[NEW] = self.p(target, action, NEW if NEW not in self._vals_t.get(target, {}) else "\0new", at)
        return out

    def seen(self, target: str, vk: str, at: int | None = None) -> bool:
        """Had ``vk`` been seen for ``target`` (on any action) before arrival number ``at``?"""
        first = self._vals_t.get(target, {}).get(vk)
        return first is not None and (at is None or first < at)

    def n(self, target: str, action: str) -> int:
        return len(self._n_ta.get((target, action), ()))

    def values(self, target: str, action: str | None = None) -> list[str]:
        if action is None:
            return list(self._vals_t.get(target, {}))
        return list(self._vals_ta.get((target, action), {}))

    # ------------------------------------------------------------------ persistence
    def order(self) -> list[list]:
        return [[i, t] for i, t in self.arrivals]

    @staticmethod
    def replay_order(stored: Iterable[Iterable] | None, n_transitions: int,
                     outcomes: list[dict]) -> list[tuple[int, str]]:
        """Arrival order to rebuild from: the stored one, completed by any (transition, target) it lacks in index
        order (models saved before arrival order was recorded fall back to index order)."""
        seen: set[tuple[int, str]] = set()
        out: list[tuple[int, str]] = []
        for i, t in stored or ():
            key = (int(i), str(t))
            if key[0] < n_transitions and key[1] in outcomes[key[0]] and outcomes[key[0]][key[1]] is not None \
                    and key not in seen:
                seen.add(key)
                out.append(key)
        for i in range(n_transitions):
            for t, v in outcomes[i].items():
                if v is not None and (i, t) not in seen:
                    seen.add((i, t))
                    out.append((i, t))
        return out
