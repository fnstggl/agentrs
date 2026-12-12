"""Append-only transition/evidence store with the indexes the scorer needs (by action, by target, by time).

Evidence for every hypothesis is kept as two bitsets over store indices (``applies`` and ``correct``), so a
hypothesis' accuracy, coverage, counterexamples and its accuracy *restricted to another hypothesis' scope* are a
few integer operations. Python ints are the bitsets (``int.bit_count`` is popcount).
"""
from __future__ import annotations

import dataclasses
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import IO, Any, Iterable, Iterator

from .features import value_kind
from .records import Query, Transition


def iter_bits(x: int) -> Iterator[int]:
    while x:
        low = x & -x
        yield low.bit_length() - 1
        x ^= low


def iter_bits_desc(x: int) -> Iterator[int]:
    while x:
        i = x.bit_length() - 1
        yield i
        x ^= 1 << i


def open_text(path: str | Path) -> IO[str]:
    """Open ``path`` for reading, or ``path.gz`` if only the gzipped file exists (archived models)."""
    p = Path(path)
    if not p.exists() and Path(str(p) + ".gz").exists():
        return gzip.open(str(p) + ".gz", "rt")
    return p.open()


class TransitionStore:
    def __init__(self) -> None:
        self.transitions: list[Transition] = []
        self.queries: list[Query] = []
        self.by_id: dict[str, int] = {}
        self.by_action: dict[str, list[int]] = defaultdict(list)
        self.action_bits: dict[str, int] = defaultdict(int)  # action -> bitset of its transitions
        self.target_bits: dict[str, int] = defaultdict(int)  # target -> bitset of transitions observing it
        self.targets_by_action: dict[str, Counter] = defaultdict(Counter)
        self.values: dict[tuple[str, str], Counter] = defaultdict(Counter)  # (target, action) -> value-key counts

    def __len__(self) -> int:
        return len(self.transitions)

    def add(self, tr: Transition) -> int:
        if tr.id in self.by_id:
            raise ValueError(f"duplicate transition id {tr.id}")
        i = len(self.transitions)
        self.transitions.append(tr)
        q = tr.query()
        _ = q.view  # materialise once
        self.queries.append(q)
        self.by_id[tr.id] = i
        self.by_action[tr.action].append(i)
        self.action_bits[tr.action] |= 1 << i
        for k, v in tr.outcome.items():
            self._index_target(i, k, v)
        return i

    def _index_target(self, i: int, k: str, v: Any) -> None:
        from .records import vkey
        if v is None:
            return
        self.target_bits[k] |= 1 << i
        tr = self.transitions[i]
        self.targets_by_action[tr.action][k] += 1
        self.values[(k, tr.action)][vkey(v)] += 1

    def set_outcome(self, i: int, fields: dict[str, Any]) -> list[str]:
        """Add late-arriving outcome fields (e.g. episode reward, deferred effects). Returns the new targets."""
        tr = self.transitions[i]
        new = []
        for k, v in fields.items():
            if v is None or k in tr.outcome:
                continue
            tr.outcome[k] = v
            self._index_target(i, k, v)
            new.append(k)
        return new

    def indices(self, action: str | None = None, target: str | None = None) -> list[int]:
        base = self.by_action.get(action, []) if action is not None else range(len(self.transitions))
        if target is None:
            return list(base)
        tb = self.target_bits.get(target, 0)
        return [i for i in base if (tb >> i) & 1]

    def mask(self, idxs: Iterable[int]) -> int:
        m = 0
        for i in idxs:
            m |= 1 << i
        return m

    def ids(self, bitset: int, limit: int = 5, recent_first: bool = True) -> list[str]:
        out = []
        it = iter_bits_desc(bitset) if recent_first else iter_bits(bitset)
        for i in it:
            out.append(self.transitions[i].id)
            if len(out) >= limit:
                break
        return out

    def recent_mask(self, window: int) -> int:
        n = len(self.transitions)
        if window <= 0 or window >= n:
            return (1 << n) - 1
        return ((1 << n) - 1) ^ ((1 << (n - window)) - 1)

    # ------------------------------------------------------------------ persistence
    def dump_jsonl(self, path: Path) -> None:
        with Path(path).open("w") as f:
            for tr in self.transitions:
                f.write(json.dumps(tr.to_dict(), default=str) + "\n")

    @staticmethod
    def load_jsonl(path: Path) -> list[Transition]:
        out = []
        with open_text(path) as f:
            for line in f:
                if line.strip():
                    out.append(Transition.from_dict(json.loads(line)))
        return out


@dataclasses.dataclass
class _PathStat:
    n: int = 0
    kinds: Counter = dataclasses.field(default_factory=Counter)
    distinct: set = dataclasses.field(default_factory=set)
    overflow: bool = False


class FeatureStats:
    """Data-driven feature typing: which paths are numeric, categorical, identifiers or free text."""

    CAP = 64

    def __init__(self) -> None:
        self.paths: dict[str, _PathStat] = {}

    def update(self, view: dict[str, Any]) -> None:
        for p, v in view.items():
            s = self.paths.get(p)
            if s is None:
                s = self.paths[p] = _PathStat()
            s.n += 1
            s.kinds[value_kind(v)] += 1
            if not s.overflow:
                try:
                    s.distinct.add(v if not isinstance(v, (list, dict)) else json.dumps(v, sort_keys=True))
                except TypeError:
                    s.overflow = True
                if len(s.distinct) > self.CAP:
                    s.overflow = True
                    s.distinct = set()

    def kind(self, path: str, value: Any = None) -> str:
        """num | cat | id | text | date. Unknown paths fall back to the value's own shape."""
        if path == "t":
            return "num"
        s = self.paths.get(path)
        if s is None or s.n == 0:
            k = value_kind(value)
            return {"bool": "cat", "null": "cat"}.get(k, k)
        kinds = Counter({k: c for k, c in s.kinds.items() if k != "null"}) or s.kinds
        k = kinds.most_common(1)[0][0]
        if k in ("bool", "null"):
            return "cat"
        if k == "cat":
            nd = self.CAP + 1 if s.overflow else len(s.distinct)
            if s.n >= 10 and nd > max(12, 0.3 * s.n):
                return "text"
            return "cat"
        return k

    def values(self, path: str) -> list[Any]:
        s = self.paths.get(path)
        return [] if s is None or s.overflow else sorted(s.distinct, key=lambda v: json.dumps(v, default=str))

    def frequent_numeric(self, limit: int = 20) -> list[str]:
        ps = [(s.n, p) for p, s in self.paths.items() if self.kind(p) == "num"]
        return [p for _, p in sorted(ps, key=lambda x: (-x[0], x[1]))[:limit]]
