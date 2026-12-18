"""Fixed, generic task descriptors (not learned): what the recognition prior conditions on.

They are coarse on purpose: the prior must learn which hypothesis classes to try from STRUCTURE (sizes, colours,
object counts, what changes), never from a task's identity."""
from __future__ import annotations

from typing import Any


def _objects(g: list[list[int]]) -> int:
    h, w = len(g), len(g[0])
    bg = max(range(10), key=lambda c: sum(r.count(c) for r in g))
    seen = [[False] * w for _ in range(h)]
    n = 0
    for i in range(h):
        for j in range(w):
            if g[i][j] != bg and not seen[i][j]:
                n += 1
                st = [(i, j)]
                seen[i][j] = True
                while st:
                    a, b = st.pop()
                    for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        x, y = a + da, b + db
                        if 0 <= x < h and 0 <= y < w and not seen[x][y] and g[x][y] == g[a][b]:
                            seen[x][y] = True
                            st.append((x, y))
    return n


def _bucket(n: int) -> str:
    return "0" if n == 0 else "1" if n == 1 else "2-3" if n <= 3 else "4-8" if n <= 8 else "9+"


def features(pairs: list[list[Any]]) -> list[str]:
    toks: set[str] = set()
    same = all(len(x) == len(y) and len(x[0]) == len(y[0]) for x, y in pairs)
    toks.add("same_shape" if same else "shape_changes")
    if not same:
        if all(len(y) * len(y[0]) < len(x) * len(x[0]) for x, y in pairs):
            toks.add("out_smaller")
        elif all(len(y) * len(y[0]) > len(x) * len(x[0]) for x, y in pairs):
            toks.add("out_larger")
        if len({(len(y), len(y[0])) for _, y in pairs}) == 1:
            toks.add("out_fixed_shape")
    cin = [set(c for r in x for c in r) for x, _ in pairs]
    cout = [set(c for r in y for c in r) for _, y in pairs]
    toks.add("new_colours" if any(o - i for i, o in zip(cin, cout)) else "no_new_colours")
    if any(i - o for i, o in zip(cin, cout)):
        toks.add("colours_removed")
    if same:
        fr = [sum(a != b for ra, rb in zip(x, y) for a, b in zip(ra, rb)) / (len(x) * len(x[0])) for x, y in pairs]
        m = sum(fr) / len(fr)
        toks.add("changed_none" if m == 0 else "changed_few" if m < 0.05 else "changed_some" if m < 0.25 else "changed_many")
        bg = [max(range(10), key=lambda c: sum(r.count(c) for r in x)) for x, _ in pairs]
        only_bg = all(all(a == b or a == k for ra, rb in zip(x, y) for a, b in zip(ra, rb)) for (x, y), k in zip(pairs, bg))
        toks.add("only_background_changes" if only_bg else "foreground_changes")
    oi = [_objects(x) for x, _ in pairs]
    oo = [_objects(y) for _, y in pairs]
    toks.add("in_objects_" + _bucket(round(sum(oi) / len(oi))))
    toks.add("objects_equal" if oi == oo else "objects_fewer" if all(b < a for a, b in zip(oi, oo))
             else "objects_more" if all(b > a for a, b in zip(oi, oo)) else "objects_vary")
    toks.add("demos_" + str(min(len(pairs), 4)))
    return sorted(toks)


__all__ = ["features"]
