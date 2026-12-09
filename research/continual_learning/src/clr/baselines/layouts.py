"""Public x_layout strings -> RES-E MechLearner layouts (EVAL-P5).

The layout is derived ONLY from the episode's public ``public_info["x_layout"]`` string, which the manifest copies
verbatim into the learner kwargs (the learner factory receives no other episode information). Parsing follows RES-E's
own runs (experiments/RES-E-EVALX/manifest.json for E-B4; experiments/RES-E-EB9/run.py:parse for E-B9).
``x_layout=None`` gives the layout-free variant (all columns are candidate parents, one library per output).
"""
from __future__ import annotations

import re
from typing import Optional

EB4 = re.compile(r"\[x_1\.\.x_(\d+) \((\d+) each\), cue_1\.\.cue_\d+ \((\d+) each\)\]")
EB9 = re.compile(r"\[s\((\d+)\), a\((\d+)\), ctx\((\d+)\)\]")


def layout_from_x_layout(x_layout: Optional[str]) -> Optional[dict]:
    if not x_layout:
        return None
    m = EB4.fullmatch(x_layout.strip())
    if m:
        p, ds, dc = (int(g) for g in m.groups())
        shared = [list(range(j * ds, (j + 1) * ds)) for j in range(p)]
        lay: dict = {"shared": shared}
        if dc:
            base = p * ds
            lay["ctx_chunks"] = [list(range(base + j * dc, base + (j + 1) * dc)) for j in range(p)]
            lay["ctx_map"] = list(range(p))
        return lay
    m = EB9.fullmatch(x_layout.strip())
    if m:
        n, a, c = (int(g) for g in m.groups())
        s, act, ctx = list(range(n)), list(range(n, n + a)), list(range(n + a, n + a + c))
        lay = {"inputs": s + act}
        if c:
            lay["ctx_chunks"] = ([ctx[i * (c // n):(i + 1) * (c // n)] for i in range(n)] if c % n == 0 else [ctx])
        return lay
    raise ValueError(f"no parser for x_layout {x_layout!r}")


def build_mech(public_spec: dict, seed: int = 0, x_layout: Optional[str] = None, **cfg):
    from ..mech.learner import MechLearner
    return MechLearner(int(public_spec["in_dim"]), int(public_spec["out_dim"]),
                       layout=layout_from_x_layout(x_layout), seed=seed, **cfg)
