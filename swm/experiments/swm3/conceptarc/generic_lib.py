"""Generic zero-shot abstraction library (control): the model writes general grid functions WITHOUT seeing any task,
in the same format and through the same admission checks as the experience library (swm2.cl.learn).

    generic_lib.py --out /home/user/carc/ca/generic_lib.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402,F401

from run_ca import make_chat  # noqa: E402
from swm2.cl.learn import SYSTEM_ABSTRACT, _sig  # noqa: E402
from swm2.cl.library import DEF, NAME, Library  # noqa: E402

THEMES = ["objects and connected components (finding, filtering, sorting, measuring, recolouring objects)",
          "geometry (cropping, bounding boxes, mirroring, rotating, scaling, tiling, symmetry, translation)",
          "colours and counting (background, colour counts, majority/minority colours, recolouring by rule)",
          "lines, rays, filling and boundaries (draw lines, extend until obstacle, flood fill, enclosed regions, "
          "borders, moving objects until they touch something)",
          "PREDICATES over objects (kind 'predicate', the object interface): size, colour, shape, position, "
          "orientation, holes, enclosure, relations to other objects or to the grid border",
          "ACTIONS on one object (kind 'action', the object interface): recolour, delete, move or extend until "
          "something stops it, fill holes, mirror, copy, outline"]

SYSTEM = SYSTEM_ABSTRACT.split("Reply with ONE JSON object")[0] + (
    "Reply with ONE JSON object and nothing else:\n{\"functions\": [{\"name\": \"snake_case_name\", \"kind\": "
    "\"stage\" or \"helper\", \"doc\": \"one line\", \"code\": \"def snake_case_name(grid, ...):\\n    ...\", "
    "\"domain\": {\"param\": [values] or \"colour\"}}]}")


def parse(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        return []
    out = []
    for f in obj.get("functions") or []:
        code = str(f.get("code", "")).rstrip()
        m2 = DEF.search(code)
        dom = f.get("domain") or {}
        if not m2 or f.get("kind") not in ("stage", "helper", "objects", "predicate", "action") or not isinstance(dom, dict):
            continue
        if not all(v == "colour" or isinstance(v, list) for v in dom.values()):
            continue
        out.append({"name": m2.group(1), "kind": f["kind"], "doc": str(f.get("doc", ""))[:200], "code": code,
                    "domain": dom if f["kind"] != "helper" else {}})
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--per", type=int, default=12)
    a = p.parse_args()
    chat = make_chat("generic_lib")
    users = [f"There is no puzzle yet. Write a library of {a.per} GENERAL functions about: {t}. The current library "
             "is empty. Make them correct, small, parameterised, and useful for many different grid puzzles; at "
             "least half should be stages." for t in THEMES]
    res = []

    def ask(u: str) -> tuple[list, list]:
        got, rs = [], []
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}]
        for _ in range(3):
            r = chat(msgs, max_tokens=16000)
            rs.append(r)
            got = parse(getattr(r, "text", ""))
            if got:
                break
            msgs = msgs + [{"role": "assistant", "content": getattr(r, "text", "") or "(empty)"},
                           {"role": "user", "content": "That was not one valid JSON object (check string escaping of "
                                                       "the code: newlines as \\n, quotes escaped). Reply again."}]
        return got, rs
    with ThreadPoolExecutor(max_workers=4) as ex:
        outs = list(ex.map(ask, users))
    lib = Library()
    rep = {"proposed": 0, "admitted": 0, "rejected": 0, "dup": 0, "per_theme": [len(g) for g, _ in outs]}
    for got, rs in outs:
        res += rs
        fns = [f for f in got if NAME.match(f["name"])]
        rep["proposed"] += len(fns)
        for f in fns:
            if f["name"] in lib.entries:
                rep["dup"] += 1
                continue
            sig = _sig(f, lib.source())
            if not sig:
                rep["rejected"] += 1
                continue
            name, new = lib.admit({**f, "sig": sig}, origin="generic", step=0)
            rep["admitted" if new else "dup"] += 1
    for n in lib.entries:
        lib.entries[n]["deps"] = lib.deps_of(lib.entries[n]["code"], n)
    Path(a.out).write_text(json.dumps(lib.export(), indent=1))
    rep["stages"] = len(lib.stages())
    rep["usd"] = round(sum(float(getattr(getattr(r, "usage", None), "cost_usd", 0) or 0) for r in res), 4)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
