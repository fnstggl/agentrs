"""Compositional candidate on CGW: (1) build a primitive library from a stream's final state (Haiku, guarded);
(2) OFFLINE evaluation (no model call): on every test family of the world, composition search over the library with
the family's first n examples, checked on the test input; libraries: matched (same set), unmatched (other set), none.

    compose_eval.py build --name L --state /home/user/carc/cgw/<stream>/final-state.json
    compose_eval.py eval --design W --lib1 <S1 lib.json> --lib2 <S2 lib.json> --n 2 --out results/swm3/cgw/compose_wW.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "review"))
sys.path.insert(0, str(HERE.parent / "transfer"))
import common  # noqa: E402

from design_v2 import design_checked as design  # noqa: E402
from swm2.gml import compose  # noqa: E402
from worlds import instance  # noqa: E402

OUT = Path("/home/user/carc/cgw")


def cmd_build(a) -> None:
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat("claude-haiku-5-5", run_id=f"p3x_cgw_lib_{a.name}", run_cap_usd=1.0, timeout_s=900.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, OUT / f"lib_{a.name}.calls.jsonl", group="p3x_cgw", group_cap=30.0)

    def factory():
        return lambda msgs: llm.chat(msgs, purpose="cgw_lib", max_tokens=12000).text or ""
    state = json.loads(Path(a.state).read_text())["stores"]
    t0 = time.time()
    lib, rep = compose.build_library(state, factory)
    (OUT / f"lib_{a.name}.json").write_text(json.dumps(lib, indent=1))
    rep["wall_s"] = round(time.time() - t0)
    d = common.TRACK / "results" / "swm3" / "cgw"
    (d / f"lib_{a.name}.report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def cmd_eval(a) -> None:
    D = design(a.design)
    libs = {"L1": json.loads(Path(a.lib1).read_text()), "L2": json.loads(Path(a.lib2).read_text()), "none": {"ops": []}}
    jobs = []
    for s, fams in D.items():
        for f in fams:
            if f.kind not in ("comp", "param"):
                continue
            seed = 1000
            tin, tout = instance(f, 10_000 + seed)
            demos = [list(instance(f, 20_000 + seed * 100 + k)) for k in range(a.n)]
            for lab in ("L1", "L2", "none"):
                jobs.append((f, s, lab, demos, tin, tout))

    def one(j):
        f, s, lab, demos, tin, tout = j
        t0 = time.time()
        g, e = compose.search(libs[lab], demos, tin, beam=a.beam, depth=a.depth)
        matched = (lab == "L1" and s == "S1") or (lab == "L2" and s == "S2")
        return {"fid": f.fid, "set": s, "kind": f.kind, "lib": lab, "matched": matched if lab != "none" else None,
                "found": g is not None, "correct": g == tout, "err": (e or "")[:80], "secs": round(time.time() - t0, 1)}
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows = list(ex.map(one, jobs))
    out = {"design": a.design, "n_examples": a.n, "beam": a.beam, "depth": a.depth,
           "library_ops": {k: len(v["ops"]) for k, v in libs.items()}}
    for cond, sel in (("matched", lambda r: r["matched"] is True), ("unmatched", lambda r: r["matched"] is False),
                      ("none", lambda r: r["lib"] == "none")):
        for kind in ("comp", "param", "all"):
            v = [r for r in rows if sel(r) and (kind == "all" or r["kind"] == kind)]
            out[f"{cond}/{kind}"] = {"n": len(v), "found": sum(r["found"] for r in v), "correct": sum(r["correct"] for r in v)}
    out["rows"] = [{k: r[k] for k in ("fid", "set", "kind", "lib", "found", "correct", "secs")} for r in rows]
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--name", required=True)
    b.add_argument("--state", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--design", type=int, required=True)
    e.add_argument("--lib1", required=True)
    e.add_argument("--lib2", required=True)
    e.add_argument("--n", type=int, default=2)
    e.add_argument("--beam", type=int, default=60)
    e.add_argument("--depth", type=int, default=3)
    e.add_argument("--out", required=True)
    a = p.parse_args()
    {"build": cmd_build, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
