"""Step 6: policy change between windows, found mechanically.

Data: the one recorded run with window-1 serving records of an allowed scenario (banking_l2, `p3x_slb_gen_banking_l2_m1`,
DeepSeek-flash executor, arms R2B and R2BS; snapshots kept on the host). The two arms served the same requests, so
their graded decisions are pooled per request.

  build     (host)  suites  gen_w0 / gen_w1 / gen_w01 (both windows, no time given to the program)
  analyze   (VM)    with P0 = a program synthesised on gen_w0 and P1 = one synthesised on gen_w1:
                    * P0 on the window-1 cases (how much of the old policy the new experience refutes),
                    * the synthesis result on gen_w01 (does ONE time-blind program fit both windows),
                    * the split scan: for every stream position tau, failures of "P0 before tau, P1 from tau on";
                      the minimiser is the change point the suite itself implies.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.synth import data as D  # noqa: E402
from swm2.synth import suite as S  # noqa: E402

RES = HERE.parents[3] / "results/swm3/slb/p3x_slb_gen_banking_l2_m1"
SPILL = Path("/Users/beckettzahedi/Projects/_swm_gen_spill/p3x_slb_gen_banking_l2_m1")
BASE = HERE.parents[4] / "_synth"
ARMS = ("R2B", "R2BS")


def episodes(window: int) -> list[dict]:
    out = []
    for arm in ARMS:
        rows = {r["ref"]: r for r in map(json.loads, open(RES / f"serving_{arm}_r1.jsonl"))}
        for f in sorted(glob.glob(str(SPILL / f"{arm}_r1" / "w1" / "episodes" / "ep*.json"))):
            x = json.loads(Path(f).read_text())
            row = rows.get(x.get("ref"))
            if row is None or int(row["window"]) != window:
                continue
            c = D._case(D.record(x), ref=x["ref"], cat=row.get("category"))
            c["score"] = float(c["score"]) * (100.0 if float(c["score"]) <= 1.0 else 1.0)
            out.append(c)
    return sorted(out, key=lambda c: c["t"])


def docs_of(eps: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for e in eps:
        for tool, args, obs in e["docs"]:
            if tool == "read_docs":
                seen.setdefault(json.dumps(args, sort_keys=True), {"args": args, "text": obs})
    return [seen[k] for k in sorted(seen)]


def build() -> None:
    e0, e1 = episodes(0), episodes(1)
    out = BASE / "suites6"
    out.mkdir(parents=True, exist_ok=True)
    for name, eps in (("gen_w0", e0), ("gen_w1", e1), ("gen_w01", e0 + e1)):
        cases = S.build(eps)
        obj = {"scenario": "banking_l2", "stream": name, "docs": docs_of(e0 + e1), "cases": cases, "test_own": [],
               "test_oracle": [], "live_test": {}}
        (out / f"banking_l2__{name}.json").write_text(json.dumps(obj))
        print(name, "episodes", len(eps), "cases", len(cases), "with a 100:", sum(1 for c in cases if c["ok"]),
              "hidden", sum(1 for c in cases if c["meta"]["cat"] == "hidden"), "t range",
              min(c["meta"]["t"] for c in cases), max(c["meta"]["t"] for c in cases))
    d0, d1 = docs_of(e0), docs_of(e1)
    print("documents read: window 0", len(d0), "window 1", len(d1), "| same text:",
          {json.dumps(d["args"]): d["text"] == next((x["text"] for x in d0 if x["args"] == d["args"]), None)
           for d in d1})


def analyze() -> None:
    from swm2.synth import execbox, loop
    progs = BASE / "programs6"
    su = {n: json.loads((BASE / "suites6" / f"banking_l2__{n}.json").read_text()) for n in ("gen_w0", "gen_w1", "gen_w01")}
    res: dict = {}
    for model in ("haiku", "opus"):
        def load(n: str):
            fs = sorted(glob.glob(str(progs / f"banking_l2__{n}__{model}__s*.json")))
            ps = [json.loads(Path(f).read_text()) for f in fs]
            ps = [p for p in ps if p.get("program")]
            return min(ps, key=lambda p: len(p.get("residual") or [])) if ps else None
        p0, p1, p01 = load("gen_w0"), load("gen_w1"), load("gen_w01")
        if not (p0 and p1):
            continue
        both = sorted(su["gen_w01"]["cases"], key=lambda c: c["meta"]["t"])

        def fails(p):
            return [e["verdict"] not in ("ok", "open") for e in loop.evaluate(p["program"], both, execbox.run_program)]
        f0, f1 = fails(p0), fails(p1)
        ts = [c["meta"]["t"] for c in both]
        n0 = sum(1 for t in ts if t <= 100)
        scan = [sum(f0[:k]) + sum(f1[k:]) for k in range(len(both) + 1)]
        best = min(scan)
        arg = [k for k, v in enumerate(scan) if v == best]
        r = {"model": model, "cases": len(both), "window0_cases": n0,
             "P0": {"residual_on_w0": len(p0.get("residual") or []), "iters": len(p0["iters"]),
                    "fails_on_w0": sum(f0[:n0]), "fails_on_w1": sum(f0[n0:]),
                    "fails_on_w1_hidden": sum(1 for c, f in zip(both[n0:], f0[n0:]) if f and c["meta"]["cat"] == "hidden"),
                    "fails_on_w1_fs": sum(1 for c, f in zip(both[n0:], f0[n0:]) if f and c["meta"]["cat"] != "hidden")},
             "P1": {"residual_on_w1": len(p1.get("residual") or []), "iters": len(p1["iters"]),
                    "fails_on_w1": sum(f1[n0:]), "fails_on_w0": sum(f1[:n0])},
             "combined_time_blind": None if not p01 else {"stop": p01["stop"], "iters": len(p01["iters"]),
                                                          "residual": len(p01.get("residual") or []),
                                                          "fail_history": [i.get("fail") for i in p01["iters"]]},
             "split_scan": {"no_split_P0_only": scan[-1], "no_split_P1_only": scan[0], "min_failures": best,
                            "argmin_positions": [arg[0], arg[-1]], "argmin_t": [ts[arg[0]] if arg[0] < len(ts) else None,
                                                                              ts[arg[-1] - 1] if arg[-1] else None],
                            "at_window_boundary": scan[n0]}}
        res[model] = r
        print(json.dumps(r, indent=1))
    (BASE / "eval").mkdir(exist_ok=True)
    (BASE / "eval" / "step6.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    build() if sys.argv[1:] == ["build"] else analyze()
