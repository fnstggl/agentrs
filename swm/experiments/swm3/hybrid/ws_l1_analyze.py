"""Amendment L1 analysis: library effect under base-form recognition, two experience orders.

Reads container-only logs under /home/user/carc/ws/<run>/ and writes counts only to
results/swm3/hybrid/ws_l1_results.json (no grids, no programs). Decision rules are the ones fixed in PREREG.md
(amendment L1) before the runs.
"""
from __future__ import annotations

import json
from pathlib import Path

WS = Path("/home/user/carc/ws")
RES = Path(__file__).resolve().parents[3] / "results" / "swm3" / "hybrid"

STREAMS = {  # name -> (run dir, design, order)
    "old_main": ("main", "old full", "main"),
    "nolib_main": ("abl_no-library", "no library", "main"),
    "L1_main": ("L1_main", "L1", "main"),
    "old_shuf": ("abl_shuffle-experience", "old full", "shuffled"),
    "nolib_shuf": ("nolib_shuf", "no library", "shuffled"),
    "L1_shuf": ("L1_shuf", "L1", "shuffled"),
}


def rows(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def stream_stats(run: str) -> dict | None:
    p = WS / run / "stream.jsonl"
    if not p.exists():
        return None
    R = rows(p)
    win = [R[i:i + 128] for i in range(0, len(R), 128)]
    return {"n": len(R), "solved": sum(r["solved"] for r in R), "verified": sum(bool(r["in_corpus"]) for r in R),
            "test_correct_selected": sum(bool(r.get("test_correct_selected")) for r in R),
            "verified_by_128": [sum(bool(r["in_corpus"]) for r in w) for w in win],
            "cpu_h": round(sum(r["cpu"] for r in R) / 3600, 3), "lib_size_end": R[-1].get("lib_size") if R else None}


def eval_stats(run: str, E: int, split: str, B: int) -> dict | None:
    p = WS / run / f"eval_E{E}_{split}_B{B}_full.jsonl"
    if not p.exists():
        return None
    R = rows(p)
    return {"n": len(R), "coverage": sum(r["solved"] for r in R), "correct": sum(r["correct_all"] for r in R)}


def main() -> None:
    out = {"streams": {}, "eval": {}, "decisions": {}}
    for k, (run, design, order) in STREAMS.items():
        out["streams"][k] = {"run": run, "design": design, "order": order, **(stream_stats(run) or {"missing": True})}
        for E in (0, 128, 512, 1071):
            for split in ("EVAL_B", "EVAL_C"):
                for B in (5000, 20000):
                    s = eval_stats(run, E, split, B)
                    if s:
                        out["eval"][f"{k}|E{E}|{split}|B{B}"] = s
    st = out["streams"]

    def v(k):
        return st[k].get("verified")
    dec = {}
    if all(v(k) is not None for k in STREAMS):
        safe = v("L1_main") >= v("nolib_main") and v("L1_shuf") >= v("nolib_shuf")
        better5 = v("L1_main") >= 1.05 * v("nolib_main") and v("L1_shuf") >= 1.05 * v("nolib_shuf")

        def ev_sum(k, B):
            xs = [out["eval"].get(f"{k}|E1071|{s}|B{B}") for s in ("EVAL_B", "EVAL_C")]
            return None if None in xs else sum(x["correct"] for x in xs)
        eval_ok = all((ev_sum(f"L1_{o}", B) is not None and ev_sum(f"nolib_{o}", B) is not None
                       and ev_sum(f"L1_{o}", B) >= ev_sum(f"nolib_{o}", B))
                      for o in ("main", "shuf") for B in (5000, 20000))
        dec["library"] = "helpful" if (better5 and eval_ok) else ("safe" if safe else "harmful")
        if safe != (v("L1_main") >= v("nolib_main")) or (v("L1_main") >= v("nolib_main")) != (v("L1_shuf") >= v("nolib_shuf")):
            dec["library_note"] = "mixed across orders"
        dec["fix_improves_old"] = v("L1_main") > v("old_main") and v("L1_shuf") > v("old_shuf")
        dec["eval_sum_E1071"] = {f"{k}|B{B}": ev_sum(k, B) for k in STREAMS for B in (5000, 20000)}
    out["decisions"] = dec
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "ws_l1_results.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for k in STREAMS:
        s = st[k]
        print(f"{k:11s} {s.get('design'):10s} {s.get('order'):8s} solved {s.get('solved')} verified {s.get('verified')} "
              f"test-correct {s.get('test_correct_selected')} lib {s.get('lib_size_end')} by128 {s.get('verified_by_128')}")
    for key in sorted(out["eval"]):
        print(key, out["eval"][key])
    print(json.dumps(dec, indent=1))


if __name__ == "__main__":
    main()
