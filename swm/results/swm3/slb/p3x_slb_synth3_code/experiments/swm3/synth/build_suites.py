"""Recorded streams -> suite files (kept OUT of the repository: they hold request texts).

  <out>/<scenario>__<stream>.json   one stream: its window-0 serving suite, the documents its agent read, its own
                                    test episodes (the per-stream proxy) and the cross-stream test ORACLE
  <out>/<scenario>__pooled.json     the serving episodes of all recorded streams of the scenario as one suite

The oracle of a test request unites the graded decisions (and the lookups) of every recorded stream on that request:
the frozen window-0 test set is the same in every stream, so a decision that scored 100 in ANY stream is known to be
right for it. It is used for scoring only, never shown to a proposer.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.synth import data as D  # noqa: E402
from swm2.synth import suite as S  # noqa: E402

RESULTS = HERE.parents[3] / "results/swm3/slb"
RUNS = Path("/Users/beckettzahedi/Projects/agentrs-swm3-slbfix/_runs")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[4] / "_synth" / "suites"


def docs_of(eps: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for e in eps:
        for tool, args, obs in e["docs"]:
            if tool == "read_docs":
                seen.setdefault(json.dumps(args, sort_keys=True), {"args": args, "text": obs})
    return [seen[k] for k in sorted(seen)]


def extra_test(sc: str) -> list[dict]:
    """Window-0 test episodes of the scenario recorded by OTHER runs (any arm, any executor): more graded decisions
    on the same frozen test requests. Scoring only."""
    import glob
    import gzip
    out = []
    for d in sorted(RESULTS.glob("p3x_slb_*")):
        try:
            if json.loads((d / "plan.json").read_text()).get("scenario") != sc:
                continue
        except (OSError, ValueError):
            continue
        if d.name.startswith(("p3x_slb_fix5", "p3x_slb_fix6")):
            continue
        for f in sorted(glob.glob(str(d / "rows*.jsonl"))):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("phase") != "test" or int(r.get("window") or 0) != 0 or r.get("status") != "ok":
                    continue
                t = d / "traces" / str(r.get("arm")) / f"r{r.get('rep')}_{r.get('ref')}.json.gz"
                if not t.exists():
                    continue
                rec = D.record(json.load(gzip.open(t))["trace"])
                rec["score"] = float(r["score"]) * (100.0 if float(r["score"]) <= 1.0 else 1.0)
                out.append(D._case(rec, ref=r["ref"], cat=r.get("category")))
    return out


ONLY = set(sys.argv[2:])
EXTRA_ORACLE = ("banking_l1",)      # scenarios with a single fix5/fix6 stream: the oracle needs the other runs


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    streams = [D.load_stream(s) for s in D.discover(RESULTS, RUNS)]
    by_sc = collections.defaultdict(list)
    for st in streams:
        by_sc[st["scenario"]].append(st)
    for sc, sts in by_sc.items():
        if ONLY and sc not in ONLY:
            continue
        own_texts = {e["text_full"] for st in sts for e in st["test"]}
        extra = [e for e in extra_test(sc) if e["text_full"] in own_texts] if sc in EXTRA_ORACLE else []
        oracle = S.build([e for st in sts for e in st["test"]] + extra)
        print(sc, "oracle: test requests", len(oracle), "with a known full-score decision",
              sum(1 for c in oracle if c["ok"]), "| extra episodes from other runs", len(extra))
        pooled_eps = [e for st in sts for e in st["serving"]]
        docs_all = docs_of(pooled_eps)
        for st in sts:
            if not st["serving"]:
                continue
            name = st["name"].replace("/", "_")
            live = {e["text_full"]: {"score": e["score"], "decision": S.canon(e["calls_full"])} for e in st["test"]}
            obj = {"scenario": sc, "stream": st["name"], "docs": docs_of(st["serving"]),
                   "cases": S.build(st["serving"]), "test_own": S.build(st["test"]), "test_oracle": oracle,
                   "live_test": live}
            (OUT / f"{sc}__{name}.json").write_text(json.dumps(obj))
            print(sc, st["name"], "serving cases", len(obj["cases"]), "with a 100:",
                  sum(1 for c in obj["cases"] if c["ok"]), "| test", len(obj["test_own"]), "| chars",
                  len(json.dumps([S.shown(c) for c in obj["cases"]], separators=(",", ":"))))
        if len(sts) > 1:
            obj = {"scenario": sc, "stream": "pooled", "docs": docs_all, "cases": S.build(pooled_eps),
                   "test_own": oracle, "test_oracle": oracle, "live_test": {}}
            (OUT / f"{sc}__pooled.json").write_text(json.dumps(obj))
            print(sc, "pooled: serving cases", len(obj["cases"]), "with a 100:", sum(1 for c in obj["cases"] if c["ok"]),
                  "| oracle test cases", len(oracle), "with a 100:", sum(1 for c in oracle if c["ok"]), "| chars",
                  len(json.dumps([S.shown(c) for c in obj["cases"]], separators=(",", ":"))))


if __name__ == "__main__":
    main()
