"""FAST LIVE CHECK, report (host; reads rows, traces and the offline study's eval detail; runs no program).
Per stream: graded Hidden / FS, the offline prediction (plurality of the five programs on the recorded facts, judged
by the oracle), decisions by source; and every test task the offline oracle counted right that the environment
graded below 100, with what differed (decision taken live vs offline, lookups live vs recorded)."""
import collections, glob, gzip, json, sys
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm2.synth import data as D, suite as S  # noqa: E402
ROOT = HERE.parents[4]
RULES = {"banking_l2": [71.4, 42.9, 74.3], "retail_l1": [70.0, 100.0, 85.0]}


def pct(xs):
    return round(100 * sum(xs) / len(xs), 1) if xs else None


detail = json.loads((ROOT / "_synth/eval/eval_detail.json").read_text())
out = {}
for sc in ("banking_l2", "retail_l1"):
    d = HERE.parents[3] / "results/swm3/slb" / f"p3x_slb_synth_fast_{sc}_w0"
    rows = {}
    for f in glob.glob(str(d / "rows_shard*.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("status") == "ok":
                rows[(r["rep"], r["ref"])] = r
    for rep in (1, 2, 3):
        keys = [f"{sc}__fix6_{sc}_w0_r{rep}__haiku__s{s}" for s in range(5)]
        keys = [k for k in keys if k in detail]
        off = {}
        for i, x in enumerate(detail[keys[0]]):
            outs = [detail[k][i]["own"] for k in keys]
            top, c = collections.Counter(outs).most_common(1)[0]
            off[x["ref"]] = {"dec": top, "unanimous": c == len(keys), "right": top in x["oracle_ok"],
                             "ok": x["oracle_ok"], "cat": x["cat"], "n_lk": x["n_lookups_own"]}
        rs = [r for (rp, _), r in rows.items() if rp == rep]
        if not rs:
            continue
        hid = [r["score"] for r in rs if r["category"] == "hidden"]
        fs = [r["score"] for r in rs if r["category"] != "hidden"]
        oh = [off[r["ref"]]["right"] for r in rs if r["category"] == "hidden" and r["ref"] in off]
        of = [off[r["ref"]]["right"] for r in rs if r["category"] != "hidden" and r["ref"] in off]
        src = collections.defaultdict(list)
        for r in rs:
            s = r.get("synth") or {}
            src[f"{s.get('source')}/{s.get('final')}|{'H' if r['category'] == 'hidden' else 'FS'}"].append(r["score"])
        gaps = []
        for r in rs:
            o = off.get(r["ref"])
            if not o or not o["right"] or r["score"] >= 1:
                continue
            tr = json.load(gzip.open(d / "traces" / "R3Pb" / f"r{rep}_{r['ref']}.json.gz"))["trace"]
            c = D._case(D.record(tr))  # noqa: SLF001
            live = S.canon(c["calls_full"])
            s = r.get("synth") or {}
            gaps.append({"ref": r["ref"], "cat": r["category"], "score": r["score"], "source": s.get("source"),
                         "final": s.get("final"), "agreement": s.get("agreement"), "exec_error": s.get("exec_error"),
                         "live_decision_is_offline_decision": live == o["dec"], "live_decision_in_oracle": live in o["ok"],
                         "lookups_live": len(c["reads"]), "lookups_recorded": o["n_lk"], "sys_lookups": s.get("sys_lookups"),
                         "live": live, "offline": o["dec"], "finished": r.get("finished"), "stopped": r.get("stopped")})
        res = {"n": len(rs), "hidden": pct(hid), "n_hidden": len(hid), "fs": pct(fs), "n_fs": len(fs),
               "offline_hidden": pct(oh), "offline_fs": pct(of), "rules_live_hidden": RULES[sc][rep - 1],
               "by_source": {k: [len(v), pct(v)] for k, v in sorted(src.items())}, "gaps": gaps,
               "oracle_wrong_env_right": sum(1 for r in rs if r["ref"] in off and not off[r["ref"]]["right"] and r["score"] >= 1),
               "cost": round(sum(u.get("cost_usd", 0) for r in rs for u in (r.get("usage") or {}).values()), 3)}
        out[f"{sc}/r{rep}"] = res
        print(f"{sc} r{rep}: n {res['n']} graded Hidden {res['hidden']} ({len(hid)}) FS {res['fs']} ({len(fs)}) | offline "
              f"prediction {res['offline_hidden']} / {res['offline_fs']} | rule system live Hidden {res['rules_live_hidden']} | cost {res['cost']}")
        print("   by source/final [n, score]:", json.dumps(res["by_source"]))
        print(f"   oracle right & env < 100: {len(gaps)}; oracle wrong & env 100: {res['oracle_wrong_env_right']}")
        for g in gaps:
            print("   GAP", json.dumps(g)[:700])
(HERE.parents[3] / "results/swm3/synth/fast_check.json").write_text(json.dumps(out, indent=1))
