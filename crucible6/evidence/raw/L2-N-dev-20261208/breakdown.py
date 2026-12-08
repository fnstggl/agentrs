"""Discriminating fractions and per-entry diagnostics by (source, kind, near, primed) and plan, from records.json
(development data only)."""
import collections, json, sys


def main():
    d = sys.argv[1]
    R = json.load(open(f"{d}/records.json"))
    out = {"note": "DEVELOPMENT DATA ONLY (WS-N L2 evaluator build)", "by_fork_class": {}, "by_plan": {},
           "by_world": {}}
    groups = collections.defaultdict(list)
    for r in R:
        groups[("by_fork_class", f"{r['source']}/{r['kind']}/{'near' if r['near'] else 'far'}/"
                                 f"{'primed' if r['primed'] else 'unprimed'}")].append(r)
        groups[("by_plan", r["plan"])].append(r)
        groups[("by_world", r["world"])].append(r)
    for (sec, k), rs in sorted(groups.items()):
        nd = sum(r["discriminating"] for r in rs)
        e = {"n": len(rs), "discriminating": nd, "fraction": round(nd / len(rs), 4)}
        if sec != "by_plan":
            dl = [r for r in rs if r["discriminating"]]
            for n in (dl[0]["ll"] if dl else {}):
                e[f"P_disc[{n}]"] = round(sum(r["ll"][n] for r in dl) / len(dl), 4)
        out[sec][k] = e
    json.dump(out, open(f"{d}/breakdown.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
