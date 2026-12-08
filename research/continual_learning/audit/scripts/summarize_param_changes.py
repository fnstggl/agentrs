#!/usr/bin/env python3
"""Print the tables of audit/CAM_LIVE_AUDIT.md sections 2 and 10 from cam_live_param_changes.json and
cam_live_plasticity.json (no heavy computation; stdlib only).

  python3 audit/scripts/summarize_param_changes.py audit/cam_live_param_changes.json audit/cam_live_plasticity.json
"""
import json
import math
import sys


def f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}g}" if isinstance(x, float) else str(x))


def main() -> None:
    pc = json.load(open(sys.argv[1]))
    pl = json.load(open(sys.argv[2]))
    G = ("experiential", "heads", "reward", "semantic_adapters")
    print("## lineage links (init of run k+1 == last checkpoint of run k)")
    print(all(l["init_hashes_equal_source"] for l in pc["links"] if l["init_hashes_equal_source"] is not None),
          sum(1 for l in pc["links"]), "links")
    print("\n## within-run init -> last (relative change per group; frequent updates by counter)")
    print("| run | model_version A->B | n_freq | " + " | ".join(G) + " | exp rel per 100 freq |")
    rss = {g: 0.0 for g in G}
    for c in pc["comparisons"]:
        if c["kind"] != "within_run_init_to_last":
            continue
        gs = c["groups"]
        for g in G:
            rss[g] += (gs.get(g, {}).get("rel") or 0.0) ** 2
        print(f"| {c['label']} | {c['A']['model_version']}->{c['B']['model_version']} | {c['frequent_updates_between_counter']} | "
              + " | ".join(f(gs.get(g, {}).get("rel")) for g in G)
              + f" | {f(gs.get('experiential', {}).get('rel_per_100_frequent'))} |")
    print("root-sum-square of within-run rel changes:", {g: f(math.sqrt(v)) for g, v in rss.items()})
    print("\n## cumulative / promoted comparisons")
    for c in pc["comparisons"]:
        if c["kind"].startswith(("cumulative", "consecutive_promoted", "init_to_first", "first_promoted")):
            gs = c["groups"]
            print(f"| {c['kind']} | {c['label']} | {c['A']['model_version']}->{c['B']['model_version']} | "
                  + " | ".join(f(gs.get(g, {}).get("rel")) for g in G) + " |")
    for lab in ("run1init->run22last", "run18init->run22last"):
        c = next((c for c in pc["comparisons"] if c["label"] == lab), None)
        if not c:
            continue
        print(f"\n## modules ranked by relative change, {lab}")
        mods = sorted(((m, v) for m, v in c["modules"].items() if v.get("rel") is not None), key=lambda x: -x[1]["rel"])
        for m, v in mods[:25]:
            print(f"| {m} | {v['group']} | {f(v['rel'])} | {f(v['delta'])} | {f(v['norm_A'])} | {v['changed']}/{v['n']} |")
        zero = [m for m, v in c["modules"].items() if v["delta"] == 0]
        print("modules with exactly zero change:", zero)
        if c.get("tensors"):
            t = sorted(((k, v) for k, v in c["tensors"].items() if v.get("rel") is not None), key=lambda x: -x[1]["rel"])
            print("top tensors:", [(k, f(v["rel"])) for k, v in t[:12]])
            print("zero-change tensors:", sum(1 for v in c["tensors"].values() if v["abs"] == 0), "of", len(c["tensors"]))
    print("\n## plasticity along the lineage")
    print("| point | mv | |exp| | |heads| | erank_frac core | stable rank core | erank_frac all | max swiglu dead | rmsnorm mean | lora |BA| | rho |")
    for p in pl["points"]:
        s = p["summary"]
        rho = p.get("persist_rho")
        print(f"| {p['point'][-28:]} | {p['model_version']} | {f(p['group_norm'].get('experiential'), 6)} | "
              f"{f(p['group_norm'].get('heads'), 5)} | {f(s['mean_erank_frac_core_blocks'], 5)} | "
              f"{f(s['mean_stable_rank_core_blocks'], 4)} | {f(s['mean_erank_frac_all'], 5)} | {f(s['max_swiglu_dead_frac'])} | "
              f"{f(s['rmsnorm_mean_of_means'], 4)} | {f(p.get('lora_delta_fro_total'), 4)} | "
              f"{'-' if rho is None else f(sum(rho) / len(rho), 4)} |")
    first, last = pl["points"][0], pl["points"][-1]
    ch = []
    for k, v in last["matrices"].items():
        a = first["matrices"].get(k)
        if a and a.get("erank") and v.get("erank"):
            ch.append((k, v["erank"] / a["erank"] - 1.0, v["stable_rank"] / a["stable_rank"] - 1.0))
    ch.sort(key=lambda x: x[1])
    print("\nlargest effective-rank decreases first->last point:", [(k, f(a), f(b)) for k, a, b in ch[:8]])
    print("largest effective-rank increases:", [(k, f(a), f(b)) for k, a, b in ch[-5:]])


if __name__ == "__main__":
    main()
