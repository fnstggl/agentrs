import json, sys, collections
P = {"peak": {"hit": 0.006, "miss": 0.30, "out": 1.20}, "offpeak": {"hit": 0.003, "miss": 0.15, "out": 0.60}}
def cost(t, p):
    return ((t["input"] - t["cache_input"]) * p["miss"] + t["cache_input"] * p["hit"] + t["output"] * p["out"]) / 1e6
for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    cfg, rows = rows[0]["config"], rows[1:]
    print("==", path, cfg.get("method"))
    for phase in ("serving", "test"):
        rs = [r for r in rows if r["phase"] == phase]
        if not rs: continue
        agg = collections.Counter()
        for r in rs:
            for k, v in r["tokens"].items(): agg[k] += v
            for k, v in (r.get("judge_tokens") or {}).items(): agg["judge_" + k] += v
        n = len(rs)
        tot = {k: agg[k] for k in ("input", "cache_input", "output", "reasoning", "calls")}
        jt = {"input": agg["judge_input"], "cache_input": agg["judge_cache_input"], "output": agg["judge_output"]}
        print(f"  {phase}: n={n} reward_mean={100*sum(r['reward'] for r in rs)/n:.1f} tokens_total={tot} "
              f"judge={jt} | per-episode: input={tot['input']/n:.0f} cached={tot['cache_input']/n:.0f} "
              f"output={tot['output']/n:.0f} calls={tot['calls']/n:.1f} | agent USD peak={cost(tot,P['peak']):.4f} "
              f"offpeak={cost(tot,P['offpeak']):.4f} per-ep peak={cost(tot,P['peak'])/n:.5f} offpeak={cost(tot,P['offpeak'])/n:.5f}"
              f" | judge USD peak={cost(jt,P['peak']):.4f}")
        for r in rs:
            dec = [(s['name'], (s.get('args') or {}).get('reason')) for s in r['trace']
                   if s.get('kind') in ('tool', 'finish') and s['name'] not in ('read_docs',) and not s['name'].startswith('get_') and not s['name'].startswith('find_')]
            print(f"    t={r['timestamp']} {r['task_id']} {r['family']} {r['category']} reward={r['reward']} calls={r['tokens']['calls']} in={r['tokens']['input']} out={r['tokens']['output']} n_retr={r.get('n_retrieved')} {dec}")
