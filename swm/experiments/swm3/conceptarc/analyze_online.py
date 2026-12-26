"""Amendment 13 analysis (counts only): online stream vs memoryless reference."""
import json, random, collections
D = '/home/user/carc/ca100/'
E = [json.loads(l) for l in open(D + 'pe_online.jsonl')]
E.sort(key=lambda r: r['pos'])
F = {r['tid']: r for r in map(json.loads, open(D + 'stream_ref_fresh.jsonl'))}
acc = lambda r: sum(r['right']) / 10
def boot_mean(xs, n=4000):
    rng = random.Random(0); ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(sum(xs) / len(xs), 5), round(ms[int(.025 * n)], 5), round(ms[int(.975 * n)], 5)]
def boot_diff(a, b, n=4000):
    rng = random.Random(1); ds = sorted(sum(rng.choice(a) for _ in a) / len(a) - sum(rng.choice(b) for _ in b) / len(b) for _ in range(n))
    return [round(sum(a) / len(a) - sum(b) / len(b), 5), round(ds[int(.025 * n)], 5), round(ds[int(.975 * n)], 5)]
fu, fa = [r['usd'] for r in F.values()], [acc(r) for r in F.values()]
out = {"memoryless_ref": {"n": len(F), "usd": boot_mean(fu), "acc": boot_mean(fa)}, "blocks": []}
for s in range(0, 150, 25):
    blk = E[s:s + 25]
    out["blocks"].append({"tasks": f"{s}-{s + 24}", "usd": round(sum(r['usd'] for r in blk) / len(blk), 5),
                          "acc": round(sum(acc(r) for r in blk) / len(blk), 3),
                          "cheap_share": round(sum(r['path'] != 'full' for r in blk) / len(blk), 3),
                          "calls": round(sum(r['calls'] for r in blk) / len(blk), 2), "lib_size": blk[0]['lib_size_before']})
first, last = E[:50], E[-50:]
out["N1_last50_vs_memoryless"] = {"usd_diff": boot_diff([r['usd'] for r in last], fu), "acc_diff": boot_diff([acc(r) for r in last], fa)}
out["first50_vs_memoryless"] = {"usd_diff": boot_diff([r['usd'] for r in first], fu), "acc_diff": boot_diff([acc(r) for r in first], fa)}
out["N2_cheap_share"] = {"first50": round(sum(r['path'] != 'full' for r in first) / 50, 3), "last50": round(sum(r['path'] != 'full' for r in last) / 50, 3)}
paired = [t for t in F if t in {r['tid'] for r in E}]
Em = {r['tid']: r for r in E}
out["paired_all_ref_tasks"] = {"n": len(paired), "usd_engine": round(sum(Em[t]['usd'] for t in paired) / len(paired), 5),
                               "usd_memoryless": round(sum(F[t]['usd'] for t in paired) / len(paired), 5),
                               "acc_engine": round(sum(acc(Em[t]) for t in paired) / len(paired), 3),
                               "acc_memoryless": round(sum(acc(F[t]) for t in paired) / len(paired), 3)}
cheap = [r for r in E if r['path'] != 'full']; full = [r for r in E if r['path'] == 'full']
out["by_path"] = {"cheap": {"n": len(cheap), "usd": round(sum(r['usd'] for r in cheap) / max(1, len(cheap)), 5), "acc": round(sum(acc(r) for r in cheap) / max(1, len(cheap)), 3),
                            "paths": dict(collections.Counter(r['path'] for r in cheap))},
                  "full": {"n": len(full), "usd": round(sum(r['usd'] for r in full) / len(full), 5), "acc": round(sum(acc(r) for r in full) / len(full), 3)}}
lib = json.load(open(D + 'lib_pe_online.json'))['library']['entries']
rel = lambda e: e['stats'].get('gen_n', 0) >= 3 and (e['stats']['gen_ok'] + 1) / (e['stats']['gen_n'] + 2) >= 0.7
out["library_end"] = {"parts": sum(e['kind'] in ('predicate', 'action') for e in lib), "reliable": sum(rel(e) for e in lib if e['kind'] in ('predicate', 'action'))}
json.dump(out, open('/home/user/agentrs/swm/results/swm3/conceptarc/ca100_online.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
