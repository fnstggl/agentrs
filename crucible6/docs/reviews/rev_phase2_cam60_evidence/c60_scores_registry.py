"""WS-REV3: cam60 verdicts in the committed score files, the registry (independent hash-chain check and outcome
census), the registry CAM-adapter annotation, deleted_smoke_runs.json and pools.json.
Usage: python -I c60_scores_registry.py <phase2 results dir>"""
import hashlib, json, sys
from collections import Counter
from pathlib import Path

R = Path(sys.argv[1])
REG = Path("/workspace/crucible6-runs/exp/phase2/registry")

print("== cam60 score files (feat-d694)")
for b in (100000, 1000000):
    f = R / "scores" / "feat-d694" / f"d3-cam60-{b}.json"
    s = json.loads(f.read_text())
    print(f"-- {f.name} written {s['written_utc']}")
    for row in s["rows"]:
        if row.get("kind") == "capability":
            for lv, v in row["levels"].items():
                print(f"   {lv}: verdict {v.get('verdict')} failed {v.get('failed_checks')} "
                      f"adapter-label ok {row['cam_adapter'].startswith('CAM-baseline, adapter 6.0')}")
            continue
        t = row["reproducibility"]["tests"]
        ev = Path(row["evidence_path"])
        print(f"   D3 {row['mtype']:9s} {row['verdict']} failed {row['failed_checks']} seeds {row['reproducibility']['n_seeds']}"
              f" worlds {row['reproducibility']['n_worlds']} candidate {t['random']['candidate_mean']:.3f} random "
              f"{t['random']['control_mean']:.3f} frozen {t['frozen']['control_mean']:.3f} wait "
              f"{t.get('wait_only', {}).get('control_mean', float('nan')):.3f}; evidence file exists {ev.exists()}; "
              f"label 6.0 {row['cam_adapter'].startswith('CAM-baseline, adapter 6.0')}")


def canon(rec):
    return json.dumps(rec, sort_keys=True, separators=(",", ":")).encode()


print("== registry (read only):", sorted(p.name for p in REG.iterdir()))
lines = (REG / "candidates.jsonl").read_text().splitlines()
recs = [json.loads(x) for x in lines]
prev, ok = "", True
for r in recs:
    ext = r["extension"]
    body = json.loads(json.dumps(r))
    body["extension"].pop("record_sha256")
    if ext["prev_sha256"] != prev or hashlib.sha256(canon(body)).hexdigest() != ext["record_sha256"]:
        ok = False
    prev = ext["record_sha256"]
print(f"   candidates.jsonl: {len(recs)} lines, independent chain check {'OK' if ok else 'BROKEN'}; file sha256 "
      f"{hashlib.sha256((REG / 'candidates.jsonl').read_bytes()).hexdigest()[:16]}")
outs = [r for r in recs if r["extension"]["record_type"] != "candidate"]
cands = [r for r in recs if r["extension"]["record_type"] == "candidate"]
print("   record types:", Counter(r["extension"]["record_type"] for r in recs))
print("   outcomes by level and status:", Counter((r["discovery_level"], r["verification_status"]) for r in outs))
print("   outcomes total", len(outs), "| verified:", sum(r["verification_status"] == "VERIFIED" for r in outs))
c60 = [r for r in outs if "/cam60" in r["learner_id"] or r["learner_id"].split("/")[-1].startswith("cam60")]
print("   cam60 outcomes:", Counter((r["discovery_level"], r["verification_status"]) for r in c60))
lid = Counter(r["learner_id"].split("/")[-1].rsplit("-s", 1)[0] for r in outs)
print("   outcomes per learner group:", dict(lid))

print("== registry_cam_adapter_annotations.json")
a = json.loads((R / "registry_cam_adapter_annotations.json").read_text())
print("   note:", a["note"], "| written", a["written_utc"])
fsha = hashlib.sha256((REG / "candidates.jsonl").read_bytes()).hexdigest()
print(f"   files: {a['files']}; current candidates.jsonl sha256 equal: {a['files']['candidates.jsonl']['sha256'] == fsha};"
      f" lines equal: {a['files']['candidates.jsonl']['lines'] == len(lines)}")
bad = 0
for e in a["records"]:
    r = recs[e["line"] - 1]
    g = r["learner_id"].split("/")[-1]
    g = g.rsplit("-s", 1)[0] if g.rsplit("-s", 1)[-1].isdigit() else g
    want = "6.0" if g == "cam60" else "5.0"
    if (r["extension"]["record_sha256"] != e["record_sha256"] or r["discovery_id"] != e["discovery_id"]
            or e["arm"] != g or f"adapter {want}" not in e["adapter_label"]):
        bad += 1
cam_lines = [i + 1 for i, r in enumerate(recs) if (lambda g: g in ("cam", "cam60"))(
    (lambda x: x.rsplit("-s", 1)[0] if x.rsplit("-s", 1)[-1].isdigit() else x)(r["learner_id"].split("/")[-1]))]
print(f"   {len(a['records'])} annotated records, {bad} mismatches against the registry lines; CAM-group lines in the "
      f"registry {len(cam_lines)}; every CAM line annotated: {sorted(cam_lines) == sorted(e['line'] for e in a['records'])}")
print("   annotated by arm/type:", Counter((e["arm"], e["record_type"]) for e in a["records"]))

print("== deleted_smoke_runs.json")
d = json.loads((R / "deleted_smoke_runs.json").read_text())
print(json.dumps(d, indent=1)[:3000])

print("== pools.json")
p = json.loads((R / "pools.json").read_text())
man = json.loads(Path("/workspace/crucible6-runs/exp/phase2/pools/manifest.json").read_text())
print("   keys:", list(p.keys()))
print("   pools:", len(p["pools"]), sorted(p["pools"]))
print("   disjoint_checks:", json.dumps(p.get("disjoint_checks"), indent=0)[:1500])
print("   disjoint_checked:", p.get("disjoint_checked"))
print("   run-tree manifest equal to committed pools.json:", man == p,
      "| manifest pools", len(man["pools"]), "| manifest has disjoint_checks:", "disjoint_checks" in man)
seen = {}
clash = []
for name, v in p["pools"].items():
    for key in ("seeds", "used_seeds", "requested_seeds"):
        for x in v.get(key, []) or []:
            if x in seen and seen[x] != name:
                clash.append((x, seen[x], name))
            seen.setdefault(x, name)
print("   my own pairwise seed-disjointness over the committed pools.json:", "no clash" if not clash else clash[:5],
      "| seeds checked", len(seen), "| per-pool seed keys", sorted({k for v in p['pools'].values() for k in v if 'seed' in k}))
