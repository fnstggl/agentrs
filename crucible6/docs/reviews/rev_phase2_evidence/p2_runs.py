"""WS-REV Phase 2 review: run-record census (start time, source commit, record types, evaluation flags, run_end)."""
import json, glob, os, collections, hashlib
ROOT = "/workspace/crucible6-runs/exp/phase2/runs"
rows = []
for d in sorted(glob.glob(f"{ROOT}/*")):
    run = os.path.basename(d)
    recs = [json.loads(l) for l in open(f"{d}/run_record.jsonl")]
    rs = recs[0]
    types = collections.Counter(r["record_type"] for r in recs)
    ev = [r for r in recs if r["record_type"] == "evaluation"]
    ks = all(r.get("knowledge_state_unchanged") is True for r in ev)
    frozen = all(r.get("frozen") is True for r in ev)
    end = [r for r in recs if r["record_type"] == "run_end"]
    # hash chain check: prev_sha256 of record i == sha256 of line i-1 ?
    lines = open(f"{d}/run_record.jsonl", "rb").read().splitlines()
    chain_ok = True
    for i in range(1, len(lines)):
        prev = json.loads(lines[i])["prev_sha256"]
        if prev != hashlib.sha256(lines[i - 1]).hexdigest():
            chain_ok = False
            break
    resumes = types.get("resume", 0)
    srcs = sorted({r.get("source_commit") for r in recs if r.get("source_commit")})
    lv = rs.get("learner_version") or rs.get("run_config", {}).get("extra", {}).get("learner_version")
    print(f"{run:22s} start {rs['time_utc']} src {rs['source_commit'][:9]} dirty {rs.get('worktree_dirty')} srcs {[s[:9] for s in srcs]} "
          f"evals {len(ev)} ks_unchanged {ks} frozen {frozen} resumes {resumes} end {end[0]['time_utc'] if end else None} chain_ok {chain_ok} "
          f"types {dict(types)}")
    if lv:
        print("     learner_version", json.dumps(lv)[:200])
