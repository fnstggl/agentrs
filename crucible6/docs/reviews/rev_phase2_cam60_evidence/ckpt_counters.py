"""Read CAM adapter counters from cam60 checkpoints (read-only) and compare with the run record's experience."""
import json, sys, glob, os, hashlib
from crucible6.learners.cam.util import unpack
root = "/workspace/crucible6-runs/exp/phase2/runs"
out = {}
for run in ["cam60-s0", "cam60-s1", "cam60-s2"]:
    recs = [json.loads(l) for l in open(f"{root}/{run}/run_record.jsonl")]
    ck = {r["checkpoint_id"] if "checkpoint_id" in r else None: r for r in recs if r["record_type"] == "checkpoint"}
    for path in sorted(glob.glob(f"{root}/{run}/checkpoints/*.msgpack")):
        b = open(path, "rb").read()
        sha = hashlib.sha256(b).hexdigest()
        t = unpack(b)
        c = dict(t["counters"])
        open_steps = sum(len(x.get("steps", [])) for x in t["open"])
        ready_steps = sum(len(x.get("steps", [])) for x in t["ready"])
        n_trans = int(os.path.basename(path).split("-")[1].split(".")[0])
        # matching checkpoint record by sha
        match = [r for r in recs if r["record_type"] == "checkpoint" and r.get("checkpoint_sha256") == sha]
        exp = None
        if match:
            m = match[0]
            exp = (m.get("experience") or {}).get("run")
        row = dict(n=n_trans, sha_in_record=bool(match), observed=c.get("observed_transitions"),
                   seg_dropped=c.get("segment_dropped_transitions"), updates=c.get("updates"),
                   gradient_updates=c.get("gradient_updates"), replayed=c.get("replayed_transitions"),
                   open_steps=open_steps, ready_steps=ready_steps, epoch_steps=t.get("epoch_steps"),
                   rec_active=(exp or {}).get("agent_environment_transitions"),
                   rec_updates=(exp or {}).get("learner_updates"), rec_grad=(exp or {}).get("gradient_updates"),
                   rec_replayed=(exp or {}).get("replayed_transitions"))
        T = 32
        if row["updates"] is not None:
            row["learned_rows_transitions"] = None
        out.setdefault(run, []).append(row)
        print(run, json.dumps(row), flush=True)
        del t, b
json.dump(out, open(sys.argv[1], "w"), indent=1)
