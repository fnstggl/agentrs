"""Run ONLY phase 1 (LLM-free env replay) of EE's run_expert_outcomes.py against one local server.
DEEPSEEK_API_KEY is forced to a dummy value so no API call can be billed; summarize() is never called."""
import os, sys, json, time, collections, re
os.environ["DEEPSEEK_API_KEY"] = "dummy-no-calls"
sys.path.insert(0, "/home/user/swm_ext/runs/ee_appworld/scripts")
import run_expert_outcomes as reo
from run_probe_full import classify
from appworld import load_task_ids
from appworld.ground_truth import GroundTruth
port = int(sys.argv[1]); out = open(sys.argv[2], "w"); n_tasks = int(sys.argv[3])
t0 = time.time(); nrec = 0; buckets = collections.Counter(); calls = collections.Counter()
for tid in load_task_ids("train")[:n_tasks]:
    blocks = reo.parse_blocks(GroundTruth.load(tid, mode="full").compiled_solution_code or "")
    outs = reo.replay_trajectory(tid, blocks, port)
    for i, (b, o) in enumerate(zip(blocks, outs)):
        m = re.search(r"apis\.(\w+)\.(\w+)", b); calls[f"{m.group(1)}.{m.group(2)}" if m else "<no api>"] += 1
        bk = classify(o); buckets[bk] += 1
        out.write(json.dumps({"task_id": tid, "step": i, "expert_code": b, "outcome_raw": o, "bucket": bk}) + "\n"); nrec += 1
print(f"records={nrec} wall={time.time()-t0:.1f}s distinct_endpoints_used={len(calls)}")
print("buckets", buckets.most_common())
