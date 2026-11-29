import sys, tempfile, os, json, traceback
sys.path.insert(0, 'cam_live/src'); sys.path.insert(0, 'cam_live/tests/runtime')
from cam_live.contracts import WallClock, SimClock, TaskSpec, Limits
from cam_live.runtime.loop import LiveRuntime, RuntimeConfig
from cam_live.runtime.logs import RunReader
from cam_live.runtime import tasks as T
from rt_lab_agent import LabAgent
from cam_live.harness.auth.policy import PolicyService
from cam_live.harness.service import build_environment
from cam_live.runtime.verifier import build_verifier, JsonMetricSource

run_dir = tempfile.mkdtemp(prefix="f_smoke_")
clock = SimClock()
raw = T.load_task_raw('cam_live/tasks/utility_staging.yaml')
json.dump({"utility.distinct_successful_sessions": 0}, open(os.path.join(run_dir, "m.json"), "w"))
raw["success"]["evidence_source"] = "json:" + os.path.join(run_dir, "m.json")
raw["resources"]["staging_site"] = "http://127.0.0.1:1"
raw["limits"]["max_decisions"] = 12
task = T.task_from_dict(raw)
policy = PolicyService(run_dir, clock=clock)
print("register:", policy.register_task(task, "operator"))
env = build_environment(run_dir, policy, provenance="staging", clock=clock, browser=False)
tools = env.discover_tools()
print("tools:", [(t.name, t.modality, t.available) for t in tools])
print("caps features:", env.get_capabilities().get("features"))
verifier = build_verifier(task, os.path.join(run_dir, "verifier"), clock, JsonMetricSource(os.path.join(run_dir, "m.json")), log_path=os.path.join(run_dir, "verifier.jsonl"))
agent = LabAgent(clock, seed=1)
rt = LiveRuntime(agent, env, policy, verifier, task, run_dir, clock, RuntimeConfig(fsync=False))
try:
    print("status:", rt.run(max_iterations=60))
except Exception:
    traceback.print_exc()
r = RunReader(run_dir)
st = r.state()
print("counters:", st.get("counters"), st.get("status"), st.get("status_reason"))
for e in r.records("events.jsonl", types=["action_result"])[:14]:
    d = e["data"]; print("  ", d["operation"], d["kind"], d["status"], d["failure_class"], d["failure_detail"][:90])
print("errors:", st.get("errors"))
print("limits_state task:", json.dumps(policy.limits_state().get("tasks"), default=str)[:400])
print(run_dir)
