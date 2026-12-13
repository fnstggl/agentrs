"""Offline (no-API) exercise of ACuRL's curriculum loop data path:
 iter0 generation -> synthetic rollout results -> calculate_performance -> iter1 generation.
The OpenAI call is stubbed; we capture the prompts. Run from the ACuRL repo root (it reads ./data/tasks/examples)."""
import sys, os, json, uuid, types, random
from pathlib import Path
from PIL import Image
sys.path.insert(0, ".")
from curriculum_task_generation import curriculum_task_generator as ctg
from curriculum_task_generation import calculate_performance as cp
W = Path(sys.argv[1]); W.mkdir(parents=True, exist_ok=True); SW = "libreoffice_impress"
def png(p): p.parent.mkdir(parents=True, exist_ok=True); Image.new("RGB", (64, 36), (200, 200, 200)).save(p)
# 1) fake environment-exploration trajectory in ACuRL's save_result layout
exp = W / "trajectory/exp/test" / f"{SW}.environment_exploration/training_step_0" / str(uuid.uuid4())
for i in range(4): png(exp / ("0.png" if i == 0 else f"step{i}.png"))
(exp / f"{exp.name}.json").write_text(json.dumps({"task_name": f"{SW}.environment_exploration", "raw_actions":
    ["Thought: open Format menu\nAction: click(start_box='(120,15)')", "Action: click(start_box='(300,200)')", "Action: type(content='Hello')"]}))
# 2) fake context-review dirs for the 8 shipped Impress contexts
ctx_root = W / "trajectory/ctx/test"
for c in json.load(open(f"data/tasks/task_index/{SW}.context_review.json"))["tasks"]:
    d = ctx_root / c / "training_step_0" / str(uuid.uuid4())
    for i in range(3): png(d / f"step{i}.png")
prompts = []
def stub(self, content):
    txt = "\n".join(x["text"] for x in content if x["type"] == "text"); n_img = sum(x["type"] == "image_url" for x in content)
    prompts.append({"iter": "1+" if "Feedback on Previous Tasks" in txt else "0", "n_images": n_img, "chars": len(txt), "text": txt})
    n = self.easy_tasks + self.medium_tasks + self.hard_tasks
    if "Feedback on Previous Tasks" in txt:
        return json.dumps({"tasks": [{"task_id": f"task_{k+1}", "original_task_description": "orig (Average SR: 50%)",
                                      "reasoning": "stub", "new_task_description": f"stub harder task {k}"} for k in range(n)]})
    return json.dumps({"tasks": [{"task_id": f"task_{k+1}", "task_description": f"stub atomic task {k}"} for k in range(n)]})
ctg.SpecificTaskGenerator._call_openai_api = stub
def run(it, fb=None):
    a = types.SimpleNamespace(context_review_dir=str(ctx_root), output_dir=str(W / f"gen/iter_{it}"), index_dir=str(W / f"index/iter_{it}"),
        model="stub-model", enable_diversity=True, existing_tasks_dir=str(W / f"gen/iter_{max(it-1,0)}"), software=SW,
        environment_exploration_dir=str(exp.parent), feedback_file=fb, iteration=it)
    g = ctg.SpecificTaskGenerator("sk-dummy", "stub-model", True, SW, 2, 1, 1)
    ctg.process_all_tasks(g, a, SW)
    return a
a0 = run(0)
pool = W / "index/iter_0" / f"{SW}.generated_task_stub-model.json"
# 3) synthetic capability-evaluation results (m=4 rollouts per task) in ACuRL's layout
rng = random.Random(0); res = W / "results_iter0"
for tid in json.load(open(pool))["tasks"]:
    for r in range(4):
        rid = str(uuid.uuid4()); d = res / tid / "training_step_0" / rid; d.mkdir(parents=True)
        (d / f"{rid}.json").write_text(json.dumps({"task_goal": f"goal of {tid}", "cuajudge_success_rate": float(rng.random() < 0.5)}))
perf = cp.write_detailed_json(tasks=cp.load_task_pool(str(pool)), task_scores=cp.load_rollout_scores(str(res))[0],
                              task_goals=cp.load_rollout_scores(str(res))[1], output_file=str(W / "index/iter_0/performance_detailed.json"))
run(1, perf)
json.dump(prompts, open(W / "captured_prompts.json", "w"), indent=1)
print("prompts:", [(p["iter"], p["n_images"], p["chars"]) for p in prompts][:3], "... total", len(prompts))
print("iter0 tasks:", len(list((W / "gen/iter_0").glob("*.json"))), "iter1 tasks:", len(list((W / "gen/iter_1").glob("*.json"))))
