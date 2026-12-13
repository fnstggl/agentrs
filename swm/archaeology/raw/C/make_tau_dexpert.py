"""No-LLM stand-in for EE's tau-bench expert collection + proposer.
D_expert: replay ground-truth `actions` of tau-bench retail train tasks (no user simulator),
rendered in the EnvRunResult/traj format that EE's iwm_rollout.py reads.
alternatives: K=5 per obs, tool != expert tool, args borrowed from GT actions of OTHER tasks
(source='gt_borrowed'), else empty args (source='fallback_random'), mirroring EE's fallback.
"""
import json, random, sys, copy, collections
from tau_bench.envs.retail.data import load_data
from tau_bench.envs.retail.tools import ALL_TOOLS
from tau_bench.envs.retail.wiki import WIKI
from tau_bench.envs.retail.tasks_train import TASKS_TRAIN

out_dir = sys.argv[1]; n_tasks = int(sys.argv[2]) if len(sys.argv) > 2 else 40
TOOLS = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
MENU = [n for n in TOOLS if n not in ("think", "transfer_to_human_agents")]
args_pool = collections.defaultdict(list)
for t in TASKS_TRAIN:
    for a in t.actions:
        args_pool[a.name].append(a.kwargs)
rng = random.Random(0)
dx = open(f"{out_dir}/D_expert.jsonl", "w"); alts_f = open(f"{out_dir}/alternatives.jsonl", "w")
n_obs = 0
for tid, t in enumerate(TASKS_TRAIN[:n_tasks]):
    data = load_data()
    traj = [{"role": "system", "content": WIKI}, {"role": "user", "content": t.instruction}]
    for k, a in enumerate(t.actions):
        cid = f"call_{tid}_{k}"
        traj.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "type": "function",
                     "function": {"name": a.name, "arguments": json.dumps(a.kwargs)}}]})
        try: obs = TOOLS[a.name].invoke(data=data, **a.kwargs)
        except Exception as e: obs = f"Error: {e}"
        traj.append({"role": "tool", "tool_call_id": cid, "name": a.name, "content": obs})
    traj.append({"role": "assistant", "content": "Your request has been completed."})
    traj.append({"role": "user", "content": "###STOP###"})
    dx.write(json.dumps({"task_id": tid, "trial": 0, "reward": 1.0, "info": {}, "traj": traj}) + "\n")
    for i, m in enumerate(traj):
        if m["role"] != "assistant": continue
        forb = m["tool_calls"][0]["function"]["name"] if m.get("tool_calls") else None
        cands = [n for n in MENU if n != forb]; rng.shuffle(cands)
        alts = []
        for name in cands[:5]:
            pool = args_pool.get(name)
            if pool: alts.append({"name": name, "arguments": copy.deepcopy(rng.choice(pool)), "source": "gt_borrowed"})
            else: alts.append({"name": name, "arguments": {}, "source": "fallback_random"})
        alts_f.write(json.dumps({"task_id": tid, "trial": 0, "obs_idx": i, "expert_kind": "tool" if forb else "respond",
                                 "forbidden_tool": forb, "alts": alts}) + "\n"); n_obs += 1
print(f"tasks={min(n_tasks, len(TASKS_TRAIN))} of {len(TASKS_TRAIN)} obs={n_obs}")
