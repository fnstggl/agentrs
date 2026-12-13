"""No-LLM smoke of ServeLearnBench dev scenarios: reset/step/verify, determinism, GT-recipe length stats.
Prints only aggregate counts; never prints task text, GT actions or answers. Dev scenarios only."""
import sys, time, statistics, collections, hashlib, json
from servelearnbench import scenarios
from servelearnbench.agent import new_env
from servelearnbench.engine.types import Action
DEV = ["banking_l1", "banking_l2", "retail_l1"]
for sc in DEV:
    t0 = time.time()
    b = scenarios.get_bundle(sc, fresh=True)
    serving = b["serving"]
    W = scenarios.n_windows(b)
    tests = [t for w in range(W) for t in b["test_set"](w)]
    tools = [t.get_info()["function"]["name"] if "function" in t.get_info() else t.get_info().get("name") for t in b["tools"]]
    # GT recipe length (tool calls only), aggregate only
    lens = [sum(1 for a in t.actions if a.name not in ("finish", "respond")) for t in serving]
    # replay GT on first 20 serving tasks + check reward 1 and determinism of hash
    ok = 0; det = 0; n = 0
    for t in serving[:20]:
        hashes = []
        for rep in range(2):
            env = new_env(b); env.reset(t)
            for a in t.actions:
                if a.name in ("finish", "respond"): continue
                env.step(Action(name=a.name, kwargs=a.kwargs))
            # finish with GT answer if any
            ans = t.answer
            r = env.compute_reward()
            hashes.append(r.agent_data_hash)
        n += 1; det += hashes[0] == hashes[1]; ok += r.r_state
    # one wrong action: an unknown tool and a read tool with junk args
    env = new_env(b); env.reset(serving[0])
    o1 = env.step(Action(name="nonexistent_tool", kwargs={})).observation
    print(json.dumps({"scenario": sc, "windows": W, "serving": len(serving), "test": len(tests),
        "n_tools": len(b["tools"]), "tool_names": tools,
        "gt_tool_calls_per_task": {"min": min(lens), "median": statistics.median(lens), "max": max(lens), "mean": round(statistics.mean(lens),2)},
        "gt_len_hist": dict(sorted(collections.Counter(lens).items())),
        "replay_state_match_first20": f"{ok}/{n}", "deterministic_hash_first20": f"{det}/{n}",
        "unknown_tool_obs": o1[:60], "secs": round(time.time()-t0,1)}))
