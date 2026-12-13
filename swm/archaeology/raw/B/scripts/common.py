# Reproduction scripts for archaeology/B_skillweaver.md. Run with /home/user/swm_ext/venvs/skillweaver/bin/python; set SW_OUT for logs.
import sys, os, json
sys.path.insert(0, "/home/user/swm_ext/SkillWeaver")
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
os.environ["PATH"] = "/home/user/swm_ext/venvs/skillweaver/bin:" + os.environ["PATH"]  # so pyright resolves playwright types
from skillweaver.util.perfmon import monitor
PIN, POUT = 0.30, 1.20  # USD / 1M tokens, DeepSeek deepseek-flash PEAK list price (upper bound; off-peak is half)
def spend(label):
    u = monitor.token_usages
    pin = sum(x["input_tokens"] for x in u); pout = sum(x["output_tokens"] for x in u)
    cost = pin * PIN / 1e6 + pout * POUT / 1e6
    rec = {"label": label, "calls": len(u), "prompt_tokens": pin, "completion_tokens": pout, "usd_upper_bound": round(cost, 5)}
    print("SPEND", json.dumps(rec))
    with open(__import__("os").environ.get("SW_OUT", "/tmp") + "/spend.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
    return rec
