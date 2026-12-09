"""Team I tiny run: hermit's ServeLearnBenchAgent (SLB's own loop + MWM adapter via Session), deepseek-flash.
No learner (needs Codex/Claude + bubblewrap); the adapter is the untrained MWM template. Hard spend cap."""
import datetime, json, os, shutil, sys, threading
from pathlib import Path

ROOT = Path(sys.argv[1]); CAP = float(sys.argv[2])
EX = ROOT / "slb"
os.environ.update(SLB_WORKDIR=str(ROOT / "work"), SLB_MODEL="deepseek-flash", SLB_BASE_URL="https://api.deepseek.com",
                  SLB_API_KEY=os.environ["DEEPSEEK_API_KEY"], SLB_REASONING_EFFORT="high", SLB_METHOD="mwm_untrained")
sys.path.insert(0, str(EX / "utils/agent"))
from servelearnbench import llm, scoring
PRICES = {"peak": {"hit": 0.006, "miss": 0.30, "out": 1.20}, "offpeak": {"hit": 0.003, "miss": 0.15, "out": 0.60}}
def is_peak(ts): return ts.weekday() < 5 and ((1 <= ts.hour < 4) or (6 <= ts.hour < 10))
class BudgetExceeded(BaseException): pass
LED = {"calls": 0, "usd_peak": 0.0, "usd_tariff": 0.0}; LOCK = threading.Lock()
orig = llm._record_usage
def wrapped(u, judge):
    orig(u, judge)
    if u is None: return
    d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
    pt = d.get("prompt_tokens") or 0
    hit = d.get("prompt_cache_hit_tokens");  hit = ((d.get("prompt_tokens_details") or {}).get("cached_tokens") or 0) if hit is None else hit
    miss = d.get("prompt_cache_miss_tokens"); miss = pt - hit if miss is None else miss
    out = d.get("completion_tokens") or 0
    now = datetime.datetime.now(datetime.timezone.utc)
    c = lambda p: (hit * p["hit"] + miss * p["miss"] + out * p["out"]) / 1e6
    with LOCK:
        LED["calls"] += 1; LED["usd_peak"] += c(PRICES["peak"]); LED["usd_tariff"] += c(PRICES["peak" if is_peak(now) else "offpeak"])
        with open(ROOT / "usage.jsonl", "a") as f: f.write(json.dumps({"utc": now.isoformat(), "usage": d}) + "\n")
        if LED["usd_peak"] > CAP: raise BudgetExceeded(f"cap {CAP} reached: {LED['usd_peak']:.4f}")
llm._record_usage = wrapped

from hermit.task import Benchmark
from slb_fields import slb_task
from agent import ServeLearnBenchAgent
rows = {tid: t.given() for tid, t in Benchmark.load(EX / "utils/benchmark/tasks", view=slb_task).tasks.items()}
serving = (EX / "utils/benchmark/splits/serving.txt").read_text().split()[:3]
tests = (EX / "utils/benchmark/splits/test_w0.txt").read_text().split()[:3]
adapter = ROOT / "adapter_untrained"
if adapter.exists(): shutil.rmtree(adapter)
shutil.copytree("/home/user/swm_ext/hermit/hermit/adapter/templates/mwm", adapter)
agent = ServeLearnBenchAgent(params={}, base=EX / "mwm")
results = []
plan = [(t, adapter) for t in serving] + [(t, adapter) for t in tests] + [(t, None) for t in tests]
try:
    for tid, ad in plan:
        before = LED["usd_peak"]
        out = agent.run(rows[tid], ad)
        row = json.loads((ROOT / "work/rows" / f"{tid}.json").read_text())
        r = {"task": tid, "phase": rows[tid]["phase"], "adapter": "mwm_untrained" if ad else "none",
             "reward": out.extra["reward"], "category": row["category"], "wm_calls": out.extra["wm_calls"],
             "package_chars": out.extra["package_chars"], "tokens": out.extra["usage"],
             "usd_peak": round(LED["usd_peak"] - before, 5), "submitted": out.output}
        results.append(r); print(json.dumps(r), flush=True)
        if ad is None:   # keep the baseline's row separate from the adapter row of the same task
            (ROOT / "work/rows" / f"{tid}.json").rename(ROOT / "work/rows" / f"{tid}.blind.json")
finally:
    (ROOT / "results.json").write_text(json.dumps({"results": results, "ledger": LED}, indent=1))
    print(json.dumps(LED))
