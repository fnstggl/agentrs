"""F1 smoke harness for ServeLearnBench (official Runner, truncated stream).

Runs an official method (blind / rag) on ONE scenario, but only:
  * the first --n-serving serving tasks of the selected window(s) (official order, official
    stream timestamps), and
  * a fixed subset of that window's held-out test tasks (--test-ids).
Everything else (agent loop, prompts, verifier, block schedule, record format) is the upstream
code at the pinned commit. Every raw `usage` object returned by the API is logged with a UTC time
so cost can be recomputed exactly. A hard spend cap aborts the run (BaseException, so no retry
loop swallows it).
"""
import argparse, datetime, json, os, threading

from servelearnbench import llm, runner
from servelearnbench.methods import METHODS

# deepseek-flash list prices, USD per 1M tokens (api-docs.deepseek.com/quick_start/pricing, 2026-12-09)
PRICES = {"peak": {"hit": 0.006, "miss": 0.30, "out": 1.20},
          "offpeak": {"hit": 0.003, "miss": 0.15, "out": 0.60}}


def is_peak(ts: datetime.datetime) -> bool:
    # Peak: 01:00-04:00 and 06:00-10:00 UTC, Monday-Friday
    if ts.weekday() >= 5:
        return False
    h = ts.hour
    return (1 <= h < 4) or (6 <= h < 10)


class BudgetExceeded(BaseException):
    pass


_LOCK = threading.Lock()
LEDGER = {"calls": [], "usd_peak_conservative": 0.0, "usd_actual_tariff": 0.0}


def install_usage_logger(cap_usd: float, log_path: str):
    orig = llm._record_usage

    def wrapped(u, judge):
        orig(u, judge)
        if u is None:
            return
        now = datetime.datetime.now(datetime.timezone.utc)
        d = u.model_dump() if hasattr(u, "model_dump") else dict(u)
        pt = d.get("prompt_tokens") or 0
        hit = d.get("prompt_cache_hit_tokens")
        if hit is None:
            hit = ((d.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        miss = d.get("prompt_cache_miss_tokens")
        if miss is None:
            miss = pt - hit
        out = d.get("completion_tokens") or 0
        tariff = "peak" if is_peak(now) else "offpeak"
        cost = lambda p: (hit * p["hit"] + miss * p["miss"] + out * p["out"]) / 1e6
        rec = {"utc": now.isoformat(), "judge": judge, "tariff": tariff, "usage": d,
               "usd_actual_tariff": cost(PRICES[tariff]), "usd_peak": cost(PRICES["peak"])}
        with _LOCK:
            LEDGER["calls"].append(rec)
            LEDGER["usd_peak_conservative"] += rec["usd_peak"]
            LEDGER["usd_actual_tariff"] += rec["usd_actual_tariff"]
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            spent = LEDGER["usd_peak_conservative"]
        if spent > cap_usd:
            raise BudgetExceeded(f"spend cap reached: ${spent:.4f} > ${cap_usd}")

    llm._record_usage = wrapped


class SmokeRunner(runner.Runner):
    def __init__(self, *a, n_serving: int, test_ids: list[str], **kw):
        super().__init__(*a, **kw)
        self.n_serving = n_serving
        self.test_ids = set(test_ids)
        self._served = 0

    def _parallel(self, jobs):
        keep = []
        for j in jobs:
            task, phase = j[0], j[1]
            if phase == "serving":
                if self._served >= self.n_serving:
                    continue
                self._served += 1
            elif task.task_id not in self.test_ids:
                continue
            keep.append(j)
        return super()._parallel(keep)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="banking_l1")
    p.add_argument("--method", default="blind", choices=list(METHODS))
    p.add_argument("--model", default="deepseek-flash")
    p.add_argument("--base-url", default="https://api.deepseek.com")
    p.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--windows", default="0")
    p.add_argument("--n-serving", type=int, default=12)
    p.add_argument("--test-ids", required=True, help="comma-separated task ids")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cap-usd", type=float, default=0.25, help="hard cap for THIS invocation (peak prices)")
    p.add_argument("--judge-model", default="", help="Pitch judge on the same endpoint (NOT the paper's judge)")
    p.add_argument("--out", required=True)
    p.add_argument("--usage-log", required=True)
    a = p.parse_args()

    install_usage_logger(a.cap_usd, a.usage_log)
    if a.judge_model:
        llm.set_judge(llm.ModelConfig(model=a.judge_model, base_url=a.base_url,
                                      api_key=os.environ.get(a.api_key_env), reasoning_effort="high"))
    cfg = llm.ModelConfig(model=a.model, base_url=a.base_url,
                          api_key=os.environ.get(a.api_key_env),
                          reasoning_effort=None if a.reasoning_effort == "none" else a.reasoning_effort)
    r = SmokeRunner(a.scenario, METHODS[a.method](), cfg, a.out, workers=a.workers,
                    windows=[int(w) for w in a.windows.split(",")],
                    n_serving=a.n_serving, test_ids=a.test_ids.split(","))
    try:
        r.run()
    finally:
        print(json.dumps({"api_calls": len(LEDGER["calls"]),
                          "usd_peak_conservative": round(LEDGER["usd_peak_conservative"], 6),
                          "usd_actual_tariff": round(LEDGER["usd_actual_tariff"], 6)}))


if __name__ == "__main__":
    main()
