"""Launch AutomationBench's own CLI (auto-bench) with a usage logger and a hard USD cap.

Patches RetryingOpenAIChatCompletionsClient.get_native_response to append each raw provider
usage block to $AB_USAGE_LOG and to refuse further calls once the cumulative list-price
cost (DeepSeek deepseek-flash, peak/off-peak) exceeds $AB_CAP_USD. Everything else is upstream.
"""
import datetime as dt, json, os, sys, time
sys.argv[0] = "auto-bench"
import automationbench.clients as C

LOG = os.environ["AB_USAGE_LOG"]
CAP = float(os.environ.get("AB_CAP_USD", "0.15"))
PRICE_PEAK = (0.30, 0.006, 1.20)  # $/M: input cache-miss, input cache-hit, output (from swm/llm.py)

def price():
    now = dt.datetime.now(dt.timezone.utc)
    peak = now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)
    return PRICE_PEAK if peak else tuple(p / 2 for p in PRICE_PEAK)

spent = [0.0]
orig = C.RetryingOpenAIChatCompletionsClient.get_native_response

async def logged(self, *a, **k):
    if spent[0] >= CAP:
        raise RuntimeError(f"AB_CAP_USD {CAP} reached (spent {spent[0]:.4f})")
    t0 = time.time()
    resp = await orig(self, *a, **k)
    u = getattr(resp, "usage", None)
    ud = u.model_dump() if u is not None and hasattr(u, "model_dump") else {}
    hit = ud.get("prompt_cache_hit_tokens")
    if hit is None:
        hit = ((ud.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    pt = ud.get("prompt_tokens") or 0
    ct = ud.get("completion_tokens") or 0
    pin, phit, pout = price()
    cost = ((pt - hit) * pin + hit * phit + ct * pout) / 1e6
    spent[0] += cost
    st = k.get("state") or {}
    info = st.get("info") or {}
    if isinstance(info, str):
        try: info = json.loads(info)
        except Exception: info = {}
    rec = dict(ts=dt.datetime.now(dt.timezone.utc).isoformat(), task=info.get("task_name"),
               latency_s=round(time.time() - t0, 2), cost_usd=cost, cum_cost_usd=spent[0],
               price=list(price()), usage=ud,
               finish=getattr(resp.choices[0], "finish_reason", None) if getattr(resp, "choices", None) else None)
    with open(LOG, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return resp

C.RetryingOpenAIChatCompletionsClient.get_native_response = logged
from automationbench.scripts.eval import main
main()
