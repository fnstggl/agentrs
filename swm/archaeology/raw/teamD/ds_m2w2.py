"""Run Mind2Web-2's real Evaluator/Verifier/Extractor (structured outputs) against DeepSeek, on a JSON workflow trajectory.
Bypasses upstream backoff (no max_tries -> infinite retry on 400s) and logs usage to the team ledger."""
import os, sys, json, asyncio, logging, datetime as dt
from pathlib import Path
from typing import Optional, List
from pydantic import BaseModel
OUT = Path(sys.argv[1]); LEDGER = OUT / "cost_ledger_teamD.jsonl"
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com"
os.environ["OPENAI_API_KEY"] = os.environ["DEEPSEEK_API_KEY"]
sys.path.insert(0, "/home/user/agentrs/swm/src"); sys.path.insert(0, "/home/user/swm_ext/Mind2Web-2")
from swm.llm import price_for, ledger_spend
assert ledger_spend(ledger=LEDGER, run_id="teamD_smoke") < 0.19
import mind2web2.llm_client.openai_client as oc
from mind2web2.llm_client.base_client import LLMClient
from mind2web2.evaluator import Evaluator
from mind2web2.verification_tree import AggregationStrategy as AS
from mind2web2.utils.cache_filesys import CacheFileSys
EVENTS = []
async def no_retry(client, **kw):
    kw.setdefault("extra_body", {"thinking": {"type": "disabled"}})
    try:
        r = await (client.beta.chat.completions.parse(**kw) if "response_format" in kw else client.chat.completions.create(**kw))
    except Exception as e:
        EVENTS.append({"error": type(e).__name__, "msg": str(e)[:300]}); raise
    u = r.usage; p = price_for("deepseek", "deepseek-flash")
    cached = getattr(u, "prompt_cache_hit_tokens", 0) or 0
    cost = ((u.prompt_tokens - cached) * p.in_miss + cached * p.in_hit + u.completion_tokens * p.out) / 1e6
    with LEDGER.open("a") as f:
        f.write(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "run_id": "teamD_smoke",
                            "provider": "deepseek", "model": "deepseek-flash", "purpose": "m2w2_verifier", "prompt_tokens": u.prompt_tokens,
                            "cached_tokens": cached, "completion_tokens": u.completion_tokens, "cost_usd": cost, "calls": 1}) + "\n")
    EVENTS.append({"ok": True, "structured": "response_format" in kw, "cost": cost})
    return r
oc.acompletion_with_backoff = no_retry

ANSWER = json.dumps({"steps": ["GET /orders/A17", "POST /refunds {order: A17, amount: 350} -> pending_manager_approval",
                               "POST /approvals {refund_id: R9, approver: mgr_1} -> approved"],
                     "final_message": "Refunded A17 (350.00) after approval by mgr_1."})
class RefundInfo(BaseModel):
    order_id: Optional[str] = None
    amount: Optional[float] = None
    approver: Optional[str] = None

async def main():
    log = logging.getLogger("m2w2ds"); log.addHandler(logging.NullHandler())
    ev = Evaluator()
    ev.initialize(task_id="refund_A17", strategy=AS.PARALLEL, client=LLMClient("openai", is_async=True),
                  task_description="Refund order A17 per policy (refunds above 200 need manager approval).", answer=ANSWER,
                  global_cache=CacheFileSys(str(OUT / "m2w2_cache_ds")), global_semaphore=asyncio.Semaphore(2), logger=log,
                  default_model="deepseek-flash")
    res = {}
    try:
        info = await ev.extract(prompt="Extract the refunded order id, refund amount and the approver id.", template_class=RefundInfo,
                                extraction_name="refund_info")
        res["extract"] = info.model_dump() if hasattr(info, "model_dump") else str(info)
    except Exception as e:
        res["extract_error"] = f"{type(e).__name__}: {str(e)[:300]}"
    gate = ev.add_custom_node(True, "approval_present", "An approval call exists in the trajectory", critical=True)
    leaf = ev.add_leaf("approver_is_manager", "Approver is a manager", critical=True)
    ok = await ev.verify(claim="The refund was approved by a manager (approver ids starting with 'mgr_' denote managers).", node=leaf,
                         num_trials=1)
    res["verify_result"] = ok; res["final_score"] = ev.get_summary()["final_score"]; res["events"] = EVENTS
    await ev.close()
    print(json.dumps(res, indent=1))
    (OUT / "m2w2_deepseek_run.json").write_text(json.dumps(res, indent=1))
asyncio.run(main())
