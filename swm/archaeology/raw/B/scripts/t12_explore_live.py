"""(E) Unmodified SkillWeaver explore loop (CLI entry `skillweaver.explore.cli`) on a local toy website, deepseek-flash for all LMs.
Only additions: token logger + hard budget guard wrapped around skillweaver.lm.completion_openai."""
import sys, os, json
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *  # sets OPENAI_BASE_URL/KEY to DeepSeek, PATH for pyright
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
import skillweaver.lm as lmmod
LOG = os.environ.get("SW_OUT", "/tmp") + "/live_tokens.jsonl"
CAP = float(os.environ.get("SW_CAP", "0.12"))
SHIM = os.environ.get("SW_SHIM", "1") == "1"
_orig = lmmod.completion_openai
def _spent():
    if not os.path.exists(LOG): return 0.0
    return sum(json.loads(l)["usd"] for l in open(LOG))
async def guarded(client, model, messages, json_mode=False, json_schema=None, tools=[], args=lmmod.NoArgs, key="general"):
    if _spent() > CAP:
        raise RuntimeError(f"BUDGET GUARD: spent {_spent():.4f} > cap {CAP}")
    req = json_schema["schema"].get("required", []) if (json_schema and SHIM) else []
    for attempt in range(3):
        n0 = len(lmmod.monitor.token_usages)
        r = await _orig(client, model, messages, json_mode, json_schema, tools, args, key)
        for u in lmmod.monitor.token_usages[n0:]:
            with open(LOG, "a") as f:
                f.write(json.dumps({"key": u["key"], "in": u["input_tokens"], "out": u["output_tokens"],
                                    "usd": u["input_tokens"] * PIN / 1e6 + u["output_tokens"] * POUT / 1e6}) + "\n")
        missing = [k for k in req if not (isinstance(r, dict) and k in r)]
        if not missing:
            return r
        with open(LOG.replace(".jsonl", "_schema_violations.jsonl"), "a") as f:
            f.write(json.dumps({"key": key, "required": req, "got_keys": list(r.keys()) if isinstance(r, dict) else type(r).__name__}) + "\n")
        messages = list(messages) + [{"role": "user", "content": "Your JSON reply was missing the keys " + str(missing)
            + ". Reply ONLY with one JSON object that has exactly these keys: " + str(req) + ". JSON schema: " + json.dumps(json_schema["schema"])}]
    return r
lmmod.completion_openai = guarded
import nest_asyncio; nest_asyncio.apply()
from skillweaver.explore import cli
cli(website=os.environ.get("SW_SITE", "127.0.0.1:5055"), out_dir=sys.argv[1], iterations=int(sys.argv[2]), agent_lm_name="deepseek-flash",
    api_synthesis_lm_name="deepseek-flash", success_check_lm_name="deepseek-flash", allow_recovery=True,
    allow_retrieval_module=True, explore_schedule=sys.argv[3], num_workers=1)
