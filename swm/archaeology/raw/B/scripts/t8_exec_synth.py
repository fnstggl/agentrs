"""Practice/test the B1-synthesized skills with SkillWeaver's own executor (codegen_do) and test-count bookkeeping."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
import asyncio, tempfile
from crm_env import CRMEnv, FakeBrowser
from skillweaver.knowledge_base.knowledge_base import load_knowledge_base
from skillweaver.agent import codegen_do
from skillweaver.explore import _successfully_executes_function_without_errors
kb = load_knowledge_base("/home/user/agentrs/swm/archaeology/raw/B/synth_api_unmodified_kb")
print("untested:", [f["name"] for f in kb.get_untested_functions()])
async def run(act, env, i):
    d = tempfile.mkdtemp()
    return await codegen_do(FakeBrowser(env), kb, act, f"{d}/py_{i}_{i}.py", [], allow_recovery=False)
async def main():
    env = CRMEnv()
    cases = [
      ("tag_contact_and_assign_owner", 'async def act(page):\n    return await tag_contact_and_assign_owner(page, "Ada Lovelace", "vip", "jordan")'),
      ("tag_contact_and_assign_owner", 'async def act(page):\n    return await tag_contact_and_assign_owner(page, "Grace", "vip", "jordan")'),
      ("tag_contact_and_assign_owner", 'async def act(page):\n    return await tag_contact_and_assign_owner(page, "Grace", "vip", "nobody", company="Navy")'),
    ]
    for i, (fn, act) in enumerate(cases):
        r = await run(act, env, i)
        task = {"type": "test", "function_name": fn, "function_args": {}}
        ok = _successfully_executes_function_without_errors(task, {"python_code": act, "result": r})
        if ok: kb.increment_test_count(fn, f"iter_test_{i}")
        exc = (r["exception"]["type"] + ": " + str(r["exception"]["args"][0])[:200]) if r["exception"] else None
        print(f"case {i}: output={r['output']} exception={exc} counted_as_tested={ok}")
    print("final state of Grace Hopper:", env.db["grace@navy.mil"])
    print("metadata:", json.dumps(kb.metadata["functions"]["tag_contact_and_assign_owner"]))
asyncio.run(main())
