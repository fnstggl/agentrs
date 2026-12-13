import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from traj_api import TRAJ_API
import asyncio, tempfile
import api_adapter; api_adapter.install()
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
from skillweaver.lm import LM
from skillweaver.agent import codegen_do
from crm_env import CRMEnv, FakeBrowser
async def main():
    kb = KnowledgeBase(); lm = LM("deepseek-flash")
    print("check of a page.call skill under adapter:", api_adapter.check_code_api('async def f(page, q: str):\n    """d"""\n    return await page.call("search_contacts", {"query": q})\n', "import asyncio\n"))
    task = {"type": "explore", "task": "Mark a CRM contact as VIP and assign them an owner"}
    diag = await kb.update(lm, task, TRAJ_API, "iter_0")
    out = "/home/user/agentrs/swm/archaeology/raw/B"
    kb.save(out + "/synth_api_adapted_kb")
    json.dump(diag, open(out + "/synth_api_adapted_diagnostics.json", "w"), indent=2)
    print("ATTEMPTS:", len(diag["procedures"]["attempts"]), [a["violations"] for a in diag["procedures"]["attempts"]])
    print("functions:", [f["name"] + str(list(f["args"].keys())) for f in kb.get_functions()])
    print("uses getattr workaround:", "getattr(page" in kb.code)
    env = CRMEnv()
    fn = [f for f in kb.get_functions() if "assign" in f["name"] or "vip" in f["name"]] or kb.get_functions()
    print("testing", fn[-1]["name"], fn[-1]["args"])
    spend("B2_synth_api_adapted")
asyncio.run(main())
