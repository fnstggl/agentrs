"""(B1) UNMODIFIED SkillWeaver synthesis on a JSON-tool trajectory: shows the Playwright coupling of prompt+validator."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from traj_api import TRAJ_API
import asyncio
from skillweaver.knowledge_base.knowledge_base import KnowledgeBase
from skillweaver.lm import LM
async def main():
    kb = KnowledgeBase(); lm = LM("deepseek-flash")
    task = {"type": "explore", "task": "Mark a CRM contact as VIP and assign them an owner"}
    try:
        diag = await kb.update(lm, task, TRAJ_API, "iter_0")
    except Exception as e:
        print("update raised", type(e).__name__, e); spend("B1_synth_api_unmodified"); return
    out = "/home/user/agentrs/swm/archaeology/raw/B"
    kb.save(out + "/synth_api_unmodified_kb")
    json.dump(diag, open(out + "/synth_api_unmodified_diagnostics.json", "w"), indent=2)
    print("ATTEMPTS:", len(diag["procedures"]["attempts"]))
    for i, a in enumerate(diag["procedures"]["attempts"]):
        print(f"--- attempt {i} violations:", [v[:150] for v in a["violations"]])
    print("=== FINAL KB CODE ===\n" + kb.code)
    spend("B1_synth_api_unmodified")
asyncio.run(main())
