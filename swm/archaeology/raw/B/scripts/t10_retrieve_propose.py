"""(C) LLM-based skill retrieval on shipped libraries; (D) skill proposal + practice-arg generation with a non-browser State stub."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
import asyncio, PIL.Image
from skillweaver.knowledge_base.knowledge_base import load_knowledge_base
from skillweaver.lm import LM
from skillweaver.explore import _choose_explore_task, _choose_test_task
class StubState:
    """Duck-types skillweaver.environment.State for the proposal/practice prompts."""
    def __init__(self, text): self._t = text; self.screenshot = PIL.Image.new("RGB", (32, 32), "white")
    def get_axtree_string(self): return self._t
TOOLS = """Environment: CRM JSON API. Tools (call as await page.call(name, args)):
- search_contacts(query) - get_contact(email) - add_tag(email, tag) - assign_owner(email, owner)
- list_deals(owner) - update_deal_stage(deal_name, stage) - log_activity(email, note)"""
async def main():
    lm = LM("deepseek-flash")
    out = {}
    for site, task in [("map", "How long does it take to walk from Carnegie Mellon University to the Pittsburgh airport?"),
                       ("gitlab", "Add the user 'abisubramanya27' as a maintainer of the project 'a11yproject.com'")]:
        kb = load_knowledge_base(f"/home/user/swm_ext/SkillWeaver/skillnet/{site}/{site}_kb_post")
        n0 = len(monitor.token_usages)
        fns, s, reason = await kb.retrieve(task, lm)
        out[site] = {"task": task, "n_functions_in_library": len(kb.get_functions()), "retrieved": [f["name"] for f in fns],
                     "prompt_tokens": monitor.token_usages[-1]["input_tokens"]}
        print("RETRIEVE", json.dumps(out[site]))
    kb = load_knowledge_base("/home/user/agentrs/swm/archaeology/raw/B/synth_api_adapted_kb")
    meta, task = await _choose_explore_task(lm, StubState(TOOLS), kb, is_live_website=False)
    print("PROPOSE", json.dumps(task)); out["propose"] = task
    meta, ttask = await _choose_test_task(lm, StubState(TOOLS), kb, kb.get_untested_functions())
    print("PRACTICE", json.dumps(ttask), json.dumps(meta["practice_utility_scores"])); out["practice"] = ttask
    json.dump(out, open("/home/user/agentrs/swm/archaeology/raw/B/retrieve_propose_practice.json", "w"), indent=2)
    spend("C_D_retrieve_propose_practice")
asyncio.run(main())
