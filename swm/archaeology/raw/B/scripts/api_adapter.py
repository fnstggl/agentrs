"""Minimal environment adapter for SkillWeaver's synthesis+validation on a JSON tool environment.
Patches (no upstream file edited): synthesis prompt template and the static validator."""
import skillweaver.knowledge_base.knowledge_base as kbmod
import skillweaver.templates as T
from skillweaver.knowledge_base.code_verification import check_code as _orig_check_code

BASE = T.kb_procedural_update_base
BASE = BASE.replace("These Python functions are written using the Playwright API.",
    "These Python functions drive a JSON tool API: the first parameter `page` is an environment handle, "
    "and every tool is invoked as `await page.call(tool_name, args_dict)`, which returns parsed Python objects or raises.")
BASE = BASE.replace('- Make sure your function begins with a `page.goto("/...")` call, which sets the initial state of the page so that the function can be called correctly. Use a relative URL.\n', "")
BASE = BASE[:BASE.index("**Selectors**")] + BASE[BASE.index("**Error Handling**"):]
BASE = BASE.replace("- Do not include actions to close cookie banners, because these will not be necessary during future function calls.\n", "")

def templ(procedural_knowledge, semantic_knowledge, action_history, intended_task, feedback=""):
    return T.kb_procedural_update_single.format(kb_procedural_update_base=BASE, procedural_knowledge=procedural_knowledge,
        semantic_knowledge=semantic_knowledge, action_history=action_history, intended_task=intended_task, feedback=feedback)

ENV_STUB = '''
from typing import Any, Protocol
class Page(Protocol):
    async def call(self, tool: str, args: dict) -> Any: ...
    async def goto(self, url: str) -> None: ...
'''
PLAYWRIGHT_ONLY = ("await page.goto(url)", "Accessibility Tree-centric selectors", "instead of `page.")

def check_code_api(code, context):
    v = _orig_check_code(code, ENV_STUB + "\n" + context)
    return [x for x in v if not any(p in x for p in PLAYWRIGHT_ONLY)]

def install():
    kbmod.kb_procedural_update_single_templ = templ
    kbmod.check_code = check_code_api
