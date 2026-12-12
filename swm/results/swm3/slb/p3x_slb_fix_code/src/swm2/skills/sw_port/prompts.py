"""Prompts of the SkillWeaver port: the upstream texts (``_vendor_prompts``, verbatim) adapted to our environment and
skill dialect by DECLARED edits (``EDITS``), the way Team B adapted the procedural-update prompt to a JSON tool API
(``archaeology/raw/B/scripts/api_adapter.py``). Every edit names the exact upstream text it replaces and fails loudly
if that text is not there, so the difference to upstream is a reviewable list, not a rewrite.

Sources (attribution in ``NOTICE`` and ``_vendor_prompts``):

* SkillWeaver (MIT), commit f2a63d6: ``templates/kb_procedural_update_{base,single,multiple}.md``,
  ``templates/propose_skill.md``, ``templates/generate_practice_args.md``, ``templates/__init__.py``
  (``*_templ`` composition, feedback suffix), ``knowledge_base/check_success.py`` (``check_success_simple``),
  ``knowledge_base/knowledge_base.py`` (``update``: violation-retry message), ``knowledge_base/code_verification.py``
  (``check_code``: the checks that are not Playwright-specific).
* CUAWright (MIT), commit 35dbcf3: ``skill_factory/fill.py`` (``_SYS``, ``fill_params`` user text) and
  ``skill_factory/decide.py`` (``_GAP_SYS``, ``template_gap`` user text).

Where SkillWeaver asks for structured output through a JSON schema (``J.cot_schema``), our models answer free text:
each prompt therefore ends with the JSON object to return (same field names as upstream, except ``python_code`` ->
``code``: ``library.programs_in_output`` reads ``code`` keys when it verifies a skill's provenance).
"""
from __future__ import annotations

import ast
import json
from typing import Any, Iterable

from . import _vendor_prompts as V


class PromptEditError(ValueError):
    pass


def _edit(text: str, edits: Iterable[tuple[str, str, str]]) -> str:
    """Apply (why, old, new) edits; every ``old`` must occur in ``text``."""
    for why, old, new in edits:
        if old not in text:
            raise PromptEditError(f"upstream text changed, edit not applicable ({why}): {old[:80]!r}")
        text = text.replace(old, new)
    return text


def _cut(text: str, start: str, end: str) -> str:
    """Remove the section from ``start`` up to (not including) ``end`` (Team B: the Selectors section)."""
    if start not in text or end not in text:
        raise PromptEditError(f"upstream section {start!r} .. {end!r} not found")
    return text[:text.index(start)] + text[text.index(end):]


# ----------------------------------------------------------------------------------------------- procedural update
TOOL_API_SENTENCE = ("These Python functions drive the apps' HTTP APIs through the sandbox function `call` "
                     "(see SKILL DIALECT below); there is no browser and no `page` object.")

PROCEDURAL_BASE_EDITS: list[tuple[str, str, str]] = [
    ("environment: workspace apps behind HTTP APIs, not a website",
     "You are learning how to use a website.",
     "You are learning how to use a set of workspace apps through their HTTP APIs."),
    ("Team B: Playwright -> tool API (our dialect: `call`, not `page.call`)",
     "These Python functions are written using the Playwright API.", TOOL_API_SENTENCE),
    ("our dialect: one skill = one top-level function",
     "- In your response, write declarations for new functions or update existing functions.",
     "- In your response, write the declaration of exactly ONE function (a new one, or an update of an existing one): "
     "the skill dialect allows one top-level function per skill."),
    ("Team B: no page.goto (no browser state to reset)",
     '- Make sure your function begins with a `page.goto("/...")` call, which sets the initial state of the page so '
     'that the function can be called correctly. Use a relative URL.\n', ""),
    ("our dialect: no page handle; `call` is a global", "- Use `page` as the first argument of your function.\n", ""),
    ("environment: request fields, not page input fields",
     "  - Exception to this rule: If one of the input fields on the page requires you to input a URL.",
     "  - Exception to this rule: If one of the request fields requires you to input a URL."),
    ("Playwright-only", "  - However, you should not do this if you are just going to `page.goto(item_url)` in your "
                        "code.\n", ""),
    ("our dialect: synchronous def, no await",
     "- Make sure your function is async because you use `await`. Your top level function should be the asynchronous "
     "one. Do not use any nested functions!!!",
     "- Make sure your function is a plain synchronous `def` (the dialect has no `await`). Do not use any nested "
     "functions!!!"),
    ("Team B: no cookie banners",
     "- Do not include actions to close cookie banners, because these will not be necessary during future function "
     "calls.\n", ""),
]


def procedural_base() -> str:
    """``kb_procedural_update_base.md`` adapted (Team B's edits plus the dialect edits above)."""
    base = _cut(V.SW_KB_PROCEDURAL_UPDATE_BASE, "**Selectors**", "**Error Handling**")      # Team B
    return _edit(base, PROCEDURAL_BASE_EDITS)


UPDATE_SYSTEM = _edit(V.SW_UPDATE_SYSTEM, [("environment", "Playwright automations",
                                            "automations for HTTP tool APIs")])


def _feedback_suffix(feedback: str) -> str:
    # templates/__init__.py kb_procedural_update_*_templ: the feedback suffix
    return f"\n\nFeedback for whether you got the right answer:\n<feedback>\n{feedback}\n</feedback>" if feedback else ""


def output_contract(*, unit_hint: str = "", name: str = "") -> str:
    """Declared addition: the JSON object to return (SkillWeaver's ``J.cot_schema("python_code")`` plus the fields
    our record needs: ``replay_args`` reproduce the unit on its source instance -- the L1 case)."""
    nm = name or "<the function name>"
    ra = (f'"replay_args": {{"<param>": <value that reproduces {unit_hint} on this instance>}}, '
          '"arg_provenance": {"<param>": "where the value is in the action history (step number) or the task"}'
          if unit_hint else '"replay_args": {}')
    return ("Answer with ONE JSON object and nothing else: "
            f'{{"step_by_step_reasoning": "...", "name": "{nm}", "doc": "one paragraph", '
            f'"code": "def ...", {ra}}}. '
            "`code` holds the one function (it replaces SkillWeaver's `python_code` field).")


def procedural_update_single(*, dialect: str, procedural_knowledge: str, semantic_knowledge: str,
                             action_history: str, intended_task: str, feedback: str = "",
                             unit_hint: str = "") -> str:
    """``kb_procedural_update_single.md`` with the adapted base; the dialect contract is appended to the base and
    the output contract to the end (declared additions)."""
    base = procedural_base() + "\n\n" + dialect
    return V.SW_KB_PROCEDURAL_UPDATE_SINGLE.format(
        kb_procedural_update_base=base, procedural_knowledge=procedural_knowledge,
        semantic_knowledge=semantic_knowledge, action_history=action_history, intended_task=intended_task,
    ) + _feedback_suffix(feedback) + "\n\n" + output_contract(unit_hint=unit_hint)


def procedural_update_multiple(*, dialect: str, procedural_knowledge: str, semantic_knowledge: str,
                               previous_trials: str, intended_task: str, feedback: str = "", name: str = "") -> str:
    """``kb_procedural_update_multiple.md`` (SkillWeaver's refine prompt; defined upstream but never called by
    ``explore.py`` -- here it is the refine step for practice / re-attempt failures)."""
    base = procedural_base() + "\n\n" + dialect
    return V.SW_KB_PROCEDURAL_UPDATE_MULTIPLE.format(
        kb_procedural_update_base=base, procedural_knowledge=procedural_knowledge,
        semantic_knowledge=semantic_knowledge, previous_trials=previous_trials, intended_task=intended_task,
    ) + _feedback_suffix(feedback) + "\n\n" + output_contract(name=name)


def retry_message(n: int, code: str, violations: list[str]) -> str:
    """``KnowledgeBase.update``'s violation-retry message (verbatim; ``violations`` rendered as upstream: the list)."""
    return V.SW_UPDATE_RETRY_MESSAGE.format(n=n, code=code, violations=violations)


# ----------------------------------------------------------------------------------------------- explore: propose
PROPOSE_EDITS: list[tuple[str, str, str]] = [
    ("environment", "You are a 'web agent' who is learning how to use a website. You write \"skills\" (shortcuts) "
                    "for common website tasks,",
     "You are an agent who is learning how to use a set of workspace apps through their HTTP APIs. You write "
     "\"skills\" (shortcuts) for common tasks in these apps,"),
    ("no screenshot", "You have built up the following knowledge about the website (in addition to the current "
                      "screenshot):",
     "You have built up the following knowledge about the apps:"),
    ("environment: the documented endpoints replace the accessibility tree",
     "Now please come up with something new to learn how to do on this website. The website is structured according "
     "to the following accessibility\ntree hierarchy:\n<ax_tree>\n{ax_tree}\n</ax_tree>",
     "Now please come up with something new to learn how to do in these apps. The apps document the following API "
     "endpoints:\n<api_endpoints>\n{ax_tree}\n</api_endpoints>"),
    ("site-specific lines (WebArena sites)", "Do not interact with the Advanced Reporting tab if you are using "
                                             "Magento.\n", ""),
    ("site-specific lines (WebArena sites)", "If you're on OpenStreetMap, don't interact with community features.\n",
     ""),
    ("environment", "built into a website as Python functions", "built into these apps as Python functions"),
    ("environment", "\"shortcuts\" for users of the website", "\"shortcuts\" for users of the apps"),
    ("environment: API calls, not clicks", "the expected number of clicking/typing actions required",
     "the expected number of API calls required"),
    ("environment", "filtering/querying data on the website", "filtering/querying data in the apps"),
    ("environment: API calls, not clicks", "Do not generate skills simply to perform single clicks.",
     "Do not generate skills simply to perform single API calls."),
]


def propose_skill(*, procedural_knowledge: str, semantic_knowledge: str, endpoints: str) -> str:
    """``propose_skill.md`` adapted (``propose_skill_templ`` with ``is_live_website=False``: the fake/AB worlds are
    sandboxed copies, so no safety list, as upstream for non-live sites). Declared addition: the chosen skill is
    written as one CONCRETE practice task (with argument values) that an agent can attempt now -- our executor runs
    tasks, not skill names."""
    t = _edit(V.SW_PROPOSE_SKILL, PROPOSE_EDITS)
    return t.format(procedural_knowledge=procedural_knowledge, semantic_knowledge=semantic_knowledge,
                    ax_tree=endpoints, safety_instructions="") + (
        "\n\nWrite `proposed_skill` as ONE concrete practice task for an agent, with concrete values for every "
        "argument (for example: Send an email to x@y.example with subject 'S' and text 'T'.). Answer with one JSON "
        'object and nothing else: {"step_by_step_reasoning": "...", "proposed_skill": "..."}')


PROPOSE_SYSTEM = _edit(V.SW_PROPOSE_SYSTEM, [("environment", "users of a website", "users of a set of apps")])


# ----------------------------------------------------------------------------------------------- explore: test args
PRACTICE_ARGS_EDITS: list[tuple[str, str, str]] = [
    ("environment", "You are a 'web agent' who is learning how to use a website.",
     "You are an agent who is learning how to use a set of workspace apps through their HTTP APIs."),
    ("environment", "Generate some reasonable parameters based on the page.",
     "Generate some reasonable parameters based on the task text and the endpoints below."),
    ("no page parameter in our dialect", "For example, find_cheapest_flight(page, from: str, to: str)",
     "For example, find_cheapest_flight(from: str, to: str)"),
    ("no page parameter in our dialect", "Don't use the `page` parameter, as we will provide that for you. ", ""),
    ("environment: task text and endpoints replace the accessibility tree",
     "The current website accessibility tree is:\n<ax_tree>\n{ax_tree}\n</ax_tree>",
     "The task text of this instance and the documented endpoints:\n<context>\n{ax_tree}\n</context>"),
]


def practice_args(*, name: str, signature: str, context: str, tested: Iterable[dict[str, Any]] = ()) -> str:
    """``generate_practice_args.md`` adapted; ``tested``: argument sets already tried (upstream: "Test new args, if
    it looks like existing ones have already been tested")."""
    t = _edit(V.SW_GENERATE_PRACTICE_ARGS, PRACTICE_ARGS_EDITS)
    done = list(tested)
    return t.format(name=name, signature=signature, ax_tree=context) + (
        f"\nArguments already tested: {json.dumps(done, ensure_ascii=False)[:1500]}" if done else "") + (
        '\n\nAnswer with one JSON object and nothing else: {"step_by_step_reasoning": "...", "args": {...}}')


PRACTICE_ARGS_SYSTEM = V.SW_PRACTICE_ARGS_SYSTEM


# ----------------------------------------------------------------------------------------------- judge
def check_success(*, task: str, trajectory: str) -> str:
    """``check_success_simple`` adapted: text only (no screenshot: the API responses are in the log)."""
    t = _edit(V.SW_CHECK_SUCCESS_SIMPLE, [
        ("no screenshot", "Given this log and the screenshot of their screen at the end of their attempt,",
         "Given this log (the API calls and their responses),")])
    return t.format(task=task, trajectory=trajectory) + (
        '\n\nAnswer with one JSON object and nothing else: {"step_by_step_reasoning": "...", "success": true|false}')


# ----------------------------------------------------------------------------------------------- CUAWright
FILL_SYSTEM = _edit(V.CW_FILL_SYS, [("environment", "You are given a web task", "You are given a task")])
GAP_SYSTEM = _edit(V.CW_GAP_SYS, [("environment", "You are given a web task", "You are given a task")])


def fill_user(task: str, names: list[str], examples: Iterable[dict[str, Any]] = ()) -> str:
    """``fill_params``'s user text (verbatim layout)."""
    user = f"## Task\n{task}\n\n## Parameters to fill (return exactly these names)\n{names}"
    ex = list(examples)
    if ex:
        shown = [{k: e.get(k) for k in names if k in e} for e in ex[:3]]
        user += f"\n\n## Example value-sets from this skill's past runs (FORM only, never copy)\n{shown}"
    return user


def gap_user(task: str, template: str) -> str:
    """``template_gap``'s user text (verbatim layout). Our skills have no template sentence; the caller passes the
    skill's doc and signature as its template (declared adaptation)."""
    return f"## Task\n{task}\n\n## Skill template\n{template}"


# ----------------------------------------------------------------------------------------------- check_code port
def sw_checks(code: str) -> list[str]:
    """SkillWeaver ``check_code`` checks that do not assume Playwright (upstream messages; Playwright-only checks,
    the async/``page`` rules and the pyright type check are not ported: our static gate checks the dialect, names
    and signature instead). Returned as violations for the retry loop."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return ["SyntaxError: " + str(e)]
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            out.append("You must check for errors proactively (i.e. by checking the responses of your calls). You "
                       "cannot just create a global try/catch block to avoid your code breaking.")
        elif isinstance(node, ast.While):
            out.append("You should not use `while` loops in your code. This is because `while` loops can easily lead "
                       "to infinite loops, which can be difficult to debug.")
    for s in tree.body:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if s.name == "act":
                out.append("Please rename your function to something other than `act`. `act` is a reserved "
                           "function name.")
            if not ast.get_docstring(s):
                out.append(f"Please include a docstring for your function `{s.name}`.")
            elif len(s.body[1:]) == 0:
                out.append("Empty function definition: " + s.name)
            for p in s.args.args:
                if p.arg.endswith("_id"):
                    out.append(f"{s.name}, argument {p.arg}: Parameter names should not end with `_id`. This is too "
                               "'under-the-hood' - prefer to use information that is readily available to the human "
                               "user.")
    return out


EDITS = {"procedural_base": PROCEDURAL_BASE_EDITS, "propose_skill": PROPOSE_EDITS,
         "generate_practice_args": PRACTICE_ARGS_EDITS}

__all__ = ["procedural_base", "procedural_update_single", "procedural_update_multiple", "retry_message",
           "propose_skill", "practice_args", "check_success", "fill_user", "gap_user", "sw_checks", "UPDATE_SYSTEM",
           "PROPOSE_SYSTEM", "PRACTICE_ARGS_SYSTEM", "FILL_SYSTEM", "GAP_SYSTEM", "EDITS", "PromptEditError",
           "output_contract"]
