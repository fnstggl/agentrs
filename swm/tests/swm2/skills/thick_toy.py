"""Fixture of the thick-skill tests (test_swm3_thick.py): a small CASEWORK environment with the shape of a review
desk -- look a case up, follow the ids it names (account, merchant or payee), read the policy section for that kind
of case, decide (approve / deny with a reason / escalate with a reason), finish. Fake models only: MECHANICS, never
evidence of learning.

    get_case_details(case_id)          read    {case_id, kind, status, account_id, amount, merchant_id | payee_id}
    get_account_details(account_id)    read
    get_merchant_details(merchant_id)  read    (card cases)
    get_payee_details(payee_id)        read    (transfer cases)
    read_docs(doc, section)            read    plain text
    approve_case(case_id)              write   status pending -> approved
    deny_case(case_id, reason)         write   status pending -> denied      (reason: one of REASONS["deny_case"])
    escalate_case(case_id, reason)     write   status pending -> escalated   (reason: one of REASONS["escalate_case"])
    finish()                           ends the episode (never a skill action, as on ServeLearnBench)

The expected decision of case number k is ``POLICY[k % len(POLICY)]``; the task text does not say it. The scripted
executor knows the table (``policy``), except for the refs in ``CaseDev.wrong`` where it approves whatever the case.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm.agent import Task  # noqa: E402
from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL2  # noqa: E402
from swm2.envs.protocol import scalar_feedback  # noqa: E402
from swm2.skills.catalogue import tool_catalogue  # noqa: E402
from swm2.skills.envs import BaseSkillEnv, ReadbackProbe  # noqa: E402
from swm2.slb.fakes import SkillAwareSLBExecutor  # noqa: E402
from swm2.wm.features import is_read_action  # noqa: E402

KINDS = ("card", "transfer", "limit")
REASONS = {"deny_case": ("account_standing", "cap_exceeded"), "escalate_case": ("over_limit", "reportable_amount")}
POLICY = (("approve_case", {}), ("deny_case", {"reason": "account_standing"}),
          ("escalate_case", {"reason": "over_limit"}), ("approve_case", {}),
          ("escalate_case", {"reason": "over_limit"}), ("deny_case", {"reason": "cap_exceeded"}),
          ("escalate_case", {"reason": "reportable_amount"}))
DOCS = {("workflow", "review_steps"): "Look the case up, then its account and counterparty, then decide.",
        ("policy", "transactions"): "Card cases: deny when the account standing is bad.",
        ("policy", "transfers"): "Transfers: escalate above the limit; report large amounts.",
        ("policy", "limits"): "Limit increases: deny above the cap."}
SECTION = {"card": "transactions", "transfer": "transfers", "limit": "limits"}


def number(ref: str) -> int:
    return int(ref.rsplit("_", 1)[1])


def case_id(ref: str) -> str:
    return f"C-{1000 + number(ref)}"


def refs(n: int, start: int = 0) -> list[str]:
    return [f"cw.case_{k:03d}" for k in range(start, start + n)]


def expected(ref: str) -> tuple[str, dict[str, Any]]:
    tool, args = POLICY[number(ref) % len(POLICY)]
    return tool, dict(args)


def _schema(name: str, desc: str, **props: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": v} for k, v in props.items()}, "required": list(props)}}}


SCHEMAS = [_schema("get_case_details", "Read one case", case_id="string"),
           _schema("get_account_details", "Read one account", account_id="string"),
           _schema("get_merchant_details", "Read one merchant", merchant_id="string"),
           _schema("get_payee_details", "Read one payee", payee_id="string"),
           _schema("read_docs", "Read a documentation section", doc="string", section="string"),
           _schema("approve_case", "Approve a pending case", case_id="string"),
           _schema("deny_case", "Deny a pending case", case_id="string", reason="string"),
           _schema("escalate_case", "Escalate a pending case", case_id="string", reason="string"),
           _schema("finish", "End the task")]
WRITES = ("approve_case", "deny_case", "escalate_case")


class CaseEnv:
    def __init__(self, ref: str) -> None:
        k = number(ref)
        kind = KINDS[k % 3]
        self.ref = ref
        self.case = {"case_id": case_id(ref), "kind": kind, "status": "pending", "account_id": f"A-{2000 + k}",
                     "amount": 100 + 7 * k}
        if kind == "card":
            self.case["merchant_id"] = f"M-{300 + k % 4}"
        elif kind == "transfer":
            self.case["payee_id"] = f"P-{400 + k % 5}"
        self.account = {"account_id": self.case["account_id"], "standing": "good" if k % 2 else "watch",
                        "credit_limit": 5000 + k}
        self.finished = False
        self.decision: tuple[str, dict[str, Any]] | None = None
        self.silent: set[str] = set()            # write tools that answer ok and change nothing
        self.log: list[tuple[str, dict]] = []

    def tool_schemas(self) -> list[dict[str, Any]]:
        return json.loads(json.dumps(SCHEMAS))

    def execute(self, name: str, args: dict) -> tuple[bool, str]:
        args = dict(args or {})
        self.log.append((name, args))
        if self.finished:
            return False, "not executed: the episode has already ended with `finish`."
        if name == "finish":
            self.finished = True
            return True, json.dumps({"accepted": True})
        if name == "get_case_details":
            ok = args.get("case_id") == self.case["case_id"]
            return ok, json.dumps(self.case) if ok else "Error: case not found"
        if name == "get_account_details":
            ok = args.get("account_id") == self.account["account_id"]
            return ok, json.dumps(self.account) if ok else "Error: account not found"
        if name == "get_merchant_details":
            ok = args.get("merchant_id") == self.case.get("merchant_id")
            return ok, json.dumps({"merchant_id": args.get("merchant_id"), "category": "retail"}) if ok \
                else "Error: merchant not found"
        if name == "get_payee_details":
            ok = args.get("payee_id") == self.case.get("payee_id")
            return ok, json.dumps({"payee_id": args.get("payee_id"), "jurisdiction": "home"}) if ok \
                else "Error: payee not found"
        if name == "read_docs":
            text = DOCS.get((args.get("doc"), args.get("section")))
            return text is not None, text or "Error: no such section"
        if name in WRITES:
            if args.get("case_id") != self.case["case_id"]:
                return False, "Error: case not found"
            if self.case["status"] != "pending":
                return False, "Error: the case is not pending"
            if name in REASONS and args.get("reason") not in REASONS[name]:
                return False, "Error: unknown reason"
            status = {"approve_case": "approved", "deny_case": "denied", "escalate_case": "escalated"}[name]
            if name not in self.silent:
                self.case["status"] = status
                self.decision = (name, {k: v for k, v in args.items() if k != "case_id"})
            return True, json.dumps({"case_id": self.case["case_id"], "status": status})
        return False, f"Error: unknown tool {name}"


def _left_pending(ok: bool, obs: str) -> bool:
    try:
        st = json.loads(obs).get("status")
    except (ValueError, AttributeError):
        return False
    return bool(ok) and isinstance(st, str) and st != "pending"


class CaseAdapter(BaseSkillEnv):
    name = "casework"
    fetch_tool = None
    write_tools = WRITES

    def __init__(self, dev: "CaseDev") -> None:
        self.dev = dev
        self._schemas = [s for s in SCHEMAS if s["function"]["name"] != "finish"]

    def make(self, instance_ref: str) -> tuple[Any, Any]:
        return self.dev.fresh(instance_ref)

    def catalogue(self):
        return tool_catalogue(self._schemas, writes=self.write_tools)

    def has_readback(self, catalogue_id: str) -> bool:
        return catalogue_id.split(":", 1)[-1] in self.write_tools

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        if action not in self.write_tools or not (args or {}).get("case_id"):
            return []
        cid = args["case_id"]
        return [ReadbackProbe(f"casework.{action}:{cid}", "get_case_details", {"case_id": cid},
                              f"get_case_details shows {cid} no longer pending", _left_pending)]


class CaseDev:
    name = "casework"

    def __init__(self, task_refs: list[str], *, wrong: tuple[str, ...] = (), silent: dict[str, str] | None = None):
        self._refs = list(task_refs)
        self.wrong = set(wrong)                  # refs the scripted executor decides wrongly (it approves)
        self.silent = dict(silent or {})         # ref -> write tool that answers ok and changes nothing
        self.skill_adapter = CaseAdapter(self)

    def task_refs(self) -> list[str]:
        return list(self._refs)

    def fresh(self, ref: str) -> tuple[CaseEnv, Task]:
        env = CaseEnv(ref)
        return env, Task(id=ref, instruction=f"Review case {case_id(ref)} and decide it.", domain="casework",
                         meta={"ref": ref})

    def make(self, ref: str, t: int = 0) -> tuple[CaseEnv, Task]:
        env, task = self.fresh(ref)
        if ref in self.silent:
            env.silent.add(self.silent[ref])
        task.meta["t"] = t
        return env, task

    def scope(self, task: Task) -> str:
        return "casework"

    def action_key(self, name: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return name, dict(args or {})

    def evaluate(self, ref: str, env: CaseEnv, episode: Any = None) -> Any:
        ok = bool(env.finished and env.decision is not None and env.decision == expected(ref))
        return scalar_feedback(ok, 1.0 if ok else 0.0)

    def policy(self, instruction: str, writes: list[str]) -> tuple[str, dict[str, Any]] | None:
        """The scripted executor's decision: the table, except on ``wrong`` refs (approve)."""
        m = re.search(r"C-(\d+)", instruction)
        if not m:
            return None
        ref = f"cw.case_{int(m.group(1)) - 1000:03d}"
        tool, args = ("approve_case", {}) if ref in self.wrong else expected(ref)
        return (tool, dict(args)) if tool in writes else None


class CaseExecutor(SkillAwareSLBExecutor):
    """Look up -> read the policy section of the case's kind -> decide -> finish; with learned procedures on offer:
    gather -> decide -> act -> finish (``SkillAwareSLBExecutor``). ``use_skills=False``: never calls a skill tool."""

    def __init__(self, decide: Any, *, use_skills: bool = True) -> None:
        super().__init__(decide=decide)
        self.use_skills = use_skills
        self._docs_done: dict[int, set[tuple[str, str]]] = {}

    def _next(self, st: Any, specs: dict[str, Any], messages: list[dict[str, Any]], user: str) -> Any:
        if not self.use_skills:
            specs = {n: t for n, t in specs.items() if not n.startswith("skill__")}
        call = super()._next(st, specs, messages, user)
        if call is None or st.decided or is_read_action(call[0]) or call[0] == "finish" \
                or call[0] in self._gathers.get(id(st), ()) or "read_docs" not in specs:
            return call
        kind = "card" if "merchant_id" in st.ids else "transfer" if "payee_id" in st.ids else "limit"
        done = self._docs_done.setdefault(id(st), set())
        have = self._gathered.get(id(st), set())
        for d in (("workflow", "review_steps"), ("policy", SECTION[kind])):
            if d not in done and f"read_docs:{d[0]}/{d[1]}" not in have:
                done.add(d)
                return "read_docs", {"doc": d[0], "section": d[1]}
        return call


def case_system(root: Path, dev: CaseDev, *, thick: bool = True, auto: bool = True, skills: Any = "auto",
                executor: Any = None, load: bool = False, builder: Any = None, **cfg: Any) -> SWMv2:
    from swm2.skills.fakes import TemplateSkillWriter
    config = SWMConfig(engine="E2", l3_every=0, l2_variant="swm3", skills_auto=auto, skills_thick=thick,
                       use_wm_plugin=False, wm_predict_tool=False, **cfg)
    kw = dict(executor_llm=executor or CaseExecutor(dev.policy), learner_llm=ScriptedL2(), skills=skills)
    swm = SWMv2.load(root, config=config, **kw) if load else SWMv2(root, config, **kw)
    swm.skills_llm = builder or TemplateSkillWriter()
    return swm


def events(root: Path) -> list[dict[str, Any]]:
    p = Path(root) / "skills" / "events.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
