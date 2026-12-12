"""Fixtures for the controller tests: a small three-service workspace, synthetic episode records that go through the
REAL experience pipeline, and scripted executors (no LLM, no API)."""
import json

from swm.agent import Task
from swm2.control.overlay import default_is_read, default_keyer
from swm2.core.fakes import _result
from swm2.envs.protocol import scalar_feedback
from swm2.experience import ExperiencePipeline, build_raw
from swm2.knowledge import Entry, Repository, Scope

MAIL, CHAT, CRM = "https://api.mailbox.test/v1", "https://api.chatter.test/v1", "https://api.fakecrm.test/v1"
ENV, SCOPE = "ws", "ws/quotes"
K_MAIL, K_CHAT = "get_mailbox/v1/messages", "get_chatter/v1/history"
K_ACCOUNTS, K_QUOTE = "get_fakecrm/v1/accounts", "post_fakecrm/v1/quotes"
INSTRUCTION = ("Prepare a discount quote for the account {name}. Follow the current discount policy of the sales "
               "team and reply done when the quote exists.")
NOT_CONNECTED = "No mailbox account is connected to this workspace (no credentials configured for this service)"
TOOLS = [{"type": "function", "function": {
    "name": "api_fetch", "description": "Call a REST endpoint.",
    "parameters": {"type": "object", "properties": {"method": {"type": "string"}, "url": {"type": "string"},
                                                    "params": {"type": "string"}, "body": {"type": "string"}},
                   "required": ["method", "url"]}}}]


def call(method, url, **body):
    a = {"method": method, "url": url}
    if body:
        a["body"] = json.dumps(body)
    return "api_fetch", a


GET_MAIL, GET_CHAT, GET_ACCOUNTS = call("GET", f"{MAIL}/messages"), call("GET", f"{CHAT}/history"), \
    call("GET", f"{CRM}/accounts")


def quote(discount, account="A_1001", **extra):
    return call("POST", f"{CRM}/quotes", account_id=account, discount=discount, **extra)


class Workspace:
    """mailbox (optionally not connected), chatter, fakecrm. The discount policy is readable in the mailbox and in
    the chat history; a quote needs ``account_id`` and ``discount`` (and ``approver`` when ``needs_approver``)."""

    def __init__(self, *, mail_connected=True, needs_approver=False, policy=15, name="Acme"):
        self.mail_connected, self.needs_approver, self.policy, self.name = mail_connected, needs_approver, policy, name
        self.quotes = []
        self.calls = []

    def tool_schemas(self):
        return json.loads(json.dumps(TOOLS))

    def execute(self, name, args):
        self.calls.append((name, dict(args)))
        if name != "api_fetch":
            return False, json.dumps({"error": {"code": 400, "message": f"unknown tool {name}"}})
        method, url = str(args.get("method", "GET")).upper(), str(args.get("url", ""))
        body = json.loads(args["body"]) if args.get("body") else {}
        if url.startswith(MAIL):
            if not self.mail_connected:
                return False, json.dumps({"error": {"code": 401, "message": NOT_CONNECTED}})
            return True, json.dumps({"messages": [{"id": "M_2001", "subject": "Discount policy",
                                                   "body": f"Standard discount is {self.policy} percent."}]})
        if url.startswith(CHAT):
            return True, json.dumps({"messages": [{"id": "C_3001", "channel": "sales",
                                                   "text": f"Reminder: standard discount is {self.policy} percent."}]})
        if url == f"{CRM}/accounts" and method == "GET":
            return True, json.dumps({"records": [{"id": "A_1001", "name": self.name, "tier": "gold"}]})
        if url == f"{CRM}/quotes" and method == "POST":
            if "account_id" not in body:
                return False, json.dumps({"error": {"code": 400, "message": "Missing required field: account_id"}})
            if self.needs_approver and "approver" not in body:
                return False, json.dumps({"error": {"code": 400, "message": "Missing required field: approver"}})
            self.quotes.append(body)
            return True, json.dumps({"id": f"Q_500{len(self.quotes)}", "success": True})
        return False, json.dumps({"error": {"code": 404, "message": "no handler for this route"}})

    def score(self):
        return 1.0 if any(q.get("discount") == self.policy for q in self.quotes) else 0.0


class WorkspaceDev:
    name = ENV
    protocol = {"max_turns": 12, "max_actions": 40, "execute_final_turn": True, "source": "test"}

    def __init__(self, **env_kw):
        self.env_kw = env_kw
        self.envs = {}

    def task_refs(self):
        return ["quote-acme"]

    def make(self, ref, t=0):
        """``quote-<name>`` -> the workspace of that account; ``quote-<name>@nomail`` -> its mailbox not connected."""
        kw = dict(self.env_kw)
        base, _, flag = ref.partition("@")
        kw.setdefault("name", base.split("-", 1)[-1].capitalize())
        if flag == "nomail":
            kw["mail_connected"] = False
        if flag == "approver":
            kw["needs_approver"] = True
        env = Workspace(**kw)
        self.envs[ref] = env
        return env, Task(id=ref, instruction=INSTRUCTION.format(name=env.name), domain="ws", meta={"ref": ref, "t": t})

    def evaluate(self, ref, env, episode=None):
        s = env.score()
        return scalar_feedback(s >= 1.0, s)

    def action_key(self, name, args):
        return default_keyer(name, args)

    @staticmethod
    def is_read(key):
        return default_is_read(key)

    def scope(self, task):
        return SCOPE


# ------------------------------------------------------------------------------------------------ seeding
def step(c, ok=True, obs=None):
    name, args = c
    return {"action": name, "args": args, "ok": ok, "observation": json.dumps(obs if obs is not None else {})}


def raw(n, calls, score, *, name="Acme", scope=SCOPE, instruction=None, env=ENV):
    ev = f"{env}:seed{n:04d}"
    trs = [{**c, "step": i, "source": "llm", "turn": i} for i, c in enumerate(calls)]
    return build_raw(episode_id=ev, env=env, ref=f"seed-{n}", t=n, scope=scope,
                     instruction=instruction or INSTRUCTION.format(name=name), transitions=trs,
                     feedback={"success": score >= 1.0, "score": score, "text": "checked"}, final="done",
                     stopped="final", keyer=default_keyer, is_read=default_is_read)


def mail_run(n, name="Acme", policy=15):
    """A full-score run that read the policy in the mailbox (the quote cites the message, so the read is part of
    the experience's dependency slice)."""
    return raw(n, [step(GET_MAIL, obs={"messages": [{"id": f"M_{2000 + n}", "subject": "Discount policy",
                                                     "body": f"Standard discount is {policy} percent."}]}),
                   step(GET_ACCOUNTS, obs={"records": [{"id": f"A_{1000 + n}", "name": name, "tier": "gold"}]}),
                   step(quote(policy, f"A_{1000 + n}", policy_message=f"M_{2000 + n}"),
                        obs={"id": f"Q_{5000 + n}", "success": True})], 1.0, name=name)


def chat_run(n, name="Acme", policy=15):
    """A full-score run that read the policy in the chat history."""
    return raw(n, [step(GET_CHAT, obs={"messages": [{"id": f"C_{3000 + n}", "channel": "sales",
                                                     "text": f"Reminder: standard discount is {policy} percent."}]}),
                   step(GET_ACCOUNTS, obs={"records": [{"id": f"A_{1000 + n}", "name": name, "tier": "gold"}]}),
                   step(quote(policy, f"A_{1000 + n}", policy_thread=f"C_{3000 + n}"),
                        obs={"id": f"Q_{5000 + n}", "success": True})], 1.0, name=name)


def fix_run(n, name="Acme", policy=15):
    """A full-score run whose quote call failed once (missing approver) and worked with the field added."""
    return raw(n, [step(GET_ACCOUNTS, obs={"records": [{"id": f"A_{1000 + n}", "name": name, "tier": "gold"}]}),
                   step(quote(policy, f"A_{1000 + n}"), ok=False,
                        obs={"error": {"code": 400, "message": "Missing required field: approver"}}),
                   step(quote(policy, f"A_{1000 + n}", approver="lead"), obs={"id": f"Q_{5000 + n}", "success": True})],
               1.0, name=name)


class Store:
    """A system root seeded through the real experience pipeline (knowledge repository + raw records)."""

    def __init__(self, root):
        self.root = root
        kdir = root / "knowledge"
        self.repo = Repository.open(kdir) if (kdir / "repo.json").exists() else Repository.init(kdir)
        self.xp = ExperiencePipeline(root, self.repo, known=lambda ev: True)

    def add(self, *raws):
        for r in raws:
            eid = f"e-{r['episode']}"
            if eid not in self.repo:
                with self.repo.transaction(f"L0 {r['episode']}", t=r["t"], author="learner/L0") as tx:
                    tx.add(Entry(id=eid, kind="episode", status="confirmed", scope=Scope(paths=[r["scope"]]),
                                 brief=f"Episode {r['episode']}", derived_from=[r["feedback"]["id"], r["episode_id"]],
                                 payload_type="swm2.episode/1", payload={"evidence_id": r["episode_id"]},
                                 meta={"score": r["feedback"]["score"], "t": r["t"]}))
            self.xp.record(r)
            self.xp.drain()
        return self

    def entry(self, id, kind, brief, *, status="hypothesis", scope=SCOPE, t=1, **kw):
        with self.repo.transaction(f"add {id}", t=t, author="learner/L2") as tx:
            tx.add(Entry(id=id, kind=kind, status=status, brief=brief, scope=Scope(paths=[scope] if scope else []),
                         **kw))
        return id

    def plans(self):
        from swm2.experience import all_experiences
        return {("mail" if K_MAIL in [s["key"] for s in e.payload["pattern"]] else "chat"): e.id
                for e in all_experiences(self.repo) if e.payload["polarity"] == "positive"}


# ------------------------------------------------------------------------------------------------ executors
class Script:
    """One scripted tool call per turn; a step may be a function of the messages."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.seen = []

    def chat(self, messages, **kw):
        self.seen.append({"messages": [dict(m) for m in messages], "tools": kw.get("tools")})
        if not self.steps:
            return _result("done")
        st = self.steps.pop(0)
        c = st(messages) if callable(st) else st
        return _result("done") if c is None else _result(calls=[c])  # None ends a task (several tasks in one script)


MARKS = (("GET mailbox/v1/messages", "mail"), ("check the mailbox", "mail"),
         ("GET chatter/v1/history", "chat"), ("check the team channel history", "chat"))


def directive(text, last=False):
    """'mail' / 'chat': the policy source named first (or last) in injected text; None when it names none."""
    hits = sorted((text.rfind(m) if last else text.find(m), src) for m, src in MARKS
                  if (text.rfind(m) if last else text.find(m)) >= 0)
    return (hits[-1] if last else hits[0])[1] if hits else None


class LatestOnlyExecutor:
    """An executor with no memory of its own: each turn it reads ONLY the system prompt it was started with and the
    newest tool result (with whatever notes came with it). Policy:

    * the newest result shows the discount policy -> create the quote with it (it cannot remember the value later);
    * else read the policy from the source the newest injected note names; without a note, from the source the
      system prompt names first; without either, from the mailbox;
    * a failed call with no new note is simply repeated (it does not remember having failed)."""

    def __init__(self, use_notes=True):
        self.seen = []
        self.use_notes = use_notes

    def chat(self, messages, **kw):
        self.seen.append({"messages": [dict(m) for m in messages], "tools": kw.get("tools")})
        system = messages[0]["content"]
        last = messages[-1]["content"] if messages[-1]["role"] == "tool" else ""
        result, _, notes = last.partition("[context update]")
        if '"success": true' in result:
            return _result("done")
        if "standard discount is" in result.lower():
            pct = int(result.lower().split("standard discount is")[1].split()[0])
            return _result(calls=[quote(pct)])
        src = (directive(notes, last=True) if self.use_notes else None) or directive(system) or "mail"
        return _result(calls=[GET_MAIL if src == "mail" else GET_CHAT])


def system_prompt(script):
    return script.seen[0]["messages"][0]["content"]


def tool_names(script):
    return [t["function"]["name"] for t in (script.seen[0]["tools"] or [])]


def log_lines(root):
    p = root / "control" / "utilization.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def seed_system(root, runs=("mail", "mail", "chat"), **cfg):
    """A learned system built the real way: SWMv2 runs full-score tasks with a scripted executor, so the raw
    records, the experiences and the checkpoint are the system's own. -> (dev, repo head)."""
    from swm2.core import SWMConfig, SWMv2
    names = ["borealis", "cirrus", "dynamo", "eon", "fjord", "garnet"]
    steps = []
    for kind in runs:
        if kind == "mail":
            steps += [GET_MAIL, GET_ACCOUNTS, quote(15, policy_message="M_2001"), None]
        elif kind == "chat":
            steps += [GET_CHAT, GET_ACCOUNTS, quote(15, policy_thread="C_3001"), None]
        else:
            raise ValueError(kind)
    dev = WorkspaceDev()
    swm = SWMv2(root, SWMConfig(**{"l3_every": 0, "use_knowledge_plugin": False, "wm_predict_tool": False,
                                   "smap_learn": True, **cfg}), executor_llm=Script(steps), is_read=dev.is_read)
    for n, _ in enumerate(runs):
        rec = swm.step(dev, f"quote-{names[n]}")
        assert rec["feedback"]["score"] == 1.0, rec["feedback"]
    swm.close()
    return dev


def system_plans(repo):
    from swm2.experience import all_experiences
    return {("mail" if K_MAIL in [s["key"] for s in e.payload["pattern"]] else "chat"): e.id
            for e in all_experiences(repo) if e.payload["polarity"] == "positive"}
