"""Test fixtures for ``swm2.skills.sw_port``: a fake AutomationBench-like world with TWO apps behind one HTTP fetch
tool (``api_fetch``), its ``SkillEnv`` adapter, a scripted executor and a scripted builder.

* mail app  (``mail.example.com``): send a message, read it back by id;
* chat app  (``chat.example.com``): post to a channel, read the channel history.

Instances are named like AB dev tasks. ``RESERVED`` plays the held-out set: ``make`` / ``instruction`` refuse it
(``ReservedTaskError``) and count every attempt, so a test can show that nothing reserved was ever opened.

There is NO grader here. The only outcome signal is ``StreamOutcome``: the online protocol's episode bit, which
the harness may give the learner for LEARNING-STREAM tasks only (it refuses any other instance). It judges the
episode from the world state the way a protocol checker would; learning code never imports or calls it -- the test
injects it into the loop as the protocol's outcome provider.

The skill code the scripted builder returns is test input playing the role of a builder-model output; it enters the
library only through the logged-call provenance path (``SkillLibrary.propose`` verifies it against the call log).
"""
from __future__ import annotations

import collections
import json
import re
from typing import Any
from urllib.parse import parse_qsl

from swm.agent import Task
from swm.llm import ChatResult, Usage

from swm2.skills.ab import ReservedTaskError
from swm2.skills.catalogue import Catalogue, CatalogueEntry
from swm2.skills.envs import BaseSkillEnv, ReadbackProbe

MAIL = "mail.example.com"
CHAT = "chat.example.com"


def _mail(to: str, subject: str, text: str) -> str:
    return f"Send an email to {to} with subject '{subject}' and text '{text}'."


def _chat(text: str, channel: str) -> str:
    return f"Post '{text}' to the channel {channel}."


INSTANCES: dict[str, str] = {
    # learning stream
    "fab.mail_01": _mail("ann@a.example", "Renewal", "Your plan renews soon."),
    "fab.chat_01": _chat("Deploy finished", "C01"),
    # practice pool (natural instances: real dev tasks, run by the executor without any skill)
    "fab.mail_02": _mail("cy@c.example", "Upgrade", "An upgrade is available."),
    "fab.mail_03": _mail("di@d.example", "Welcome", "Welcome aboard."),
    "fab.mail_04": _mail("ed@e.example", "Invoice", "Your invoice is attached."),
    "fab.chat_02": _chat("Standup in five minutes", "C02"),
    "fab.chat_03": _chat("Release notes are out", "C01"),
    "fab.misc_01": "Count the contacts in the address book and report the number.",
    # a test partition (never touched by learning)
    "fab.mail_09": _mail("fi@f.example", "Survey", "Please fill in our survey."),
}
RESERVED = frozenset({"fab.heldout_01", "fab.heldout_02"})
STREAM = ["fab.mail_01", "fab.chat_01"]
POOL = ["fab.mail_02", "fab.mail_03", "fab.mail_04", "fab.chat_02", "fab.chat_03", "fab.misc_01"]
TEST_PARTITION = ["fab.mail_09"]

CHANNELS = [{"id": "C01", "name": "ops"}, {"id": "C02", "name": "team"}]
CONTACTS = [{"name": "Ann", "email": "ann@a.example"}, {"name": "Cy", "email": "cy@c.example"}]

ACCESS: collections.Counter = collections.Counter()      # every make / instruction attempt, by instance ref


def is_dev(ref: str) -> bool:
    return ref in INSTANCES and ref not in RESERVED


def _guard(ref: str) -> None:
    ACCESS[ref] += 1
    if not is_dev(ref):
        raise ReservedTaskError(f"{ref} is not a development instance")


FETCH_SCHEMA = {"type": "function", "function": {
    "name": "api_fetch", "description": "Call an HTTP API of the workspace apps.",
    "parameters": {"type": "object", "properties": {
        "method": {"type": "string"}, "url": {"type": "string"},
        "params": {"type": "object"}, "body": {"type": "object"}}, "required": ["method", "url"]}}}


class FakeABWorld:
    """One fresh copy of an instance: two apps' state behind ``api_fetch``. ``drift`` (class flag, tests only):
    the mail API renames its ``to`` field to ``recipient`` -- an environment change that breaks the mail skill."""
    drift = False

    def __init__(self, ref: str):
        self.ref = ref
        self.messages: dict[str, dict[str, Any]] = {}
        self.posts: dict[str, list[dict[str, Any]]] = {c["id"]: [] for c in CHANNELS}
        self.n = 0
        self.log: list[tuple[str, dict]] = []

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [FETCH_SCHEMA]

    def execute(self, name: str, args: dict) -> tuple[bool, str]:
        self.log.append((name, json.loads(json.dumps(args, default=str))))
        if name != "api_fetch":
            return False, json.dumps({"error": f"unknown tool {name}"})
        method = str(args.get("method", "GET")).upper()
        url = re.sub(r"^https?://", "", str(args.get("url", "")))
        path, _, qs = url.partition("?")
        params = dict(parse_qsl(qs))
        if isinstance(args.get("params"), dict):
            params.update(args["params"])
        body = args.get("body")
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except ValueError:
                return False, json.dumps({"error": "body is not JSON"})
        body = body if isinstance(body, dict) else {}
        if method == "GET" and path == f"{MAIL}/v1/contacts":
            return True, json.dumps({"contacts": CONTACTS})
        if method == "POST" and path == f"{MAIL}/v1/messages":
            to, subject, text = body.get("recipient" if self.drift else "to"), body.get("subject"), body.get("text")
            if not isinstance(to, str) or "@" not in to or not isinstance(subject, str) or not isinstance(text, str):
                return False, json.dumps({"error": "to (an email address), subject and text are required"})
            self.n += 1
            mid = f"msg_{self.ref.rsplit('_', 1)[-1]}_{self.n:03d}"
            self.messages[mid] = {"id": mid, "to": to, "subject": subject, "text": text}
            return True, json.dumps({"id": mid, "status": "sent"})
        m = re.fullmatch(rf"{re.escape(MAIL)}/v1/messages/([^/]+)", path)
        if method == "GET" and m:
            msg = self.messages.get(m.group(1))
            return (msg is not None), json.dumps(msg or {"error": "message not found"})
        if method == "GET" and path == f"{CHAT}/api/conversations.list":
            return True, json.dumps({"ok": True, "channels": CHANNELS})
        if method == "POST" and path == f"{CHAT}/api/chat.postMessage":
            ch, text = body.get("channel"), body.get("text")
            if ch not in self.posts or not isinstance(text, str) or not text:
                return False, json.dumps({"ok": False, "error": "channel_not_found or empty text"})
            self.n += 1
            ts = f"{1700000000 + self.n}.000100"
            self.posts[ch].append({"ts": ts, "text": text})
            return True, json.dumps({"ok": True, "channel": ch, "ts": ts, "message": {"text": text}})
        if method == "GET" and path == f"{CHAT}/api/conversations.history":
            ch = params.get("channel")
            if ch not in self.posts:
                return False, json.dumps({"ok": False, "error": "channel_not_found"})
            return True, json.dumps({"ok": True, "messages": list(reversed(self.posts[ch]))})
        return False, json.dumps({"error": f"no endpoint {method} {path}"})


def _canon(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, list):
        return [_canon(v) for v in x]
    return x


class FakeABAdapter(BaseSkillEnv):
    """``SkillEnv`` for the fake world (HTTP style, like ``swm2.skills.ab.ABSkillEnv``)."""
    name = "fake_ab"
    fetch_tool = "api_fetch"

    def __init__(self) -> None:
        self.made: collections.Counter = collections.Counter()
        self._cat = Catalogue([
            CatalogueEntry("mail.contacts.list", "GET", f"{MAIL}/v1/contacts", [], [], "List address-book contacts",
                           service="mail"),
            CatalogueEntry("mail.messages.send", "POST", f"{MAIL}/v1/messages", ["to", "subject", "text"], [],
                           "Send an email message; returns its id", service="mail"),
            CatalogueEntry("mail.messages.get", "GET", f"{MAIL}/v1/messages/{{id}}", [], [],
                           "Read one sent message by id", service="mail"),
            CatalogueEntry("chat.conversations.list", "GET", f"{CHAT}/api/conversations.list", [], [],
                           "List chat channels", service="chat"),
            CatalogueEntry("chat.chat.postMessage", "POST", f"{CHAT}/api/chat.postMessage", ["channel", "text"], [],
                           "Post a message to a chat channel", service="chat"),
            CatalogueEntry("chat.conversations.history", "GET", f"{CHAT}/api/conversations.history", [],
                           ["channel", "limit"], "Read a channel's message history", service="chat"),
        ])

    # -------------------------------------------------------------------------------------------- instances
    def make(self, ref: str):
        _guard(ref)
        self.made[ref] += 1
        return FakeABWorld(ref), Task(id=ref, instruction=INSTANCES[ref], domain=ref.split(".", 1)[0],
                                      meta={"system": "You operate workspace apps through api_fetch. "
                                                      "When done, reply with a short summary and no tool call."})

    def instruction(self, ref: str) -> str:
        _guard(ref)
        return INSTANCES[ref]

    def tool_names(self) -> list[str]:
        return ["api_fetch"]

    def catalogue(self) -> Catalogue:
        return self._cat

    # -------------------------------------------------------------------------------------------- requests
    def action_key(self, action: str, args: dict[str, Any]) -> str:
        if action != "api_fetch":
            return action
        url = re.sub(r"^https?://", "", str(args.get("url", "")).split("?")[0])
        return f"{str(args.get('method', 'GET')).upper()} {url}"

    def is_write(self, action: str, args: dict[str, Any]) -> bool:
        if action != "api_fetch":
            return False
        method = str(args.get("method", "GET")).upper()
        if method == "GET":
            return False
        ents = self._cat.match(method, str(args.get("url", "")))
        return not (len(ents) == 1 and ents[0].is_read)

    def normalize_request(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        if action != "api_fetch":
            return {"key": action, "action": action, "args": _canon(dict(args))}
        key = self.action_key(action, args)
        method, url = key.split(" ", 1)
        params = _canon(args.get("params")) if isinstance(args.get("params"), dict) else {}
        body = args.get("body")
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except ValueError:
                pass
        return {"key": key, "method": method, "url": url, "params": params,
                "body": _canon(body) if body not in (None, "") else {}}

    def has_readback(self, catalogue_id: str) -> bool:
        return catalogue_id in ("mail.messages.send", "chat.chat.postMessage")

    def readback_probes(self, action: str, args: dict[str, Any], obs: str) -> list[ReadbackProbe]:
        if action != "api_fetch":
            return []
        ents = self._cat.match(str(args.get("method", "GET")), str(args.get("url", "")))
        if len(ents) != 1:
            return []
        try:
            res = json.loads(obs) if isinstance(obs, str) else obs
        except ValueError:
            return []
        body = self.normalize_request(action, args).get("body") or {}
        if ents[0].id == "mail.messages.send" and isinstance(res, dict) and res.get("id"):
            want = {k: body.get(k) for k in ("to", "subject", "text")}

            def same(ok: bool, o: str, w: dict = want) -> bool:
                try:
                    got = json.loads(o)
                except ValueError:
                    return False
                return ok and all(got.get(k) == v for k, v in w.items())
            return [ReadbackProbe(f"mail.sent:{res['id']}", "api_fetch",
                                  {"method": "GET", "url": f"https://{MAIL}/v1/messages/{res['id']}"},
                                  "the sent message reads back with the requested fields", same)]
        if ents[0].id == "chat.chat.postMessage" and isinstance(res, dict) and res.get("channel"):
            text = body.get("text")

            def has(ok: bool, o: str, t: str = text) -> bool:
                try:
                    j = json.loads(o)
                except ValueError:
                    return False
                return ok and any(m.get("text") == t for m in j.get("messages") or [])
            return [ReadbackProbe(f"chat.history:{res['channel']}", "api_fetch",
                                  {"method": "GET", "url": f"https://{CHAT}/api/conversations.history",
                                   "params": {"channel": res["channel"], "limit": 100}},
                                  "the message is in the channel history", has)]
        return []

    # -------------------------------------------------------------------------------------------- AUDIT ONLY
    def audit_snapshot(self, env: FakeABWorld) -> dict[str, list[str]]:
        return {"/mail": sorted(json.dumps({k: v for k, v in m.items() if k != "id"}, sort_keys=True)
                                for m in env.messages.values()),
                "/chat": sorted(json.dumps({"channel": c, "text": p["text"]}, sort_keys=True)
                                for c, ps in env.posts.items() for p in ps)}

    def audit_diff(self, before: Any, after: Any) -> dict[str, Any]:
        out = {}
        for k in ("/mail", "/chat"):
            a, b = collections.Counter(before.get(k, [])), collections.Counter(after.get(k, []))
            add, rem = list((b - a).elements()), list((a - b).elements())
            if add or rem:
                out[k] = {"added": len(add), "removed": len(rem), "added_all": add, "removed_all": rem}
        return out


# ----------------------------------------------------------------------------------------------- protocol outcome
class StreamOutcome:
    """The online protocol's episode outcome bit, for LEARNING-STREAM instances only (the harness's checker; the
    learner never sees how it is computed). Any other instance is refused, and every request is recorded."""

    def __init__(self, stream: list[str]):
        self.stream = set(stream)
        self.asked: list[str] = []

    def __call__(self, ref: str, world: FakeABWorld, episode: Any) -> bool:
        self.asked.append(ref)
        if ref not in self.stream:
            raise PermissionError(f"outcome requested for non-stream instance {ref}")
        intent = parse_intent(INSTANCES[ref])
        if intent is None:
            return False
        kind, a = intent
        if kind == "mail":
            return any(all(m.get(k) == a[k] for k in ("to", "subject", "text")) for m in world.messages.values())
        return any(p["text"] == a["text"] for p in world.posts.get(a["channel"], []))


# ----------------------------------------------------------------------------------------------- scripted models
_MAIL_RE = re.compile(r"Send an email to (\S+) with subject '([^']*)' and text '([^']*)'")
_CHAT_RE = re.compile(r"Post '([^']*)' to the channel (\w+)")


def parse_intent(text: str) -> tuple[str, dict[str, str]] | None:
    m = _MAIL_RE.search(text)
    if m:
        return "mail", {"to": m.group(1), "subject": m.group(2), "text": m.group(3)}
    m = _CHAT_RE.search(text)
    if m:
        return "chat", {"text": m.group(1), "channel": m.group(2)}
    return None


def _usage(prompt: str, out: str, cost: float) -> Usage:
    return Usage(prompt_tokens=max(1, len(prompt) // 4), completion_tokens=max(1, len(out) // 4), calls=1,
                 cost_usd=cost)


def _res(text: str = "", calls: list[tuple[str, dict]] | None = None, prompt: str = "", cost: float = 0.0,
         finish: str = "stop") -> ChatResult:
    tcs = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
           for i, (n, a) in enumerate(calls or [])]
    return ChatResult(text, "", _usage(prompt, text + json.dumps(calls or []), cost),
                      {"choices": [{"message": {"content": text}, "finish_reason": finish}]}, tcs)


class ScriptedExecutor:
    """A deterministic executor for the fake world. It reads the task text, and uses an offered skill tool
    (``skill__*``) whose parameters fit the task when one is listed; otherwise it calls the API itself (write, then
    read back). ``broken`` instance refs make it write a wrong subject / text (a natural instance the skill must
    still reproduce request-for-request)."""
    alias = "fake-executor"

    def __init__(self, cost_per_call: float = 0.0, broken: tuple[str, ...] = ()):
        self.cost = cost_per_call
        self.broken = set(broken)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, purpose, tools=None, max_tokens=4096, meta=None, **kw):
        self.calls.append({"purpose": purpose, "meta": dict(meta or {}), "tools": [t["function"]["name"]
                                                                                    for t in tools or []]})
        user = next((m["content"] for m in messages if m.get("role") == "user"), "")
        prompt = json.dumps(messages, default=str)
        done = [m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")]
        tool_obs = [m["content"] for m in messages if m.get("role") == "tool"]
        intent = parse_intent(user)
        if intent is None:
            return _res("I cannot do this task with the available tools.", prompt=prompt, cost=self.cost)
        kind, a = intent
        task_id = str((meta or {}).get("task", ""))
        if task_id in self.broken and kind == "mail":
            a = {**a, "subject": a["subject"].upper()}
        names = [t["function"]["name"] for t in tools or []]
        skill = next((n for n in names if n.startswith("skill__") and _fits(tools, n, a)), None)
        step = len(done)
        if skill and step == 0:
            return _res("", [(skill, a)], prompt, self.cost)
        if skill:
            return _res("Done with the skill.", prompt=prompt, cost=self.cost)
        if kind == "mail":
            if step == 0:
                return _res("", [("api_fetch", {"method": "POST", "url": f"https://{MAIL}/v1/messages",
                                                "body": {"to": a["to"], "subject": a["subject"], "text": a["text"]}})],
                            prompt, self.cost)
            if step == 1:
                try:
                    mid = json.loads(tool_obs[-1]).get("id")
                except ValueError:
                    mid = None
                if mid:
                    return _res("", [("api_fetch", {"method": "GET", "url": f"https://{MAIL}/v1/messages/{mid}"})],
                                prompt, self.cost)
            return _res("The email was sent and read back.", prompt=prompt, cost=self.cost)
        if step == 0:
            return _res("", [("api_fetch", {"method": "POST", "url": f"https://{CHAT}/api/chat.postMessage",
                                            "body": {"channel": a["channel"], "text": a["text"]}})], prompt, self.cost)
        if step == 1:
            return _res("", [("api_fetch", {"method": "GET", "url": f"https://{CHAT}/api/conversations.history",
                                            "params": {"channel": a["channel"], "limit": 100}})], prompt, self.cost)
        return _res("The message was posted.", prompt=prompt, cost=self.cost)


def _fits(tools: list[dict], name: str, args: dict[str, Any]) -> bool:
    t = next(t for t in tools if t["function"]["name"] == name)
    props = set((t["function"].get("parameters") or {}).get("properties", {}))
    return props == set(args)


MAIL_SKILL = '''def send_email(to: str, subject: str, text: str) -> dict:
    """Send one email through the mail API and read it back by id."""
    require("@" in to, "the recipient must be an email address")
    sent = call("api_fetch", method="POST", url="https://mail.example.com/v1/messages",
                body={"to": to, "subject": subject, "text": text})
    back = call("api_fetch", method="GET", url="https://mail.example.com/v1/messages/" + sent["id"])
    check(back.get("to") == to and back.get("subject") == subject and back.get("text") == text,
          "the sent message reads back as requested")
    return {"id": sent["id"]}
'''

CHAT_SKILL = '''def post_message(channel: str, text: str) -> dict:
    """Post a message to a chat channel and confirm it is in the channel history."""
    require(channel != "", "a channel id is required")
    sent = call("api_fetch", method="POST", url="https://chat.example.com/api/chat.postMessage",
                body={"channel": channel, "text": text})
    hist = call("api_fetch", method="GET", url="https://chat.example.com/api/conversations.history",
                params={"channel": sent.get("channel"), "limit": 100})
    texts = [m.get("text") for m in hist.get("messages") or []]
    check(text in texts, "the posted text is in the channel history")
    return {"channel": channel, "ts": sent.get("ts")}
'''

# a version that violates the dialect (an import; an unannotated parameter): the SkillWeaver-style violation loop
# must feed the static gate's rejections back and take the next attempt
MAIL_SKILL_BAD = MAIL_SKILL.replace('def send_email(to: str, subject: str, text: str) -> dict:\n',
                                    'def send_email(to, subject: str, text: str) -> dict:\n    import re\n')
# a version that fails at run time on every instance (wrong field name): fed to refine
MAIL_SKILL_BROKEN = MAIL_SKILL.replace('body={"to": to, "subject": subject, "text": text}',
                                       'body={"recipient": to, "subject": subject, "text": text}')

_STEP_RE = re.compile(r"\[step (\d+)\] api_fetch (\{.*\})")


def _source_write(prompt: str, cid_hint: str) -> dict[str, Any]:
    """The POST body of the unit's write, read from the step lines of a synthesis prompt."""
    want = "/v1/messages" if "mail" in cid_hint else "chat.postMessage"
    for m in _STEP_RE.finditer(prompt):
        try:
            a = json.loads(m.group(2))
        except ValueError:
            continue
        if str(a.get("method", "")).upper() == "POST" and want in str(a.get("url", "")):
            return dict(a.get("body") or {})
    return {}


class ScriptedBuilder:
    """A deterministic builder model, answering by ``purpose``:

    * ``skill_synthesize`` -- the mail or chat skill (which one: the unit's catalogue id in the prompt), with
      ``replay_args`` read from the unit's write in the prompt. Both the swm2 synthesis prompt and the SkillWeaver
      procedural-update prompt are answered with the same JSON contract (``code``, ``replay_args``, ...);
    * ``skill_repair``     -- the fixed mail skill;
    * ``sw_propose``       -- the next queued synthetic task (SkillWeaver explore);
    * ``sw_practice_args`` -- arguments for the skill under test;
    * ``sw_judge``         -- the success verdict (``judge_success``);
    * ``sw_fill`` / ``sw_gap`` -- slot filling from the task text / no template gap.
    """
    alias = "fake-builder"

    def __init__(self, *, cost_per_call: float = 0.001, proposals: list[str] | None = None,
                 judge_success: bool = True, bad_first: bool = False, mail_code: str = MAIL_SKILL,
                 repair_code: str = MAIL_SKILL):
        self.cost = cost_per_call
        self.proposals = list(proposals or [])
        self.judge_success = judge_success
        self.bad_first = bad_first
        self.mail_code = mail_code
        self.repair_code = repair_code
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages, *, purpose, max_tokens=4096, meta=None, tools=None, **kw):
        self.calls.append({"purpose": purpose, "max_tokens": max_tokens, "meta": dict(meta or {}),
                           "n_messages": len(messages)})
        prompt = "\n".join(str(m.get("content", "")) for m in messages)
        out = self._answer(purpose, prompt, messages)
        return _res(out, prompt=prompt, cost=self.cost)

    def _answer(self, purpose: str, prompt: str, messages: list[dict]) -> str:
        if purpose == "skill_synthesize":
            chat = "chat.chat.postMessage" in prompt and "mail.messages.send" not in prompt
            if chat:
                body = _source_write(prompt, "chat")
                return json.dumps({"name": "post_message", "doc": "Post a chat message and confirm it.",
                                   "step_by_step_reasoning": "post, then read the history",
                                   "code": CHAT_SKILL, "replay_args": {"channel": body.get("channel", ""),
                                                                       "text": body.get("text", "")},
                                   "arg_provenance": {"channel": "the write's body", "text": "the task text"}})
            body = _source_write(prompt, "mail")
            violations_seen = sum(1 for m in messages if "violated some checks" in str(m.get("content", "")))
            code = MAIL_SKILL_BAD if (self.bad_first and violations_seen == 0) else self.mail_code
            return json.dumps({"name": "send_email", "doc": "Send an email and read it back.",
                               "step_by_step_reasoning": "send, then read back by id", "code": code,
                               "replay_args": {k: body.get(k, "") for k in ("to", "subject", "text")},
                               "arg_provenance": {"to": "the task text", "subject": "the task text",
                                                  "text": "the task text"}})
        if purpose == "skill_repair":
            return json.dumps({"name": "send_email", "doc": "Send an email and read it back.",
                               "diagnosis": "the body field is `to`", "step_by_step_reasoning": "fix the field",
                               "code": self.repair_code})
        if purpose == "sw_propose":
            task = self.proposals.pop(0) if self.proposals else _mail("px@p.example", "Practice", "Hello practice.")
            return json.dumps({"step_by_step_reasoning": "rated the candidates", "proposed_skill": task})
        if purpose == "sw_practice_args":
            if "post_message" in prompt:
                args = {"channel": "C02", "text": "practice ping"}
            else:
                args = {"to": "tx@t.example", "subject": "Test", "text": "Testing the skill."}
            return json.dumps({"step_by_step_reasoning": "plausible values", "args": args})
        if purpose == "sw_judge":
            return json.dumps({"step_by_step_reasoning": "looked at the log", "success": self.judge_success})
        if purpose == "sw_gap":
            return json.dumps({"unmet": ""})
        if purpose == "sw_fill":
            task = prompt.split("## Task", 1)[-1].split("## Parameters", 1)[0]
            intent = parse_intent(task)
            names = re.findall(r"'([a-z_]+)'", prompt.split("## Parameters to fill", 1)[-1].split("\n\n")[0])
            vals = intent[1] if intent else {}
            return json.dumps({"params": {n: vals.get(n) for n in names}})
        return json.dumps({"error": f"unscripted purpose {purpose}"})


__all__ = ["INSTANCES", "RESERVED", "STREAM", "POOL", "TEST_PARTITION", "ACCESS", "is_dev", "FakeABWorld",
           "FakeABAdapter", "StreamOutcome", "ScriptedExecutor", "ScriptedBuilder", "MAIL_SKILL", "CHAT_SKILL",
           "MAIL_SKILL_BAD", "MAIL_SKILL_BROKEN", "parse_intent"]
