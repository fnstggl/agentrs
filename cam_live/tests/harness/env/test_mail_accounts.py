"""CAM's own inbox (harness/mail.py, AgentMail over a mocked transport) and its accounts registry
(harness/accounts.py). No network: the AgentMail API is an httpx.MockTransport, the web stack a substituted fetcher,
the secrets handle a fake with get / store_derived / generate / scrub."""
import fnmatch
import json
import os
import re
import stat
from urllib.parse import parse_qs

import httpx
import pytest

from cam_live.contracts import (ActionSpec, AuthorizationDecision, AuthVerdict, ExecContext, FailureClass, Modality,
                                ResultStatus, SimClock, new_id)
from cam_live.harness.accounts import STATUSES, AccountsExecutor
from cam_live.harness.mail import (API_KEY_DESTINATION, DERIVED_OPERATIONS, DERIVED_TTL_S, EmailExecutor,
                                   is_one_time_link)
from cam_live.harness.web import net

INBOX = "camlive@agentmail.to"
INBOX_API = "https://api.agentmail.to/v0/inboxes/camlive@agentmail.to/"
API_KEY = "am_test_key_9f8e7d6c5b4a"
MID = "<abc123@agentmail.to>"
ENC_MID = "%3Cabc123%40agentmail.to%3E"
TOKEN = "Zx9QpL2mN8vR4tY6wK1sB3dF"
LINK = f"https://accounts.example.com/verify?token={TOKEN}"
HTML_LINK = LINK + "&src=html"
CODE = "482913"
SESSION = "S3ss10nT0k3nABCDEFGHIJKL"
LANDING = f"https://accounts.example.com/welcome?session={SESSION}"
RESOURCES = {"email": {"provider": "agentmail", "inbox": INBOX, "api_key_secret": "agentmail_api_key",
                       "display_name": "Cam Brown"},
             "identity": {"name": "Cam Brown", "email": INBOX}}

MESSAGE = {
    "inbox_id": INBOX, "thread_id": "thr_1", "message_id": MID, "labels": ["received", "unread"],
    "timestamp": "2026-12-01T10:00:00Z", "from": "Example Accounts <no-reply@accounts.example.com>", "to": [INBOX],
    "size": 2048, "updated_at": "2026-12-01T10:00:00Z", "created_at": "2026-12-01T10:00:00Z",
    "subject": f"Your verification code is {CODE}",
    "preview": f"Hi Cam, your verification code is {CODE}. Or confirm your address: {LINK[:40]}",
    "text": (f"Hi Cam,\n\nYour verification code is {CODE}.\nOr open this link to confirm your address:\n{LINK}\n\n"
             f"Read our blog at https://example.com/blog\n"),
    "extracted_text": f"Your verification code is {CODE}.\nOr confirm here: {LINK}",
    "html": (f'<html><head><title>Verify</title><style>p{{color:red}}</style></head><body>'
             f'<p>Your code: <b>{CODE}</b></p><p><a href="{LINK}&amp;src=html">Confirm my address</a></p>'
             f'</body></html>'),
    "attachments": [{"attachment_id": "att_1", "filename": "terms.pdf", "size": 1234, "content_type": "application/pdf"}],
}


class FakeSecrets:
    """A bound executor-side handle: get(name, destination), store_derived, generate, scrub. Releases a stored value
    only for a destination matching one of its bindings, like the authorization service."""

    def __init__(self, can_store=True, can_generate=True):
        self.values = {"agentmail_api_key": API_KEY}
        self.bindings = {"agentmail_api_key": [API_KEY_DESTINATION + "*"]}
        self.gets, self.stored, self.generated, self.released = [], [], [], []
        self.can_store, self.can_generate = can_store, can_generate

    def get(self, name, destination):
        self.gets.append((name, destination))
        if name not in self.values:
            raise PermissionError(f"no secret {name!r}")
        if not any(fnmatch.fnmatchcase(destination, p) for p in self.bindings.get(name, [])):
            raise PermissionError(f"secret {name!r} is not bound to {destination}")
        self.released.append(self.values[name])
        return self.values[name]

    def store_derived(self, name, value, destinations, operations, ttl_s=None):
        if not self.can_store:
            raise PermissionError("this broker cannot store derived values")
        assert re.fullmatch(r"mail\.[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[0-9a-f]{8}", name) and len(name) <= 64
        self.stored.append({"name": name, "value": value, "destinations": list(destinations),
                            "operations": list(operations), "ttl_s": ttl_s})
        self.values[name], self.bindings[name] = value, list(destinations)
        return {"name": name, "destinations": list(destinations)}

    def generate(self, name, destinations, operations, ttl_s=None):
        if not self.can_generate:
            raise PermissionError("the task's signed authorization names no external-presence profile")
        if name in self.values:
            raise PermissionError(f"a secret named {name!r} exists already")
        self.generated.append({"name": name, "destinations": list(destinations), "operations": list(operations),
                               "ttl_s": ttl_s})
        self.values[name], self.bindings[name] = "Gen3rated-Passw0rd!xyz", list(destinations)
        return {"name": name, "destinations": list(destinations), "created_at": 0.0}

    def scrub(self, text):
        for v in self.released:
            text = text.replace(v, "[secret]")
        return text


class Unbound:
    """The environment's handle shape: ``bind(action, decision)`` returns the bound handle."""

    def __init__(self, inner):
        self.inner, self.binds = inner, []

    def bind(self, action, decision):
        self.binds.append((action, decision))
        return self.inner


class Checker:
    """``ExecContext.check``: records every primitive and allows it unless its operation / URL is denied."""

    def __init__(self, deny_ops=(), deny_hosts=()):
        self.ops, self.deny_ops, self.deny_hosts = [], set(deny_ops), list(deny_hosts)

    def __call__(self, op, action):
        self.ops.append((op.op, dict(op.arguments)))
        url = str(op.arguments.get("url", ""))
        if op.op in self.deny_ops or any(h in url for h in self.deny_hosts):
            return AuthorizationDecision(AuthVerdict.DENY, "h", ["destination not allowed"], ["P-DEST"])
        return AuthorizationDecision(AuthVerdict.ALLOW, "h", [], [])


class AgentMail:
    """Mocked AgentMail REST API: records every request."""

    def __init__(self, messages=(MESSAGE,), status=200):
        self.messages = {m["message_id"]: m for m in messages}
        self.requests, self.status = [], status

    def __call__(self, request):
        self.requests.append(request)
        if self.status != 200:
            return httpx.Response(self.status, json={"name": "NotFoundError", "code": "not_found",
                                                     "message": "Message not found"})
        raw = request.url.raw_path.decode().split("?")[0]
        base = "/v0/inboxes/camlive%40agentmail.to"
        assert raw.startswith(base + "/"), raw
        rest = raw[len(base):]
        items = [{k: v for k, v in m.items() if k not in ("text", "html", "extracted_text", "extracted_html")}
                 for m in self.messages.values()]
        if request.method == "GET" and rest == "/messages":
            return httpx.Response(200, json={"count": len(items), "limit": 20, "messages": items,
                                             "next_page_token": "pt_2"})
        if request.method == "GET" and rest == "/messages/search":
            return httpx.Response(200, json={"count": len(items), "messages": items})
        if request.method == "POST" and rest == "/messages/send":
            return httpx.Response(200, json={"message_id": "<new1@agentmail.to>", "thread_id": "thr_new"})
        if request.method == "POST" and rest.endswith("/reply"):
            return httpx.Response(200, json={"message_id": "<new2@agentmail.to>", "thread_id": "thr_1"})
        if request.method == "PATCH" and rest.startswith("/messages/"):
            body = json.loads(request.content)
            labels = [x for x in ["received", "unread"] + body.get("add_labels", [])
                      if x not in body.get("remove_labels", [])]
            return httpx.Response(200, json={"message_id": MID, "labels": labels})
        if request.method == "GET" and rest.startswith("/messages/"):
            from urllib.parse import unquote
            m = self.messages.get(unquote(rest[len("/messages/"):]))
            return httpx.Response(200, json=m) if m else httpx.Response(404, json={"name": "NotFoundError"})
        return httpx.Response(404, json={"name": "NotFoundError"})


PAGE = (b"<html><head><title>Email confirmed</title></head><body><h1>Email confirmed</h1>"
        b"<p>Thanks Cam, your address is confirmed. Your session " + SESSION.encode() + b" is active."
        b" You came from " + LINK.encode() + b".</p><p>Your one-time recovery code is 771234.</p></body></html>")


class Pages:
    """Substitute for net.fetch: every hop is put to ``check`` exactly as the real one does."""

    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def __call__(self, url, *, check, **kw):
        cur, hops = url, []
        for hop in range(6):
            net.check_url(cur)
            check(cur, hop, ["93.184.216.34"])
            self.calls.append(cur)
            p = self.pages.get(cur)
            if p is None:
                raise net.FetchFailed(f"the name of {cur} does not resolve", kind="dns", url=cur)
            if p[0] in (301, 302):
                hops.append(cur)
                cur = p[1]
                continue
            status, ctype, body = p
            return net.Fetched(url=url, final_url=cur, status=status, headers={"content-type": ctype}, body=body,
                               truncated=False, redirects=hops, peer_ip="93.184.216.34")
        raise net.FetchFailed(f"too many redirects (last: {cur})", kind="redirects", url=cur)


def act(op, **args):
    return ActionSpec(action_id=new_id("act"), operation=op, modality=Modality.API, arguments=args)


@pytest.fixture
def mail():
    def make(api=None, secrets=None, checker=None, pages=None, bound=True):
        api = api or AgentMail()
        sec = secrets or FakeSecrets()
        chk = checker or Checker()
        fetcher = Pages(pages if pages is not None else {LINK: (302, LANDING), LANDING: (200, "text/html", PAGE)})
        ex = EmailExecutor.from_resources(RESOURCES, transport=httpx.MockTransport(api), fetcher=fetcher)
        handle = sec if bound else Unbound(sec)
        ctx = ExecContext(clock=SimClock(), check=chk, obs_sink=lambda o: None, secrets=handle,
                          authorization=AuthorizationDecision(AuthVerdict.ALLOW, "h", [], [], grant="g"))

        class M:
            pass
        m = M()
        m.ex, m.api, m.secrets, m.checker, m.ctx, m.fetcher, m.handle = ex, api, sec, chk, ctx, fetcher, handle
        m.run = lambda op, **a: ex.execute(act(op, **a), ctx)

        def ok(op, **a):
            r = m.run(op, **a)
            assert r.status == ResultStatus.OK, (op, r.status, r.failure_class, r.failure_detail)
            return r
        m.ok = ok
        made.append(ex)
        return m
    made = []
    yield make
    for ex in made:
        ex.close()


def dump(result):
    return json.dumps(result.to_dict(), default=str)


REF_RE = r"secret:mail\.[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[0-9a-f]{8}"


# ---- tools and validation ----------------------------------------------------------------------------------------
def test_tools_effects_and_schemas(mail):
    m = mail()
    tools = {t.name: t for t in m.ex.tools()}
    assert sorted(tools) == sorted(["email.list", "email.search", "email.read", "email.send", "email.reply",
                                    "email.mark", "email.open_link"])
    effects = {n: t.side_effects for n, t in tools.items()}
    assert effects == {"email.list": "external_read", "email.search": "external_read", "email.read": "external_read",
                       "email.open_link": "external_read", "email.send": "external_write",
                       "email.reply": "external_write", "email.mark": "external_write"}
    for t in tools.values():
        assert t.modality == Modality.API and t.available
        assert t.arg_schema["additionalProperties"] is False
        assert t.arg_schema["properties"]["inbox"]["type"] == "string" and "inbox" not in t.arg_schema.get("required", [])
    assert tools["email.list"].arg_schema["properties"]["limit"]["maximum"] == 50
    assert tools["email.search"].arg_schema["properties"]["limit"]["maximum"] == 25
    assert EmailExecutor.from_resources({"identity": RESOURCES["identity"]}) is None


def test_validate_refuses_another_inbox_and_bad_arguments(mail):
    m = mail()
    for inbox in (INBOX, INBOX.upper(), INBOX_API, INBOX_API.rstrip("/"), INBOX_API.replace("@", "%40")):
        assert m.ex.validate(act("email.read", message_id=MID, inbox=inbox)) == [], inbox
    for op, args in [("email.list", {}), ("email.search", {"q": "x"}), ("email.read", {"message_id": MID}),
                     ("email.send", {"to": "a@b.example", "subject": "s", "text": "t"}),
                     ("email.reply", {"message_id": MID, "text": "t"}),
                     ("email.mark", {"message_id": MID, "add_labels": ["read"]}),
                     ("email.open_link", {"ref": "secret:mail.example.com.0123abcd"})]:
        errs = m.ex.validate(act(op, inbox="someone-else@agentmail.to", **args))
        assert errs and "only the configured inbox" in errs[0], (op, errs)
        errs = m.ex.validate(act(op, inbox="https://api.agentmail.to/v0/inboxes/other@agentmail.to/", **args))
        assert errs, op
    bad = [("email.list", {"limit": 51}), ("email.search", {"q": "x", "limit": 26}),
           ("email.send", {"to": [f"p{i}@b.example" for i in range(6)], "subject": "s", "text": "t"}),
           ("email.send", {"to": "not-an-address", "subject": "s", "text": "t"}),
           ("email.send", {"to": ["a@b.example", "A@b.example"], "subject": "s", "text": "t"}),
           ("email.mark", {"message_id": MID}), ("email.open_link", {"ref": LINK}),
           ("email.open_link", {"ref": "secret:acct.example.com.1"}), ("email.create_inbox", {})]
    for op, args in bad:
        assert m.ex.validate(act(op, **args)), (op, args)
    r = m.run("email.read", message_id=MID, inbox="other@agentmail.to")
    assert r.status == ResultStatus.FAILED and r.failure_class == FailureClass.INVALID_ARGUMENTS
    assert m.api.requests == [] and m.secrets.gets == []


# ---- request shapes ----------------------------------------------------------------------------------------------
def test_list_request_shape_auth_header_and_primitive(mail):
    m = mail(bound=False)
    r = m.ok("email.list", limit=10, unread_only=True, page_token="pt_1")
    (req,) = m.api.requests
    assert req.method == "GET" and req.url.host == "api.agentmail.to"
    assert req.url.raw_path.decode().split("?")[0] == "/v0/inboxes/camlive%40agentmail.to/messages"
    q = parse_qs(req.url.query.decode())
    assert q == {"limit": ["10"], "labels": ["unread"], "page_token": ["pt_1"]}
    assert req.headers["authorization"] == f"Bearer {API_KEY}"
    assert m.secrets.gets == [("agentmail_api_key", "https://api.agentmail.to/")]
    (action, decision), = m.handle.binds                       # bound to the executing action and its decision
    assert action.operation == "email.list" and decision is m.ctx.authorization
    (op,) = m.checker.ops
    assert op[0] == "email.list" and op[1]["api"] == "https://api.agentmail.to/v0/" and op[1]["method"] == "GET"
    (o,) = r.observations
    assert o.data["count"] == 1 and o.data["next_page_token"] == "pt_2"
    assert o.data["messages"][0]["message_id"] == MID and o.data["messages"][0]["labels"] == ["received", "unread"]
    assert API_KEY not in dump(r)


def test_search_read_send_reply_mark_request_shapes(mail):
    m = mail()
    m.ok("email.search", q="verification", limit=5)
    req = m.api.requests[-1]
    assert req.url.raw_path.decode().split("?")[0] == "/v0/inboxes/camlive%40agentmail.to/messages/search"
    assert parse_qs(req.url.query.decode()) == {"q": ["verification"], "limit": ["5"]}

    m.ok("email.read", message_id=MID)
    req = m.api.requests[-1]
    assert req.method == "GET" and req.url.raw_path.decode() == f"/v0/inboxes/camlive%40agentmail.to/messages/{ENC_MID}"

    r = m.ok("email.send", to="someone@example.org", subject="Hello", text="Hi there")
    req = m.api.requests[-1]
    assert req.method == "POST" and req.url.raw_path.decode() == "/v0/inboxes/camlive%40agentmail.to/messages/send"
    assert json.loads(req.content) == {"to": ["someone@example.org"], "subject": "Hello", "text": "Hi there"}
    assert r.observations[0].data["message_id"] == "<new1@agentmail.to>" and r.artifacts["message_id"]
    m.ok("email.send", to=["a@example.org", "b@example.org"], subject="S", text="T", html="<p>T</p>")
    assert json.loads(m.api.requests[-1].content)["to"] == ["a@example.org", "b@example.org"]
    assert json.loads(m.api.requests[-1].content)["html"] == "<p>T</p>"

    r = m.ok("email.reply", message_id=MID, text="Thanks!")
    req = m.api.requests[-1]
    assert req.method == "POST" and req.url.raw_path.decode().endswith(f"/messages/{ENC_MID}/reply")
    assert json.loads(req.content) == {"text": "Thanks!", "reply_all": False}
    m.ok("email.reply", message_id=MID, text="All", reply_all=True)
    assert json.loads(m.api.requests[-1].content)["reply_all"] is True

    r = m.ok("email.mark", message_id=MID, add_labels=["read"], remove_labels=["unread"])
    req = m.api.requests[-1]
    assert req.method == "PATCH" and req.url.raw_path.decode().endswith(f"/messages/{ENC_MID}")
    assert json.loads(req.content) == {"add_labels": ["read"], "remove_labels": ["unread"]}
    assert r.observations[0].data["labels"] == ["received", "read"] and r.verified is True

    assert all(req.headers["authorization"] == f"Bearer {API_KEY}" for req in m.api.requests)
    sent = [a for op, a in m.checker.ops if op == "email.send"]
    assert sent[0]["to"] == ["someone@example.org"] and sent[0]["text"] == "Hi there"
    assert {op for op, _ in m.checker.ops} == {"email.search", "email.read", "email.send", "email.reply", "email.mark"}


def test_refusals_send_nothing_and_errors_are_classified(mail):
    m = mail(checker=Checker(deny_ops=["email.send"]))
    r = m.run("email.send", to="someone@example.org", subject="Hello", text="Hi")
    assert r.status == ResultStatus.DENIED and m.api.requests == [] and m.secrets.gets == []
    sec = FakeSecrets()
    del sec.values["agentmail_api_key"]
    m = mail(secrets=sec)
    r = m.run("email.list")
    assert r.status == ResultStatus.DENIED and r.failure_class == FailureClass.MISSING_PERMISSION
    assert "agentmail_api_key" in r.failure_detail and m.api.requests == []
    m = mail(api=AgentMail(status=404))
    r = m.run("email.read", message_id="<missing@agentmail.to>")
    assert r.status == ResultStatus.FAILED and "HTTP 404" in r.failure_detail and "not_found" in r.failure_detail


# ---- one-time links and codes ------------------------------------------------------------------------------------
def test_read_withholds_verification_link_and_code_everywhere(mail):
    m = mail()
    r = m.ok("email.read", message_id=MID)
    s = dump(r)
    for raw in (CODE, TOKEN, LINK, HTML_LINK, "verify?token", API_KEY):
        assert raw not in s, raw
    (o,) = r.observations
    msg = o.data["message"]
    assert "https://example.com/blog" in msg["text"]                       # an ordinary link stays
    assert msg["attachments"][0]["filename"] == "terms.pdf" and msg["from"].endswith("<no-reply@accounts.example.com>")
    refs = re.findall(REF_RE, s)
    assert refs
    rows = o.data["withheld"]
    kinds = sorted(r_["kind"] for r_ in rows)
    assert kinds == ["code", "link", "link"]                                # the code, the link, the HTML link
    for row in rows:
        assert row["stored"] and re.fullmatch(REF_RE, row["ref"]) and "[…]" in row["context"]
        assert CODE not in row["context"] and TOKEN not in row["context"]
    code = next(x for x in rows if x["kind"] == "code")
    link = next(x for x in rows if x["kind"] == "link" and x["field"] == "text")
    assert code["domain"] == "accounts.example.com" and code["field"] == "subject"
    assert "verification code is" in code["context"]
    assert link["host"] == "accounts.example.com" and "confirm your address" in link["context"]
    assert code["ref"] in msg["subject"] and link["ref"] in msg["text"] and code["ref"] in msg["text"]
    assert link["ref"] in o.text and "withheld" in o.text
    # stored through the handle, bound as specified
    by_value = {x["value"]: x for x in m.secrets.stored}
    assert set(by_value) == {CODE, LINK, HTML_LINK}
    assert by_value[LINK]["destinations"] == ["https://accounts.example.com/*", "https://*.example.com/*"]
    assert by_value[CODE]["destinations"] == ["https://example.com/*", "https://*.example.com/*"]
    for x in m.secrets.stored:
        assert x["operations"] == list(DERIVED_OPERATIONS) and x["ttl_s"] == DERIVED_TTL_S
        assert "secret:" + x["name"] in s
    assert by_value[LINK]["name"].startswith("mail.accounts.example.com.")
    # nothing withheld reached the primitives either
    assert CODE not in json.dumps(m.checker.ops) and TOKEN not in json.dumps(m.checker.ops)


def test_list_and_search_withhold_subject_and_preview(mail):
    m = mail()
    for op, args in (("email.list", {}), ("email.search", {"q": "verification"})):
        r = m.ok(op, **args)
        s = dump(r)
        assert CODE not in s and TOKEN not in s and LINK[:40] not in s, op
        item = r.observations[0].data["messages"][0]
        assert re.search(REF_RE, item["subject"]) and "[link cut off in the preview withheld]" in item["preview"]
        (row,) = r.observations[0].data["withheld"]
        assert row["kind"] == "code" and row["message_id"] == MID and row["stored"]
    names = {x["name"] for x in m.secrets.stored}
    assert len(names) == 1                                          # the same value, the same reference


def test_unstorable_values_are_still_withheld(mail):
    m = mail(secrets=FakeSecrets(can_store=False))
    r = m.ok("email.read", message_id=MID)
    s = dump(r)
    assert CODE not in s and TOKEN not in s
    assert "[verification link withheld: could not be stored]" in s
    assert "[verification code withheld: could not be stored]" in s
    assert all(not row["stored"] and row["ref"] == "" for row in r.observations[0].data["withheld"])
    assert not re.search(REF_RE, s)


def test_one_time_link_heuristic():
    assert is_one_time_link(LINK) and is_one_time_link("https://x.example/reset/abc")
    assert is_one_time_link("https://x.example/a/" + "Q" * 20)
    assert is_one_time_link("https://x.example/#magic=1") and is_one_time_link("www.x.example/login")
    assert not is_one_time_link("https://example.com/blog") and not is_one_time_link("https://example.com/p/42")


# ---- email.open_link ---------------------------------------------------------------------------------------------
def test_open_link_by_reference_returns_no_url_and_no_value(mail):
    m = mail()
    rows = m.ok("email.read", message_id=MID).observations[0].data["withheld"]
    ref = next(x["ref"] for x in rows if x["kind"] == "link" and x["field"] == "text")
    n_ops = len(m.checker.ops)
    r = m.ok("email.open_link", ref=ref)
    s = dump(r)
    for raw in (LINK, TOKEN, LANDING, SESSION, "verify?token", "771234"):
        assert raw not in s, raw
    (o,) = r.observations
    assert o.data["status"] == 200 and o.data["final_host"] == "accounts.example.com"
    assert o.data["title"] == "Email confirmed" and o.data["redirects"] == 1
    assert "your address is confirmed" in o.data["text"] and len(o.data["text"]) <= 1500
    assert [x["kind"] for x in o.data["withheld"]] == ["code"]        # the page's own one-time code
    # the value was released for the link's host only, and every hop was checked by its origin alone
    assert m.secrets.gets[-1] == (ref[len("secret:"):], "https://accounts.example.com/")
    hops = m.checker.ops[n_ops:]
    assert [h[0] for h in hops] == ["web.fetch", "web.fetch"]
    assert [h[1]["url"] for h in hops] == ["https://accounts.example.com/"] * 2 and hops[1][1]["hop"] == 1
    assert all(h[1]["via"] == "email.open_link" for h in hops)
    assert m.fetcher.calls == [LINK, LANDING]


def test_open_link_refusals(mail):
    m = mail()
    rows = m.ok("email.read", message_id=MID).observations[0].data["withheld"]
    code_ref = next(x["ref"] for x in rows if x["kind"] == "code")
    link_ref = next(x["ref"] for x in rows if x["kind"] == "link" and x["field"] == "text")
    r = m.run("email.open_link", ref=code_ref)
    assert r.status == ResultStatus.FAILED and r.failure_class == FailureClass.INVALID_ARGUMENTS and CODE not in dump(r)
    r = m.run("email.open_link", ref="secret:mail.other.example.0123abcd")
    assert r.status == ResultStatus.DENIED and m.fetcher.calls == []
    m2 = mail(checker=Checker(deny_hosts=["accounts.example.com"]))
    rows = m2.ok("email.read", message_id=MID).observations[0].data["withheld"]
    link_ref = next(x["ref"] for x in rows if x["kind"] == "link" and x["field"] == "text")
    r = m2.run("email.open_link", ref=link_ref)
    assert r.status == ResultStatus.DENIED and m2.fetcher.calls == [] and TOKEN not in dump(r)
    m3 = mail(pages={})
    rows = m3.ok("email.read", message_id=MID).observations[0].data["withheld"]
    link_ref = next(x["ref"] for x in rows if x["kind"] == "link" and x["field"] == "text")
    r = m3.run("email.open_link", ref=link_ref)
    assert r.status == ResultStatus.FAILED and TOKEN not in dump(r) and LINK not in dump(r)
    assert "accounts.example.com" in r.failure_detail


# ---- accounts registry -------------------------------------------------------------------------------------------
@pytest.fixture
def accounts(tmp_path):
    def make(secrets=None, bound=False):
        sec = secrets or FakeSecrets()
        ex = AccountsExecutor.from_resources(RESOURCES, str(tmp_path / "state"))
        ctx = ExecContext(clock=SimClock(), check=Checker(), obs_sink=lambda o: None,
                          secrets=sec if bound else Unbound(sec),
                          authorization=AuthorizationDecision(AuthVerdict.ALLOW, "h", [], [], grant="g"))
        ex.secrets_fake, ex.ctx = sec, ctx
        ex.run = lambda op, **a: ex.execute(act(op, **a), ctx)
        return ex
    return make


def test_accounts_tools(accounts):
    ex = accounts()
    tools = {t.name: t for t in ex.tools()}
    assert {n: t.side_effects for n, t in tools.items()} == {"account.list": "local",
                                                             "account.create_credential": "local",
                                                             "account.update": "local"}
    assert tools["account.create_credential"].arg_schema["properties"]["site"]["pattern"] == "^https://"
    assert all(t.modality == Modality.API for t in tools.values())


def test_create_credential_stores_no_value_and_returns_a_ref(accounts, tmp_path):
    ex = accounts()
    r = ex.run("account.create_credential", site="https://www.example.co.uk/signup", username="cambrown",
               purpose="community forum")
    assert r.status == ResultStatus.OK, r.failure_detail
    (g,) = ex.secrets_fake.generated
    assert g == {"name": "acct.www.example.co.uk.1", "destinations": ["https://www.example.co.uk/*",
                                                                     "https://*.example.co.uk/*"],
                 "operations": ["browser.fill", "visual.type"], "ttl_s": None}
    acc = r.observations[0].data["account"]
    assert acc["credential_ref"] == "secret:acct.www.example.co.uk.1" and acc["status"] == "credential_created"
    assert acc["host"] == "www.example.co.uk" and acc["platform"] == "example.co.uk" and acc["email"] == INBOX
    assert acc["username"] == "cambrown" and acc["capabilities"] == [] and acc["profile_url"] == ""
    password = ex.secrets_fake.values["acct.www.example.co.uk.1"]
    assert password not in dump(r)
    path = tmp_path / "state" / "accounts.json"
    assert password not in path.read_text() and stat.S_IMODE(os.stat(path).st_mode) == 0o600
    r2 = ex.run("account.create_credential", site="https://www.example.co.uk/")
    assert r2.observations[0].data["account"]["credential_ref"] == "secret:acct.www.example.co.uk.2"
    # a name the vault already holds is skipped, never overwritten
    ex.secrets_fake.values["acct.other.example.1"] = "operator-set"
    r3 = ex.run("account.create_credential", site="https://other.example/")
    assert r3.observations[0].data["account"]["credential_ref"] == "secret:acct.other.example.2"
    for bad in ("http://example.com/", "example.com", "https://127.0.0.1/", "https://user:pw@example.com/",
                "https://localhost/"):
        res = ex.run("account.create_credential", site=bad)
        assert res.status == ResultStatus.FAILED and res.failure_class == FailureClass.INVALID_ARGUMENTS, bad
    refused = accounts(secrets=FakeSecrets(can_generate=False))
    res = refused.run("account.create_credential", site="https://example.org/")
    assert res.status == ResultStatus.DENIED and res.failure_class == FailureClass.MISSING_PERMISSION
    assert refused.run("account.list").observations[0].data["accounts"].__len__() == 3     # nothing added


def test_registry_persists_and_update_validates(accounts, tmp_path):
    ex = accounts()
    acc = ex.run("account.create_credential", site="https://forum.example.org/").observations[0].data["account"]
    again = accounts()                                         # a new executor instance on the same state
    listed = again.run("account.list").observations[0]
    assert listed.data["identity"] == {"name": "Cam Brown", "email": INBOX}
    assert [a["account_id"] for a in listed.data["accounts"]] == [acc["account_id"]]
    assert "Cam Brown" in listed.text and acc["credential_ref"] in listed.text
    r = again.run("account.update", account_id=acc["account_id"], status="verification_pending",
                  profile_url="https://forum.example.org/u/cambrown", capabilities=["post", "reply"],
                  restrictions=["new users: 3 posts a day"], notes="registered; waiting for the email")
    assert r.status == ResultStatus.OK, r.failure_detail
    upd = r.observations[0].data["account"]
    assert upd["status"] == "verification_pending" and upd["capabilities"] == ["post", "reply"]
    assert sorted(r.observations[0].data["changed"]) == ["capabilities", "notes", "profile_url", "restrictions",
                                                         "status"]
    third = accounts()
    assert third.accounts()[0]["status"] == "verification_pending"
    assert set(STATUSES) >= {"credential_created", "active", "closed"}
    for args in ({"status": "verified"}, {"notes": "x" * 501}, {"profile_url": "javascript:alert(1)"}, {},
                 {"capabilities": ["x" * 201]}):
        res = third.run("account.update", account_id=acc["account_id"], **args)
        assert res.status == ResultStatus.FAILED and res.failure_class == FailureClass.INVALID_ARGUMENTS, args
    res = third.run("account.update", account_id="acct_missing", status="active")
    assert res.status == ResultStatus.FAILED and "no account" in res.failure_detail
