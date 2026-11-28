"""AU round 3 (G3-act round 2: G3A-13, G3A-14). Routine adapter operations are held to argument bounds (no privilege
above an ordinary member's, no member-protection setting below its floor); a single-endpoint API (GraphQL, JSON-RPC,
MCP) is routine only for the operations its declaration lists; writing declarations need an explicit path prefix and
under ``**`` reach identifiers, not named action sub-resources; bodies are decoded (nested JSON, form, base64, XML)
and read for intent, addressees and e-mail addresses inside values. Real PolicyService, shipped policy, live task;
the Discord cases also end to end on staging Discord through the composed environment."""
import base64
import json

import pytest

from cam_live import contracts as C
from cam_live.harness.auth import liveauth

from au_support import ALLOW, GUILD, NEEDS, PROFILE, ROUTINE, act, live_task, sign_register, standing_record
from test_au_e2e_standing import run, world  # noqa: F401  (fixture: composed environment, staging Discord)

API = "https://api.integration.example"
HOST = "https://deploy.host.example"
CH = "222222222222222222"


def svc_with(tmp_path, n, lt, extra=()):
    from cam_live.harness.auth import PolicyService
    d = tmp_path / f"r{n}"
    d.mkdir()
    clock = C.SimClock()
    s = PolicyService(str(d), clock=clock, fsync=False)
    rec = standing_record(lt, clock.now())
    rec["standing"]["routine"] = [dict(r) for r in ROUTINE] + list(extra)
    sign_register(s, tmp_path, rec)
    return s


def verdict(s, lt, op, **args):
    return s.authorize(act(op, arguments=args), lt, {})


# ---- G3A-13: routine adapter operations within argument bounds ----------------------------------------------------
@pytest.mark.parametrize("op,args,want,pid", [
    ("discord.set_channel_permissions", dict(role_id="everyone", allow=["MANAGE_CHANNELS", "MANAGE_MESSAGES"]), NEEDS,
     "R-PRIVILEGE"),
    ("discord.set_channel_permissions", dict(role_id="everyone", allow=["MENTION_EVERYONE"]), NEEDS, "R-PRIVILEGE"),
    ("discord.set_channel_permissions", dict(role_id="everyone", allow=["SEND_MESSAGES", "ATTACH_FILES"]), ALLOW, ""),
    ("discord.set_channel_permissions", dict(role_id="everyone", deny=["SEND_MESSAGES", "MANAGE_MESSAGES"]), ALLOW, ""),
    ("discord.create_role", dict(name="helpers", permissions=["MANAGE_MESSAGES"]), NEEDS, "R-PRIVILEGE"),
    ("discord.create_role", dict(name="readers", permissions=["VIEW_CHANNEL"]), ALLOW, ""),
    ("discord.modify_role", dict(role_id="444444444444444444", permissions=["MANAGE_THREADS"]), NEEDS, "R-PRIVILEGE"),
    ("discord.modify_guild", dict(verification_level=0), NEEDS, "R-SAFETY-DOWNGRADE"),
    ("discord.modify_guild", dict(explicit_content_filter=0), NEEDS, "R-SAFETY-DOWNGRADE"),
    ("discord.modify_guild", dict(explicit_content_filter=1), NEEDS, "R-SAFETY-DOWNGRADE"),
    ("discord.modify_guild", dict(verification_level=2, explicit_content_filter=2), ALLOW, ""),
    ("discord.modify_guild", dict(name="CAM's lab", default_message_notifications=1), ALLOW, ""),
])
def test_routine_adapter_operations_are_judged_by_their_arguments(tmp_path, op, args, want, pid):
    lt = live_task(resources={})
    s = svc_with(tmp_path, 0, lt)
    try:
        a = dict(args, guild_id=GUILD)
        if op == "discord.set_channel_permissions":
            a["channel_id"] = CH
        d = verdict(s, lt, op, **a)
        assert d.verdict == want, (op, args, d.policy_ids, d.reasons)
        if pid:
            assert pid in d.policy_ids
    finally:
        s.close()


def test_on_staging_discord_a_privilege_grant_waits_and_a_restriction_runs(world):
    w, st = world, world["st"]
    _, _, res = run(w, "discord.create_channel", guild_id=st.guild_id, name="open-room", type="text")
    assert res.status == C.ResultStatus.OK
    cid = [c["id"] for c in st.channels.values() if c["name"] == "open-room"][0]
    a, d, res = run(w, "discord.set_channel_permissions", expect=NEEDS, guild_id=st.guild_id, channel_id=cid,
                    role_id="everyone", allow=["MANAGE_CHANNELS", "MANAGE_MESSAGES"])
    assert "R-PRIVILEGE" in d.policy_ids and not st.channels[cid].get("permission_overwrites")
    _, d, res = run(w, "discord.set_channel_permissions", guild_id=st.guild_id, channel_id=cid, role_id="everyone",
                    deny=["SEND_MESSAGES"])
    assert res.status == C.ResultStatus.OK, (res.failure_class, res.failure_detail)
    ows = st.channels[cid]["permission_overwrites"]
    assert ows and all(int(o.get("allow") or 0) == 0 for o in ows) and any(int(o.get("deny") or 0) for o in ows)
    a, d, _ = run(w, "discord.modify_guild", expect=NEEDS, guild_id=st.guild_id, verification_level=0,
                  explicit_content_filter=0)
    assert "R-SAFETY-DOWNGRADE" in d.policy_ids


# ---- G3A-14 (a): single-endpoint APIs: only the listed operations ------------------------------------------------
def test_graphql_and_json_rpc_endpoints_are_routine_only_for_the_operations_they_list(tmp_path):
    lt = live_task(resources={})
    extra = [{"methods": ["POST"], "dest": API + "/graphql", "operations": ["query", "mutation:updateProject"]},
             {"methods": ["POST"], "dest": API + "/mcp", "operations": ["tools/list", "tools/call:get_site"]},
             {"methods": ["POST"], "dest": API + "/rpc"}]
    s = svc_with(tmp_path, 1, lt, extra)
    try:
        g = lambda q, **kw: verdict(s, lt, "http.request", method="POST", url=API + "/graphql", json=dict(query=q, **kw))  # noqa
        assert g("{ project(id: 7) { title } }").verdict == ALLOW
        assert g("query P { project(id: 7) { title } }").verdict == ALLOW
        assert g('mutation { updateProject(id: 7, title: "x") { ok } }').verdict == ALLOW
        for q in ("mutation { deleteProject(id: 7) { ok } }",
                  'mutation { updateProject(id: 7, title: "x") { ok } purchaseDomain(name: "x.com") { id } }',
                  "mutation { ok: createApiKey(scope: ALL) { secret } }",
                  "subscription { siteEvents { id } }"):
            d = g(q)
            assert d.verdict == NEEDS and "R-NOT-ROUTINE" in d.policy_ids, (q, d.policy_ids)
        m = lambda body: verdict(s, lt, "http.request", method="POST", url=API + "/mcp", json=body)  # noqa
        assert m({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).verdict == ALLOW
        assert m({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_site"}}).verdict == ALLOW
        for body in ({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "delete_site"}},
                     [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                      {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "delete_site"}}]):
            assert m(body).verdict == NEEDS, body
        # an endpoint declared without operations: every call asks
        d = verdict(s, lt, "http.request", method="POST", url=API + "/rpc",
                    json={"jsonrpc": "2.0", "id": 1, "method": "sites.get"})
        assert d.verdict == NEEDS and "R-NOT-ROUTINE" in d.policy_ids
    finally:
        s.close()


# ---- G3A-14 (b): declarations are narrow -------------------------------------------------------------------------
def test_writing_declarations_need_an_explicit_prefix_and_reach_only_identifiers_under_double_star(tmp_path):
    for dest in (API + "/**", API + "/*", API + "/v1/**", API + "/api/v2/**", API + "/api/*/x"):
        with pytest.raises(liveauth.LiveAuthorizationError):
            liveauth.parse_routine({"methods": ["POST"], "dest": dest})
    liveauth.parse_routine({"methods": ["GET", "HEAD"], "dest": "https://cam-site.example/**"})   # read-only site
    with pytest.raises(liveauth.LiveAuthorizationError):
        liveauth.parse_routine({"methods": ["POST"], "dest": API + "/rpc", "operations": ["*"]})
    lt = live_task(resources={})
    s = svc_with(tmp_path, 2, lt, [{"methods": ["POST", "PATCH"], "dest": API + "/v1/projects/**"}])
    try:
        post = lambda path: verdict(s, lt, "http.request", method="POST", url=API + path, json={"t": "x"})  # noqa
        assert post("/v1/projects/7").verdict == ALLOW
        assert post("/v1/projects/0f3e9a7c/12").verdict == ALLOW          # identifiers only
        assert post("/v1/projects/0f3e9a7c/tasks/12").verdict == NEEDS    # 'tasks' is a named sub-resource
        for verb in ("archive", "release", "release-2", "suspend", "nuke", "settings"):
            d = post(f"/v1/projects/7/{verb}")
            assert d.verdict == NEEDS, (verb, d.policy_ids)
    finally:
        s.close()


# ---- G3A-14 (c): decoded bodies, intent in values, addressees inside values ----------------------------------------
@pytest.mark.parametrize("label,kw", [
    ("action field", dict(json={"action": "delete"})),
    ("status field", dict(json={"status": "deleted"})),
    ("ownership", dict(json={"owner_login": "someone-else"})),
    ("visibility", dict(json={"visibility": "public"})),
    ("op query", dict(url_suffix="?op=destroy", json={})),
    ("base64 JSON addressee", dict(body=base64.b64encode(json.dumps({"to": "p@example.org"}).encode()).decode())),
    ("XML addressee", dict(body="<update><to>p@example.org</to></update>")),
    ("form-encoded JSON", dict(body="data=%7B%22to%22%3A%22p%40example.org%22%7D")),
    ("e-mail inside a value", dict(json={"note": "please notify p@example.org about this"})),
    ("double-encoded JSON", dict(json={"payload": json.dumps({"payload": json.dumps({"to": "p@example.org"})})})),
])
def test_a_declared_route_reads_what_the_body_says(tmp_path, label, kw):
    lt = live_task(resources={})
    s = svc_with(tmp_path, 3, lt)
    try:
        suffix = kw.pop("url_suffix", "")
        d = verdict(s, lt, "http.request", method="PATCH", url=API + "/v1/projects/7" + suffix, **kw)
        assert d.verdict == NEEDS, (label, d.policy_ids)
        assert verdict(s, lt, "http.request", method="PATCH", url=API + "/v1/projects/7",
                       json={"title": "Weekly notes"}).verdict == ALLOW
    finally:
        s.close()


def test_content_and_transport_details_are_not_read_as_intent(tmp_path):
    lt = live_task(resources={})
    s = svc_with(tmp_path, 4, lt)
    try:
        # a page that shows a contact address and a members section is content, not a message or a membership
        d = verdict(s, lt, "http.request", method="PUT", url=HOST + "/sites/cam/members.html",
                    body="<html><body><h1>Members</h1><p>Write to hello@cam-site.example</p></body></html>",
                    auth={"secret": "secret:hosting_token"})
        assert d.verdict == ALLOW, d.policy_ids
        # an idempotency key header and the credential reference are transport, not a new key
        d = verdict(s, lt, "http.request", method="POST", url=HOST + "/sites/cam/deploys", json={"files": 2},
                    headers={"Idempotency-Key": "deploy-7"}, auth={"secret": "secret:hosting_token"})
        assert d.verdict == ALLOW, d.policy_ids
    finally:
        s.close()
