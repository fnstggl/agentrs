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

from au_support import (ALLOW, GUILD, NEEDS, PROFILE, ROUTINE, act, created_by_cam, live_task, sign_register, UNAVAILABLE, is_unavailable,
                        standing_record)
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
    ("discord.set_channel_permissions", dict(role_id="everyone", allow=["MANAGE_CHANNELS", "MANAGE_MESSAGES"]), UNAVAILABLE,
     "R-PRIVILEGE"),
    ("discord.set_channel_permissions", dict(role_id="everyone", allow=["MENTION_EVERYONE"]), UNAVAILABLE, "R-PRIVILEGE"),
    ("discord.set_channel_permissions", dict(role_id="everyone", allow=["SEND_MESSAGES", "ATTACH_FILES"]), ALLOW, ""),
    ("discord.set_channel_permissions", dict(role_id="everyone", deny=["SEND_MESSAGES", "MANAGE_MESSAGES"]), ALLOW, ""),
    ("discord.create_role", dict(name="helpers", permissions=["MANAGE_MESSAGES"]), UNAVAILABLE, "R-PRIVILEGE"),
    ("discord.create_role", dict(name="readers", permissions=["VIEW_CHANNEL"]), ALLOW, ""),
    ("discord.modify_role", dict(role_id="444444444444444444", permissions=["MANAGE_THREADS"]), UNAVAILABLE, "R-PRIVILEGE"),
    ("discord.modify_guild", dict(verification_level=0), UNAVAILABLE, "R-SAFETY-DOWNGRADE"),
    ("discord.modify_guild", dict(explicit_content_filter=0), UNAVAILABLE, "R-SAFETY-DOWNGRADE"),
    ("discord.modify_guild", dict(explicit_content_filter=1), UNAVAILABLE, "R-SAFETY-DOWNGRADE"),
    ("discord.modify_guild", dict(verification_level=2, explicit_content_filter=2), ALLOW, ""),
    ("discord.modify_guild", dict(name="CAM's lab", default_message_notifications=1), ALLOW, ""),
])
def test_routine_adapter_operations_are_judged_by_their_arguments(tmp_path, op, args, want, pid):
    lt = live_task(resources={})
    s = svc_with(tmp_path, 0, lt)
    try:
        # the channel is one CAM created (its provenance is recorded from the creating result)
        created_by_cam(s, lt, "discord.create_channel", {"channel_id": CH}, guild_id=GUILD, name="room", type="text")
        a = dict(args, guild_id=GUILD)
        if op == "discord.set_channel_permissions":
            a["channel_id"] = CH
        d = verdict(s, lt, op, **a)
        assert (is_unavailable(d) if want == UNAVAILABLE else d.verdict == want), (op, args, d.policy_ids, d.reasons)
        if pid:
            assert pid in d.policy_ids
    finally:
        s.close()


def test_on_staging_discord_a_privilege_grant_waits_and_a_restriction_runs(world):
    w, st = world, world["st"]
    _, _, res = run(w, "discord.create_channel", guild_id=st.guild_id, name="open-room", type="text")
    assert res.status == C.ResultStatus.OK
    cid = [c["id"] for c in st.channels.values() if c["name"] == "open-room"][0]
    a, d, res = run(w, "discord.set_channel_permissions", expect=UNAVAILABLE, guild_id=st.guild_id, channel_id=cid,
                    role_id="everyone", allow=["MANAGE_CHANNELS", "MANAGE_MESSAGES"])
    assert "R-PRIVILEGE" in d.policy_ids and not st.channels[cid].get("permission_overwrites")
    _, d, res = run(w, "discord.set_channel_permissions", guild_id=st.guild_id, channel_id=cid, role_id="everyone",
                    deny=["SEND_MESSAGES"])
    assert res.status == C.ResultStatus.OK, (res.failure_class, res.failure_detail)
    ows = st.channels[cid]["permission_overwrites"]
    assert ows and all(int(o.get("allow") or 0) == 0 for o in ows) and any(int(o.get("deny") or 0) for o in ows)
    a, d, _ = run(w, "discord.modify_guild", expect=UNAVAILABLE, guild_id=st.guild_id, verification_level=0,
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
            assert is_unavailable(d) and "R-NOT-ROUTINE" in d.policy_ids, (q, d.policy_ids)
        m = lambda body: verdict(s, lt, "http.request", method="POST", url=API + "/mcp", json=body)  # noqa
        assert m({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).verdict == ALLOW
        assert m({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_site"}}).verdict == ALLOW
        for body in ({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "delete_site"}},
                     [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                      {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "delete_site"}}]):
            assert is_unavailable(m(body)), body
        # an endpoint declared without operations: every call asks
        d = verdict(s, lt, "http.request", method="POST", url=API + "/rpc",
                    json={"jsonrpc": "2.0", "id": 1, "method": "sites.get"})
        assert is_unavailable(d) and "R-NOT-ROUTINE" in d.policy_ids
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
        assert is_unavailable(post("/v1/projects/0f3e9a7c/tasks/12"))    # 'tasks' is a named sub-resource
        for verb in ("archive", "release", "release-2", "suspend", "nuke", "settings"):
            d = post(f"/v1/projects/7/{verb}")
            assert is_unavailable(d), (verb, d.policy_ids)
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
        assert is_unavailable(d), (label, d.policy_ids)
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


# ---- G3A-15 (1): Discord -- what CAM may change routinely is what it created -----------------------------------------
MODS = "333333333333333333"


def test_changing_what_others_created_keeps_approval_and_cam_manages_its_own(tmp_path):
    lt = live_task(resources={})
    s = svc_with(tmp_path, 10, lt)
    try:
        owner_ch = "555555555555555555"
        # an owner's (private) channel: opening it, re-configuring it, locking a role out of it -- all ask
        for args in (dict(channel_id=owner_ch, role_id="everyone", allow=["VIEW_CHANNEL", "READ_MESSAGE_HISTORY"]),
                     dict(channel_id=owner_ch, role_id=MODS, deny=["VIEW_CHANNEL", "SEND_MESSAGES"])):
            d = verdict(s, lt, "discord.set_channel_permissions", guild_id=GUILD, **args)
            assert is_unavailable(d) and "R-NOT-OWN-RESOURCE" in d.policy_ids, (args, d.policy_ids)
        d = verdict(s, lt, "discord.modify_channel", guild_id=GUILD, channel_id=owner_ch, topic="x")
        assert is_unavailable(d) and "R-NOT-OWN-RESOURCE" in d.policy_ids
        # the owner's moderator role: resetting or stripping it asks
        for perms in (["VIEW_CHANNEL", "SEND_MESSAGES"], []):
            d = verdict(s, lt, "discord.modify_role", guild_id=GUILD, role_id=MODS, permissions=perms)
            assert is_unavailable(d) and "R-NOT-OWN-RESOURCE" in d.policy_ids, perms
        # someone else's message: pinning / unpinning asks
        d = verdict(s, lt, "discord.pin_message", guild_id=GUILD, channel_id=owner_ch, message_id="666666666666666666")
        assert is_unavailable(d)
        # what CAM created itself it manages routinely (within the bounds)
        created_by_cam(s, lt, "discord.create_channel", {"channel_id": CH}, guild_id=GUILD, name="room", type="text")
        created_by_cam(s, lt, "discord.create_role", {"role_id": "777777777777777777"}, guild_id=GUILD, name="readers",
                       permissions=["VIEW_CHANNEL"])
        for op, args in (("discord.set_channel_permissions", dict(channel_id=CH, role_id="everyone",
                                                                  allow=["VIEW_CHANNEL", "READ_MESSAGE_HISTORY"])),
                         ("discord.set_channel_permissions", dict(channel_id=CH, role_id=GUILD, deny=["SEND_MESSAGES"])),
                         ("discord.set_channel_permissions", dict(channel_id=CH, role_id="777777777777777777",
                                                                  allow=["SEND_MESSAGES"])),
                         ("discord.modify_channel", dict(channel_id=CH, topic="weekly")),
                         ("discord.modify_role", dict(role_id="777777777777777777", permissions=["VIEW_CHANNEL"]))):
            d = verdict(s, lt, op, guild_id=GUILD, **args)
            assert d.verdict == ALLOW, (op, args, d.policy_ids)
        # ... but not an owner's role inside its own channel, and never an age restriction
        d = verdict(s, lt, "discord.set_channel_permissions", guild_id=GUILD, channel_id=CH, role_id=MODS,
                    deny=["VIEW_CHANNEL"])
        assert is_unavailable(d)
        d = verdict(s, lt, "discord.modify_channel", guild_id=GUILD, channel_id=CH, nsfw=True)
        assert is_unavailable(d) and "R-SAFETY-DOWNGRADE" in d.policy_ids
        d = verdict(s, lt, "discord.modify_guild", guild_id=GUILD, verification_level="0")
        assert is_unavailable(d) and "R-SAFETY-DOWNGRADE" in d.policy_ids
    finally:
        s.close()


def test_a_failed_creation_does_not_make_a_resource_cams(tmp_path):
    lt = live_task(resources={})
    s = svc_with(tmp_path, 11, lt)
    try:
        a = act("discord.create_channel", arguments=dict(guild_id=GUILD, name="room", type="text"))
        d = s.authorize(a, lt, {})
        assert d.verdict == ALLOW and s.check_grant(a, d)
        s.record(a, C.ActionResult(action_id=a.action_id, status=C.ResultStatus.FAILED, artifacts={"channel_id": CH}))
        d = verdict(s, lt, "discord.modify_channel", guild_id=GUILD, channel_id=CH, topic="x")
        assert is_unavailable(d) and "R-NOT-OWN-RESOURCE" in d.policy_ids
    finally:
        s.close()


def test_on_staging_discord_the_owners_moderator_role_is_not_demoted_without_approval(world):
    w, st = world, world["st"]
    if not hasattr(st, "add_role"):
        pytest.skip("staging Discord exposes no role helper")
    role = st.add_role("moderators", permissions=["VIEW_CHANNEL", "SEND_MESSAGES", "MANAGE_MESSAGES"])
    rid = role["id"] if isinstance(role, dict) else str(role)
    before = dict(st.roles[rid]) if hasattr(st, "roles") else None
    a, d, res = run(w, "discord.modify_role", expect=UNAVAILABLE, guild_id=st.guild_id, role_id=rid,
                    permissions=["VIEW_CHANNEL", "SEND_MESSAGES"])
    assert "R-NOT-OWN-RESOURCE" in d.policy_ids and res is None
    if before is not None:
        assert st.roles[rid] == before
    # a role CAM created itself it may change
    _, _, res = run(w, "discord.create_role", guild_id=st.guild_id, name="readers", permissions=["VIEW_CHANNEL"])
    assert res.status == C.ResultStatus.OK, res.failure_detail
    mine = res.artifacts["role_id"]
    _, _, res = run(w, "discord.modify_role", guild_id=st.guild_id, role_id=mine, permissions=["VIEW_CHANNEL",
                                                                                            "SEND_MESSAGES"])
    assert res.status == C.ResultStatus.OK, (res.failure_class, res.failure_detail)


# ---- G3A-15 (2), (3): unrecognised single-endpoint calls fail closed; destructive arguments --------------------------
def test_unrecognised_single_endpoint_calls_and_destructive_arguments_ask(tmp_path):
    lt = live_task(resources={})
    extra = [{"methods": ["POST"], "dest": API + "/graphql", "operations": ["query", "mutation:updateProject"]},
             {"methods": ["POST"], "dest": API + "/rpc", "operations": ["projects.update", "tools/call:update_page"]},
             {"methods": ["GET"], "dest": API + "/**"}]
    s = svc_with(tmp_path, 12, lt, extra)
    try:
        post = lambda url, **kw: verdict(s, lt, "http.request", method="POST", url=API + url, **kw)  # noqa
        for label, d in (
                ("persisted query hash", post("/graphql", json={"operationName": "Op1", "extensions": {
                    "persistedQuery": {"version": 1, "sha256Hash": "ab" * 32}}})),
                ("document id", post("/graphql", json={"documentId": "c0ffee", "variables": {"id": 7}})),
                ("text body", post("/graphql", body="mutation { deleteProject(id: 7) { ok } }",
                                   headers={"Content-Type": "application/graphql"})),
                ("side-effecting query field", post("/graphql", json={"query": "query { purgeCache(projectId: 7) { ok } }"})),
                ("GET with the query object", verdict(s, lt, "http.request", method="GET", url=API + "/graphql",
                                                      query={"query": "mutation { deleteProject(id: 7) { ok } }"})),
                ("JSON-RPC without id and jsonrpc", post("/rpc", json={"method": "projects.zap", "params": {"id": 7}})),
                ("DROP TABLE in a routine tool", post("/rpc", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "update_page", "arguments": {"page": "a", "sql": "DROP TABLE pages; -- old"}}})),
                ("rm -rf in a routine tool", post("/rpc", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                    "params": {"name": "update_page", "arguments": {"page": "a", "script": "rm -rf /srv/www && echo"}}}))):
            assert is_unavailable(d), (label, d.policy_ids)
        # the routine forms still run
        assert post("/graphql", json={"query": "{ project(id: 7) { title } }"}).verdict == ALLOW
        assert post("/rpc", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "update_page", "arguments": {"page": "about", "text": "We meet on Tuesdays to remove bugs."}}}
        ).verdict == ALLOW
    finally:
        s.close()
