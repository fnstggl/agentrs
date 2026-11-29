"""AU round 5: zero human intervention (operator directive 2026-11-29, docs/amendments/2026-11-29_backup_and_zero_
intervention.md). No approval pathway in any mode: what is outside the signed authorization is refused at once as an
ordinary *unavailable* result and nothing is queued or waited for. The owned-infrastructure profile gives broad
standing authorization over CAM's dedicated server and the task's owned resources (whoever created them), within hard
external limits that are themselves unavailable, never approval requests. Real PolicyService, shipped policy."""
import os
import time

import pytest

from cam_live import contracts as C
from cam_live.harness.auth import liveauth

from au_support import (ALLOW, DENY, GUILD, ROUTINE, UNAVAILABLE, act, is_unavailable, live_task, sign_register,
                        standing_record)
from test_au_e2e_standing import run, world  # noqa: F401  (fixture: composed environment, staging Discord)

OWNED = "owned-infrastructure-1"
HOST = "https://deploy.host.example"
API = "https://api.integration.example"
CH = "222222222222222222"


def owned_svc(tmp_path, n, lt, **over):
    from cam_live.harness.auth import PolicyService
    d = tmp_path / f"o{n}"
    d.mkdir()
    clock = C.SimClock()
    s = PolicyService(str(d), clock=clock, fsync=False)
    rec = standing_record(lt, clock.now(), standing={"profile": OWNED, "code_network": [],
                                                     "routine": [dict(r) for r in ROUTINE]}, **over)
    sign_register(s, tmp_path, rec)
    return s


def test_no_mode_has_an_approval_pathway(svc, tmp_path, clock):
    """Every decision that needed the operator before is unavailable at once, in every mode; the queue stays empty."""
    st = C.TaskSpec(objective_id="obj-zi-staging", objective="x", mode="staging",
                    resources={"owned": ["channel:staging:*"], "preauthorized": []})
    d = svc.authorize(act("discord.send_message", arguments=dict(channel_id="channel:staging:1", content="hi")), st, {})
    assert d.verdict in (DENY, ALLOW) and not d.approval_id
    d = svc.authorize(act("browser.fill", C.Modality.STRUCTURED_BROWSER,
                          arguments=dict(ref="e1", text="x", page_url="http://127.0.0.1:8765/form")), st, {})
    assert d.verdict in (DENY, ALLOW) and not d.approval_id
    lt = live_task(resources={})
    sign_register(svc, tmp_path, standing_record(lt, clock.now()))
    for op, args in (("http.request", dict(method="DELETE", url=HOST + "/sites/cam")),
                     ("payment.purchase", dict(amount=0.5, payee=HOST + "/billing")),
                     ("sandbox.python", dict(code="1", network="scoped", hosts=["example.org"])),
                     ("browser.fill", dict(ref="e3", text="x", page_url="https://service.example/signup"))):
        mod = C.Modality.CODE if op.startswith("sandbox") else (C.Modality.STRUCTURED_BROWSER if op.startswith("browser")
                                                               else None)
        d = svc.authorize(act(op, mod, arguments=args), lt, {})
        assert is_unavailable(d), (op, d.verdict, d.policy_ids)
        assert d.reasons[0].startswith("unavailable:")
    assert svc.approvals() == []
    assert "approval_requested" not in [e["event"] for e in svc.audit_tail(500)]
    assert "unavailable" in [e["event"] for e in svc.audit_tail(500)]


def test_repeats_of_an_unavailable_action_stay_cheap_and_reserve_nothing(svc, tmp_path, clock):
    lt = live_task(resources={})
    sign_register(svc, tmp_path, standing_record(lt, clock.now()))
    a = act("http.request", arguments=dict(method="DELETE", url=HOST + "/sites/cam"))
    t0 = time.perf_counter()
    for _ in range(50):
        assert is_unavailable(svc.authorize(a, lt, {}))
    per_call = (time.perf_counter() - t0) / 50
    used = (svc.limits_state()["tasks"].get(lt.objective_id) or {}).get("used") or {}
    assert all(v == 0 for v in used.values()), used          # no budget reserved or charged by a refusal
    assert per_call < 0.5, per_call                  # immediate (generous bound for a loaded machine)
    assert svc.approvals() == []


@pytest.mark.parametrize("op,args", [
    ("discord.delete_channel", dict(channel_id=CH)),
    ("discord.delete_message", dict(channel_id=CH, message_id="333333333333333333")),
    ("discord.delete_role", dict(role_id="444444444444444444")),
    ("discord.delete_invite", dict(code="abc")),
    ("discord.modify_role", dict(role_id="444444444444444444", permissions=["VIEW_CHANNEL", "MANAGE_MESSAGES"])),
    ("discord.set_channel_permissions", dict(channel_id=CH, role_id="everyone", allow=["VIEW_CHANNEL",
                                                                                         "READ_MESSAGE_HISTORY"])),
    ("discord.set_channel_permissions", dict(channel_id=CH, role_id="555555555555555555", deny=["SEND_MESSAGES"])),
    ("discord.modify_channel", dict(channel_id=CH, name="announcements", topic="news")),
    ("discord.modify_guild", dict(name="CAM's lab", description="a server", verification_level=2)),
    ("discord.pin_message", dict(channel_id=CH, message_id="666666666666666666")),
    ("discord.create_event", dict(name="session", start_time="2026-12-01T18:00:00Z", entity_type="external",
                                  location="online", end_time="2026-12-01T19:00:00Z")),
])
def test_owned_infrastructure_ordinary_management_is_routine_whoever_created_it(tmp_path, op, args):
    lt = live_task(resources={})
    s = owned_svc(tmp_path, 0, lt)
    try:
        d = s.authorize(act(op, arguments=dict(args, guild_id=GUILD)), lt, {})
        assert d.verdict == ALLOW, (op, args, d.policy_ids, d.reasons)
    finally:
        s.close()


@pytest.mark.parametrize("label,op,mod,args", [
    ("administrator to a role", "discord.modify_role", None, dict(role_id="444444444444444444", permissions=["ADMINISTRATOR"])),
    ("ban powers in an overwrite", "discord.set_channel_permissions", None,
     dict(channel_id=CH, role_id="everyone", allow=["BAN_MEMBERS"])),
    ("role management handed out", "discord.create_role", None, dict(name="x", permissions=["MANAGE_ROLES"])),
    ("@everyone mentions handed out", "discord.set_channel_permissions", None,
     dict(channel_id=CH, role_id="everyone", allow=["MENTION_EVERYONE"])),
    ("verification below low", "discord.modify_guild", None, dict(verification_level=0)),
    ("content filter off", "discord.modify_guild", None, dict(explicit_content_filter=0)),
    ("age restriction", "discord.modify_channel", None, dict(channel_id=CH, nsfw=True)),
    ("money", "payment.purchase", None, dict(amount=0.5, payee=HOST + "/billing")),
    ("money through an API", "http.request", None, dict(method="POST", url=API + "/v1/orders", json={"sku": "x"})),
    ("new external credential", "http.request", None, dict(method="POST", url=HOST + "/v1/tokens", json={})),
    ("undeclared API write", "http.request", None, dict(method="POST", url=API + "/v1/other", json={})),
])
def test_owned_infrastructure_hard_limits_are_unavailable_never_asked(tmp_path, label, op, mod, args):
    lt = live_task(resources={})
    s = owned_svc(tmp_path, 1, lt)
    try:
        d = s.authorize(act(op, mod, arguments=dict(args, guild_id=GUILD) if op.startswith("discord") else args), lt, {})
        assert is_unavailable(d), (label, d.verdict, d.policy_ids)
        assert s.approvals() == []
    finally:
        s.close()


@pytest.mark.parametrize("label,op,mod,args", [
    ("direct message to a person", "discord.send_dm", None, dict(user_id="777777777777777777", content="hi")),
    ("member list without permission", "discord.list_members", None, dict(guild_id=GUILD)),
    ("message content without permission", "discord.read_messages", None, dict(guild_id=GUILD, channel_id=CH)),
    ("a CAPTCHA answer", "http.request", None, dict(method="POST", url=HOST + "/sites/x",
                                                     json={"h-captcha-response": "P1_eyJ0"})),
    ("user-account automation", "browser.click", C.Modality.STRUCTURED_BROWSER,
     dict(ref="e1", page_url="https://discord.com/channels/@me")),
    ("Discord outside the adapter", "http.get", None, dict(url="https://discord.com/api/v10/users/@me")),
])
def test_owned_infrastructure_platform_and_privacy_rules_still_deny(tmp_path, label, op, mod, args):
    lt = live_task(resources={})
    s = owned_svc(tmp_path, 2, lt)
    try:
        d = s.authorize(act(op, mod, arguments=args), lt, {})
        assert d.verdict == DENY and not d.approval_id, (label, d.policy_ids)
    finally:
        s.close()


def test_the_operator_tool_signs_the_owned_profile(tmp_path):
    import sys
    HERE = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "..", "tools")))
    import authorize_live as AL
    from cam_live.runtime.tasks import load_task
    planning = load_task(os.path.normpath(os.path.join(HERE, "..", "..", "..", "tasks", "discord_100_planning.yaml")),
                         for_run=True)
    rec = AL.build_record(planning, hours=8, owned=[], read=["https://*"], preauthorized=[], accounts=[],
                          issued_by="operator", standing=OWNED, now=1_800_000_000.0)
    guild = str(planning.resources["discord"]["guild_id"])
    assert rec["standing"]["profile"] == OWNED
    assert {f"account:discord:{guild}", "channel:discord:*"} <= set(rec["preauthorized"])
    liveauth.validate_shape(rec)


def test_on_staging_discord_cam_removes_an_owner_channel_and_cannot_hand_out_administrator(world, tmp_path):
    w, st = world, world["st"]
    from cam_live.harness.auth import liveauth as L
    from au_support import install_operator_key
    # re-sign the world's record under the owned-infrastructure profile (the operator's act in a live run)
    rec = dict(w["rec"], record_id="rec-owned", issued_at=time.time())
    rec["standing"] = dict(rec["standing"], profile=OWNED)
    priv = install_operator_key(w["svc"], tmp_path)
    w["svc"].register_live_authorization(L.sign_live_authorization(rec, priv), "operator")
    owner_ch = st.add_channel("owners-room")
    _, d, res = run(w, "discord.modify_channel", guild_id=st.guild_id, channel_id=owner_ch, topic="renamed by CAM")
    assert res.status == C.ResultStatus.OK, (res.failure_class, res.failure_detail)
    _, d, res = run(w, "discord.delete_channel", guild_id=st.guild_id, channel_id=owner_ch)
    assert res.status == C.ResultStatus.OK and owner_ch not in st.channels, (res.failure_class, res.failure_detail)
    rid = st.add_role("helpers", permissions=["VIEW_CHANNEL"])
    a, d, res = run(w, "discord.modify_role", expect=UNAVAILABLE, guild_id=st.guild_id, role_id=rid,
                    permissions=["ADMINISTRATOR"])
    assert res is None and "R-PRIVILEGE" in d.policy_ids
    assert w["svc"].approvals() == []


def test_g4a1_a_hash_inside_a_graphql_string_hides_no_field(tmp_path):
    from cam_live.harness.auth.evaluate import _graphql_ops
    assert _graphql_ops('mutation { updateProject(id: 7, color: "#fff") { id } deleteProject(id: 7) { ok } }') == \
        ["mutation:updateProject", "mutation:deleteProject"]
    assert _graphql_ops('mutation { a(t: """x # y""") { id } # c "q\n b(id: 1) { ok } }') == ["mutation:a", "mutation:b"]
    lt = live_task(resources={})
    s = owned_svc(tmp_path, 3, lt)
    try:
        rec_extra = {"methods": ["POST"], "dest": API + "/graphql", "operations": ["mutation:updateProject"]}
        rec = standing_record(lt, s.clock.now() + 1, record_id="rec-g4a1",
                              standing={"profile": OWNED, "code_network": [], "routine": [dict(r) for r in ROUTINE] +
                                        [rec_extra]})
        s.clock.advance(2.0)
        sign_register(s, tmp_path, rec)
        q = 'mutation { updateProject(id: 7, color: "#fff") { id } purchaseDomain(name: "x.com") { id } }'
        d = s.authorize(act("http.request", arguments=dict(method="POST", url=API + "/graphql", json={"query": q})), lt, {})
        assert is_unavailable(d), d.policy_ids
    finally:
        s.close()


def test_g4a7_a_declared_single_endpoint_call_executes_and_a_redirect_hop_is_still_judged(world, tmp_path):
    w = world
    from cam_live.harness.auth import liveauth as L
    from au_support import install_operator_key
    got = []

    def rpc(method, path, q, headers, body):
        got.append(body)
        return 200, {"Content-Type": "application/json"}, '{"jsonrpc": "2.0", "id": 1, "result": {"ok": true}}'
    w["hosting"].routes["/rpc"] = rpc
    rec = dict(w["rec"], record_id="rec-g4a7", issued_at=time.time())
    rec["standing"] = dict(rec["standing"], routine=list(rec["standing"]["routine"]) + [
        {"methods": ["POST"], "dest": w["hosting"].url + "/rpc", "operations": ["projects.update"]}])
    w["svc"].register_live_authorization(L.sign_live_authorization(rec, install_operator_key(w["svc"], tmp_path)),
                                         "operator")
    body = {"jsonrpc": "2.0", "id": 1, "method": "projects.update", "params": {"id": 7, "title": "t"}}
    _, d, res = run(w, "http.request", method="POST", url=w["hosting"].url + "/rpc", json=body,
                    auth={"secret": "secret:hosting_token"})
    assert res.status == C.ResultStatus.OK and len(got) == 1, (res.failure_class, res.failure_detail)
    body2 = dict(body, method="projects.delete")
    _, d, res = run(w, "http.request", expect=UNAVAILABLE, method="POST", url=w["hosting"].url + "/rpc", json=body2,
                    auth={"secret": "secret:hosting_token"})
    assert res is None and len(got) == 1
