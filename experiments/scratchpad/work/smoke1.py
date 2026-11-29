import sys, json, threading, time, tempfile
sys.path.insert(0, "cam_live/tests/harness/skills")
from cam_live.contracts import TaskSpec
from cam_live.harness.discord import DiscordExecutor, TOOLS
from cam_live.harness.staging_discord import StagingDiscord, StagingDiscordServer
from es_support import ScopedPolicy, act, make_ctx

srv = StagingDiscordServer(StagingDiscord(rate_limit=(1000, 1.0)))
st = srv.state
tmp = tempfile.mkdtemp()
ex = DiscordExecutor(srv.base_url, guild_id=st.guild_id, secrets={"discord_bot_token": st.token}, state_dir=tmp)
pol = ScopedPolicy(scopes=("x",))
def go(name, args=None, timeout=60):
    a = act(f"discord.{name}", dict(args or {}, guild_id=st.guild_id), scope="x", timeout_s=timeout)
    r = ex.execute(a, make_ctx(pol))
    o = r.observations[0]
    print(f"{name:26s} {r.status:8s} {r.failure_class:20s} {(r.failure_detail or o.text)[:230]}")
    return r
go("get_identity"); go("get_permissions"); go("get_guild_settings")
go("modify_guild", {"name": "renamed"}); go("modify_guild", {"name": "staging guild"})
r = go("create_channel", {"name": "cam-integration-test"}); cid = r.artifacts["channel_id"]
go("get_permissions", {"channel_id": cid})
m = go("send_message", {"channel_id": cid, "content": "hello"}); mid = m.artifacts["message_id"]
go("modify_channel", {"channel_id": cid, "topic": "a topic"})
go("set_channel_permissions", {"channel_id": cid, "role_id": "everyone", "deny": ["SEND_MESSAGES"]})
go("pin_message", {"channel_id": cid, "message_id": mid}); go("unpin_message", {"channel_id": cid, "message_id": mid})
inv = go("create_invite", {"channel_id": cid, "max_age_s": 600, "max_uses": 1}); go("list_invites")
go("delete_invite", {"code": inv.artifacts["invite_code"]})
go("list_roles"); rr = go("create_role", {"name": "cam-integration-test-role"}); rid = rr.artifacts["role_id"]
go("modify_role", {"role_id": rid, "name": "renamed-role", "mentionable": True}); go("delete_role", {"role_id": rid})
go("get_member_events"); st.add_human("zed"); st.add_bot("b"); go("get_member_events")
def later():
    srv.gateway.wait_ready(5); st.add_human("joiner"); st.post_member_message(cid, st.humans()[0], "hi there")
threading.Thread(target=later, daemon=True).start()
r = go("listen_events", {"seconds": 1})
print(json.dumps(r.observations[0].data.get("window"), indent=0)[:1500])
go("get_audit_summary"); go("delete_message", {"channel_id": cid, "message_id": mid}); go("delete_channel", {"channel_id": cid})
print(ex.missing_capabilities())
print(srv.gateway.identify_log, srv.gateway.frames_received, srv.gateway.closes_received)
srv.close()
