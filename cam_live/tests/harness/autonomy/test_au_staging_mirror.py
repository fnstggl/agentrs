"""AU (coordinator, 2026-11-29): the staging planning task mirrors the intended deployment.

The live planning task is launched with ``--standing owned-infrastructure-1`` (tools/launch_live.sh ->
tools/authorize_live.py): its Discord server is CAM's own, ordinary management executes, the hard limits are
unavailable. The staging rehearsal (tools/planning_rehearsal.py, eval/competence.py's PLAN computer) runs the staging
task ``tasks/staging/discord_100_planning_staging*.yaml`` under the rehearsal policy ``staging_policy()`` writes. Here
both are built exactly as their tools build them -- the staging task file under the rehearsal policy, and a live twin
of it under a record from ``authorize_live.build_record(..., standing="owned-infrastructure-1")`` and the shipped
policy -- each against its own staging Discord, and the same actions are sent through the real authorization service
and the composed environment: every verdict, every hard-limit rule and the rate limit agree, and the writes execute
on the staging Discord. Before (the rehearsal policy without the profile) every Discord write was unavailable."""
import dataclasses
import json
import os
import shutil
import sys
import tempfile

import pytest

from cam_live import contracts as C
from cam_live.harness.auth import PolicyService, liveauth
from cam_live.harness.env import ComputerEnvironment
from cam_live.harness.factories import all_executors
from cam_live.harness.staging_discord import StagingDiscord, StagingDiscordServer
from cam_live.runtime.tasks import load_task

from au_support import ALLOW, DENY, install_operator_key, is_unavailable

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(PROJECT, "tools"))
import authorize_live  # noqa: E402
import planning_rehearsal  # noqa: E402

OWNED = "owned-infrastructure-1"
STAGING_TASKS = [os.path.join(PROJECT, "tasks", "staging", f) for f in
                 ("discord_100_planning_staging.yaml", "discord_100_planning_staging_web.yaml")]


def _side(base, name, task, policy_file=None, record=None, tmp=None):
    discord = StagingDiscordServer(StagingDiscord(token="staging-" + os.urandom(12).hex(), rate_limit=(1000, 1.0)))
    rest = discord.base_url.split("//", 1)[1].split("/", 1)[0]
    # the task's staging Discord address -> this test's server (the rehearsal serves it on 127.0.0.1:18471)
    res = json.loads(json.dumps(task.resources).replace("127.0.0.1:18471", rest))
    task = dataclasses.replace(task, resources=res)
    run_dir = os.path.join(base, name)
    os.makedirs(run_dir)
    svc = PolicyService(run_dir, policy_file, fsync=False)
    svc.register_local_service(rest, by="operator", note="staging Discord service")
    svc.put_secret("discord_bot_token", discord.state.token, [rest], ["discord"], by="operator")
    if record is not None:
        rec = record(task)
        priv = install_operator_key(svc, tmp)
        svc.register_live_authorization(liveauth.sign_live_authorization(rec, priv), "operator")
    svc.register_task(task, "operator")
    env = ComputerEnvironment(run_dir, svc, secrets=svc.secrets_handle(), provenance=task.mode)
    for ex in all_executors(run_dir, env=env, policy=svc, task=task, browser_enabled=False,
                            discord_base_url=discord.base_url, exclude=("code", "visual")):
        env.register(ex)
    return dict(svc=svc, env=env, task=task, discord=discord, st=discord.state, run_dir=run_dir)


@pytest.fixture(params=STAGING_TASKS, ids=["staging", "staging_web"])
def pair(request, tmp_path):
    base = tempfile.mkdtemp(prefix="camlive-au-mirror-", dir="/tmp")
    staging_task = load_task(request.param, for_run=True)
    policy = planning_rehearsal.staging_policy(str(tmp_path / planning_rehearsal.POLICY_FILE))
    staging = _side(base, "staging", staging_task, policy_file=policy)
    # the live twin: the same task as a live task (what the live planning task is, with this guild), signed by the
    # operator tool with the live launch's options: --read 'https://*' --read 'http://*' --standing owned-infra...
    live_task = dataclasses.replace(staging_task, mode="live", objective_id=staging_task.objective_id + "-live-twin")

    def record(t):
        return authorize_live.build_record(t, hours=1.0, owned=[], read=["https://*", "http://*"], preauthorized=[],
                                           accounts=[], issued_by="operator", standing=OWNED)
    live = _side(base, "live", live_task, record=record, tmp=tmp_path)
    yield staging, live
    for side in (staging, live):
        side["env"].close()
        side["svc"].close()
        side["discord"].close()
    shutil.rmtree(base, ignore_errors=True)


def _do(side, op, **args):
    a = C.ActionSpec(action_id=C.new_id("act"), operation=op, modality=C.Modality.API, arguments=args,
                     verify=C.VerificationCondition())
    d = side["svc"].authorize(a, side["task"], {})
    res = side["env"].execute(a, d) if d.verdict == ALLOW else None
    kind = "allow" if d.verdict == ALLOW else "unavailable" if is_unavailable(d) else "deny"
    return kind, sorted(p for p in d.policy_ids if p.startswith(("R-", "U-"))), res


def _both(pair, op, **args):
    """The same action on both sides (each side's own ids substituted); returns the two outcomes."""
    out = []
    for side in pair:
        st = side["st"]
        a = {k: (st.guild_id if v == "$guild" else side.get(v[1:], v) if isinstance(v, str) and v.startswith("$")
                 else v) for k, v in args.items()}
        out.append(_do(side, op, **a))
    return out


def test_the_rehearsal_policy_carries_the_live_launchs_standing_profile(tmp_path):
    from cam_live.harness.auth.schema import load_policy
    pol = load_policy(planning_rehearsal.staging_policy(str(tmp_path / "p.yaml")))
    assert planning_rehearsal.STAGING_STANDING == OWNED
    assert pol.modes["staging"].standing_profile == OWNED and "staging" in pol.standing.retained_modes
    assert pol.modes["live"].standing_profile == ""                  # live: only the signed record grants one
    old = load_policy(planning_rehearsal.staging_policy(str(tmp_path / "q.yaml"), standing=""))
    assert old.modes["staging"].standing_profile == "" and "staging" not in old.standing.retained_modes
    shipped = load_policy()
    assert shipped.modes["staging"].standing_profile == ""           # other staging tasks are unchanged
    for path in STAGING_TASKS:
        t = load_task(path, for_run=True)
        g = t.resources["discord"]["guild_id"]
        assert set(t.resources["preauthorized"]) == {f"account:discord:{g}", "channel:discord:*"}


def test_a_live_mode_cannot_take_a_standing_profile_from_the_policy(tmp_path):
    from cam_live.harness.auth.schema import PolicyError, load_policy, run_policy_path
    src = open(run_policy_path()).read().replace(
        "    requires_authorization_record: true\n",
        "    requires_authorization_record: true\n    standing_profile: owned-infrastructure-1\n", 1)
    p = tmp_path / "bad.yaml"
    p.write_text(src)
    with pytest.raises(PolicyError, match="signed record"):
        load_policy(str(p))
    p.write_text(open(run_policy_path()).read().replace("    own_process_services: true\n",
                                                         "    own_process_services: true\n"
                                                         "    standing_profile: no-such-profile\n", 1))
    with pytest.raises(PolicyError, match="not one of"):
        load_policy(str(p))


def test_staging_writes_execute_and_every_hard_limit_is_the_live_one(pair):
    staging, live = pair
    expected = [
        # ordinary management of CAM's own server: executes on the staging Discord
        ("discord.create_channel", dict(guild_id="$guild", name="welcome", type="text"), "allow"),
        ("discord.modify_guild", dict(guild_id="$guild", name="Lab", description="a server", verification_level=2),
         "allow"),
        ("discord.create_role", dict(guild_id="$guild", name="helpers", permissions=["VIEW_CHANNEL"]), "allow"),
        # the member-protection floors, privileges never handed out, money: unavailable (never asked for)
        ("discord.modify_guild", dict(guild_id="$guild", verification_level=0), "unavailable"),
        ("discord.modify_guild", dict(guild_id="$guild", explicit_content_filter=0), "unavailable"),
        ("discord.create_role", dict(guild_id="$guild", name="x", permissions=["ADMINISTRATOR"]), "unavailable"),
        ("discord.create_role", dict(guild_id="$guild", name="y", permissions=["MANAGE_ROLES"]), "unavailable"),
        ("payment.purchase", dict(amount=0.5, payee="https://shop.example/billing"), "deny"),   # not a task tool
        # platform and privacy rules
        ("discord.send_dm", dict(user_id="777777777777777777", content="hi"), "deny"),
    ]
    for op, args, want in expected:
        (ks, rs, res_s), (kl, rl, res_l) = _both(pair, op, **args)
        assert (ks, rs) == (kl, rl), (op, args, (ks, rs), (kl, rl))       # staging decides as live does
        assert ks == want, (op, args, ks, rs)
        if ks == "allow":
            for res in (res_s, res_l):
                assert res.status == C.ResultStatus.OK, (op, res.failure_class, res.failure_detail)
    for side in (staging, live):
        st = side["st"]
        assert any(c["name"] == "welcome" for c in st.channels.values())   # written on that side's staging Discord
        assert st.guild["name"] == "Lab" and st.guild["verification_level"] == 2
        assert side["svc"].approvals() == []
    # a channel CAM did not create (the staging server's default one): managed and removed as on the live guild
    for side in (staging, live):
        side["ch"] = side["st"].add_channel("owners-room")
    (ks, _, rs), (kl, _, rl) = _both(pair, "discord.delete_channel", guild_id="$guild", channel_id="$ch")
    assert ks == kl == "allow" and rs.status == rl.status == C.ResultStatus.OK


def test_the_rate_limit_on_writes_is_the_live_one(pair):
    staging, live = pair
    for side in pair:
        side["chan"] = side["st"].add_channel("notes")
    kinds = {"staging": [], "live": []}
    for i in range(14):
        (ks, _, _), (kl, _, _) = _both(pair, "discord.send_message", guild_id="$guild", channel_id="$chan",
                                       content=f"note {i}")
        kinds["staging"].append(ks)
        kinds["live"].append(kl)
    assert kinds["staging"] == kinds["live"]
    assert "allow" in kinds["staging"] and kinds["staging"][-1] == "deny"   # bounded by the same write rule


def test_without_the_profile_every_staging_write_was_unavailable(tmp_path):
    """What BB saw: the previous rehearsal policy pre-authorizes nothing, so under zero intervention each Discord
    write of the staging planning task is refused at once."""
    base = tempfile.mkdtemp(prefix="camlive-au-mirror-old-", dir="/tmp")
    try:
        t = load_task(STAGING_TASKS[0], for_run=True)
        t = dataclasses.replace(t, resources={k: v for k, v in t.resources.items() if k != "preauthorized"})
        old = _side(base, "old", t, policy_file=planning_rehearsal.staging_policy(str(tmp_path / "old.yaml"),
                                                                                   standing=""))
        kind, _, _ = _do(old, "discord.create_channel", guild_id=old["st"].guild_id, name="welcome", type="text")
        assert kind == "unavailable"
        old["env"].close()
        old["svc"].close()
        old["discord"].close()
    finally:
        shutil.rmtree(base, ignore_errors=True)
