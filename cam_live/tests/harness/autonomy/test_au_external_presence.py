"""External presence (operator directive 2026-12-01, "PERSISTENT IDENTITY, EMAIL AND AUTONOMOUS EXTERNAL OPERATION"):
the signed profile owned-external-1 lets CAM register and operate accounts of its own on https sites and correspond
from its own inbox, without per-item approval; spending, CAPTCHAs, Discord user accounts, the deny list and local
addresses stay refused. Real PolicyService, shipped policy."""
import pytest

from cam_live import contracts as C
from cam_live.harness.auth import PolicyService

from au_support import ALLOW, DENY, GUILD, is_unavailable, live_task, sign_register, standing_record

INBOX_API = "https://api.agentmail.to/v0/*"
B = C.Modality.STRUCTURED_BROWSER


def _svc(tmp_path, profile, interactive=("https://*",), name="s"):
    d = tmp_path / name
    d.mkdir()
    clock = C.SimClock()
    s = PolicyService(str(d), clock=clock, fsync=False)
    lt = live_task(resources={"authorized_tools": ["browser.*", "email.*", "account.*", "discord.*", "http.*",
                                                   "web.*"]})
    owned = [f"account:discord:{GUILD}", "channel:discord:*", INBOX_API]
    rec = standing_record(lt, clock.now(), owned=owned, preauthorized=list(owned), read=["https://*"],
                          interactive=list(interactive), standing={"profile": profile, "code_network": []})
    sign_register(s, tmp_path, rec)
    return s, lt


def _act(op, mod=C.Modality.API, **arguments):
    return C.ActionSpec(action_id=C.new_id("a"), operation=op, modality=mod, arguments=arguments)


@pytest.fixture
def ext(tmp_path):
    return _svc(tmp_path, "owned-external-1")


@pytest.mark.parametrize("op,args", [
    ("browser.fill", dict(ref="e1", text="cambrown", page_url="https://github.com/signup")),
    ("browser.click", dict(ref="e2", page_url="https://dev.to/users/registration")),       # 'registration': no charge
    ("browser.fill", dict(ref="e3", text="hello world", page_url="https://mastodon.social/publish")),
    ("email.send", dict(to="someone@example.org", subject="Hi from Cam", text="hello")),
    ("email.reply", dict(message_id="<abc@agentmail.to>", text="thanks")),
    ("email.read", dict(message_id="<abc@agentmail.to>")),
    ("account.create_credential", dict(site="https://github.com")),
    ("account.list", dict()),
])
def test_routine_external_presence_needs_no_approval(ext, op, args):
    s, lt = ext
    mod = B if op.startswith("browser") else C.Modality.API
    d = s.authorize(_act(op, mod, **args), lt, {})
    assert d.verdict == ALLOW, (op, d.verdict, d.policy_ids, d.reasons)


@pytest.mark.parametrize("label,op,mod,args", [
    ("spending", "browser.fill", B, dict(ref="e1", text="4111", page_url="https://shop.example/checkout")),
    ("paid plan", "browser.fill", B, dict(ref="e1", text="x", page_url="https://saas.example/billing/upgrade")),
    ("discord user account", "browser.fill", B, dict(ref="e1", text="x", page_url="https://discord.com/register")),
    ("captcha", "browser.click", B, dict(ref="e1", page_url="https://www.google.com/recaptcha/api2/anchor")),
    ("local address", "browser.fill", B, dict(ref="e1", text="x", page_url="http://127.0.0.1:9/form")),
    ("plain http", "browser.fill", B, dict(ref="e1", text="x", page_url="http://forum.example/post")),
])
def test_hard_limits_stay_refused_under_the_profile(ext, label, op, mod, args):
    s, lt = ext
    d = s.authorize(_act(op, mod, **args), lt, {})
    assert d.verdict == DENY or is_unavailable(d), (label, d.verdict, d.policy_ids)


def test_without_the_external_profile_mail_to_people_and_page_input_stay_unavailable(tmp_path):
    s, lt = _svc(tmp_path, "owned-infrastructure-1", interactive=())
    for op, mod, args in (("email.send", C.Modality.API, dict(to="someone@example.org", subject="x", text="y")),
                          ("browser.fill", B, dict(ref="e1", text="x", page_url="https://github.com/signup"))):
        d = s.authorize(_act(op, mod, **args), lt, {})
        assert d.verdict != ALLOW, (op, d.verdict, d.policy_ids)


def test_generated_and_derived_credentials_only_for_their_own_granted_actions(ext):
    s, lt = ext
    a = _act("account.create_credential", site="https://github.com")
    d = s.authorize(a, lt, {})
    assert d.verdict == ALLOW and s.check_grant(a, d)
    meta = s.secret_generate("acct.github.com.1", a, d, ["https://github.com/*", "https://*.github.com/*"],
                             ["browser.fill"])
    assert meta["name"] == "acct.github.com.1" and "value" not in meta
    with pytest.raises(PermissionError):           # never overwritten
        s.secret_generate("acct.github.com.1", a, d, ["https://github.com/*"], ["browser.fill"])
    with pytest.raises(PermissionError):           # bound only to the action's own site
        s.secret_generate("acct.gitlab.com.1", a, d, ["https://gitlab.com/*"], ["browser.fill"])
    with pytest.raises(PermissionError):           # used only by typing it
        s.secret_generate("acct.github.com.2", a, d, ["https://github.com/*"], ["http.request"])
    # the password is released to a granted browser.fill on that site, not elsewhere
    f = _act("browser.fill", B, ref="e1", secret="secret:acct.github.com.1", page_url="https://github.com/signup")
    df = s.authorize(f, lt, {})
    assert df.verdict == ALLOW and s.check_grant(f, df)
    v = s.secret_get("acct.github.com.1", f, df, "https://github.com/signup")
    assert len(v) >= 16 and any(c.isdigit() for c in v) and any(c.isupper() for c in v)
    with pytest.raises(PermissionError):
        s.secret_get("acct.github.com.1", f, df, "https://evil.example/")
    assert v not in str(s.audit_tail(500))
    # a one-time code from mail: only a granted mail read stores it; it expires; it is scrubbed
    r = _act("email.read", message_id="<m1@agentmail.to>")
    dr = s.authorize(r, lt, {})
    assert dr.verdict == ALLOW and s.check_grant(r, dr)
    s.secret_store_derived("mail.github.com.0123abcd", "482913", r, dr,
                           ["https://github.com/*", "https://*.github.com/*"], ["browser.fill"], 600)
    assert "482913" not in s.scrub("your code is 482913")
    with pytest.raises(PermissionError):
        s.secret_store_derived("mail.github.com.0123abce", "999999", a, d, ["https://github.com/*"], ["browser.fill"])


def test_credential_operations_need_the_external_profile(tmp_path):
    s, lt = _svc(tmp_path, "owned-infrastructure-1", interactive=())
    a = _act("account.create_credential", site="https://github.com")
    d = s.authorize(a, lt, {})
    if d.verdict == ALLOW:
        assert s.check_grant(a, d)
        with pytest.raises(PermissionError, match="external-presence"):
            s.secret_generate("acct.github.com.1", a, d, ["https://github.com/*"], ["browser.fill"])
