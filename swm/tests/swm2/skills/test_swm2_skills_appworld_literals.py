"""AppWorld regressions for the skills pipeline (coordinator items 3 and 4; review fix 4).

Uses the RECORDED gold-replay traces of the AppWorld team (``tests/swm2/appworld/_privileged_gold.py`` writes them to
``/home/user/swm_ext/p2_appworld/traces/gold_mechanics/gold_mechanics.jsonl``; development tasks only). They are read
at run time from outside the repository; no AppWorld data is stored in this file or anywhere in the repo. They are
MECHANICS fixtures: they never feed a learner, and the skills below are analyst fixtures, never counted as learned.

* item 3 / fix 4: on AppWorld every value the agent copies from an observation is also typed into a request, so the
  old ranking (agent-typed text beat observed text) never held memorised instance data. Literal origin is now
  step-aware: the earliest source wins.
* item 4: the adapter replaces access tokens by the account they authorise; the data-flow slice must still link a
  write to the login that produced its token (through the account).

    cd /home/user/agentrs && PYTHONPATH=swm/src /home/user/swm_ext/venvs/swm/bin/python -m pytest -q \\
        swm/tests/swm2/skills/test_swm2_skills_appworld_literals.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
TRACES = Path("/home/user/swm_ext/p2_appworld/traces/gold_mechanics/gold_mechanics.jsonl")
pytestmark = pytest.mark.skipif(not TRACES.exists(), reason="recorded AppWorld gold traces absent")

aw = pytest.importorskip("swm2.appworld.skills_adapter")

from swm2.skills import discover, static_gate  # noqa: E402
from swm2.skills.capture import TraceStore  # noqa: E402
from swm2.skills.discovery import classify_literals, leaves  # noqa: E402


@pytest.fixture(scope="module")
def data():
    try:
        ad = aw.AppWorldSkillEnv()
        ad.catalogue()
    except Exception as e:  # noqa: BLE001 -- API docs not installed here
        pytest.skip(f"AppWorld API docs unavailable: {e}")
    store = TraceStore.load(TRACES)
    units = discover(store.all(), ad)
    u = next(u for u in units if u.catalogue_id == "tool:venmo.create_transaction")
    return ad, store, units, u, store.get(u.trace_id)


def _obs_values(obs: str) -> list[str]:
    try:
        j = json.loads(obs)
    except ValueError:
        return [obs.lower()]
    return [str(x).lower() for _, x in leaves(j) if isinstance(x, (str, int, float))]


def _first_steps(trace, value: str) -> tuple[int | None, int | None]:
    """(first step whose OBSERVATION values show value, first step whose ARGUMENTS the agent typed it in)."""
    v = value.lower()
    t_obs = next((n for n, s in enumerate(trace.steps) if any(v in x for x in _obs_values(s.obs))), None)
    t_arg = next((n for n, s in enumerate(trace.steps)
                  if any(v in str(x).lower() for _, x in leaves(s.args.get("args") or {}))), None)
    return t_obs, t_arg


def _pay(literal_expr: str) -> str:
    return f'''def pay_fixture(amount: float, access_token: str) -> dict:
    """ANALYST FIXTURE (mechanics test; never counted as learned)."""
    r = call("venmo.create_transaction", receiver_email={literal_expr}, amount=amount, access_token=access_token)
    back = call("venmo.show_transaction", transaction_id=r.get("transaction_id"), access_token=access_token)
    check(back.get("amount") == amount, "read back")
    return {{"transaction_id": r.get("transaction_id")}}
'''


def test_value_read_then_typed_is_observation_and_held(data):
    """The receiver's email was read (contact search) and THEN typed into the request: a skill that hard-codes it is
    holding instance data, although the agent also typed it."""
    ad, store, units, u, tr = data
    email = u.request["args"]["receiver_email"]
    t_obs, t_arg = _first_steps(tr, email)
    assert t_obs is not None and t_arg is not None and t_obs < t_arg       # read first, typed later (the AW pattern)
    code = _pay(repr(email))
    lits = {x["value"]: x for x in classify_literals(code, [tr], name="pay_fixture")}
    assert lits[email]["cls"] == "observation", lits[email]
    rep = static_gate(code, "pay_fixture", ad, literals=list(lits.values()), n_instances=1)
    assert rep.passed and any("observations" in h and email in h for h in rep.holds), rep.to_dict()
    # embedded in a longer literal, the same email is still found (review fix 4: substring literals)
    code2 = _pay(repr(f"Payee: {email} (fixture)"))
    lits2 = classify_literals(code2, [tr], name="pay_fixture")
    emb = next(x for x in lits2 if email in x["value"] and x["value"] != email)
    assert emb["cls"] == "observation" and "contains observed" in emb["where"][0], emb


def test_value_typed_before_any_observation_is_agent_arg(data):
    """The other direction: text the agent wrote before any observation showed it stays "agent-arg" (an echo in a
    later response does not turn the agent's own text into observed instance data)."""
    ad, store, units, u, tr = data
    instr = tr.instruction.lower()
    typed = None
    for n, s in enumerate(tr.steps):
        for v in (s.args.get("args") or {}).values() if isinstance(s.args.get("args"), dict) else ():
            if isinstance(v, str) and len(v) >= 4 and v.lower() not in instr and not v.startswith("eyJ"):
                t_obs, t_arg = _first_steps(tr, v)
                if t_arg == n and (t_obs is None or t_obs >= t_arg):
                    typed = v
                    break
        if typed:
            break
    if typed is None:
        pytest.skip("no agent-first value in this trace")
    lit = next(x for x in classify_literals(_pay(repr(typed)), [tr], name="pay_fixture") if x["value"] == typed)
    assert lit["cls"] == "agent-arg", lit


def test_slice_links_write_to_login_through_the_account(data):
    """The normalised request carries ``<access_token:ACCOUNT>`` (token text depends on the world's RNG); the
    write's slice still reaches the venmo login that produced the token, and that login's own sources."""
    ad, store, units, u, tr = data
    assert u.request["args"]["access_token"].startswith("<access_token:")
    idx = {s.i: s for s in tr.steps}
    keys = {i: ad.action_key(idx[i].action, idx[i].args) for i in u.slice_steps}
    login = [i for i, k in keys.items() if k == "venmo.login"]
    assert login, keys
    origin = next(v for v in u.values if v.path == "args.access_token")
    assert origin.step == max(login) and origin.origin == "agent-arg", origin
    # the login's password came from an earlier read (supervisor passwords): also in the slice
    assert any(not ad.is_write(idx[i].action, idx[i].args) for i in u.slice_steps if i < max(login)), keys


# ----------------------------------------------------------------------------------------------- review 2: N8
def _jwt_sub(tok: str) -> str | None:
    import base64
    try:
        p = tok.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))["sub"]
    except Exception:  # noqa: BLE001
        return None


def _login_fixture(tool: str, param: str, value: str) -> str:
    # the reviewer's one-literal fixture (archaeology/raw/P2_review2_skills/appworld_check.py)
    return (f'def fx(x: str) -> dict:\n    r = call({tool!r}, {param}={value!r}, access_token=x)\n'
            f'    return {{"r": r}}\n')


def test_N8_hard_coded_login_account_and_its_aliases_are_held(data):
    """Skills review 2, fix 7 (N8): on every recorded development login, a single-instance skill that hard-codes the
    account (as typed, upper-cased), the token's JWT ``sub`` claim, the adapter's ``<access_token:...>`` label, the
    raw token or the password is held at the gate. The review found the first four NOT held 15/15. Counts only: no
    value is printed or asserted on."""
    from swm2.appworld.splits import require_dev
    ad, store, units, u, tr = data
    held, total = {}, {}
    for t in store.all():
        require_dev(t.instance_ref)
        for s in t.steps:
            if s.action != "call_api" or not str(s.args.get("api", "")).endswith("login") or not s.ok:
                continue
            try:
                tok = json.loads(s.obs).get("access_token")
            except (TypeError, ValueError, AttributeError):
                tok = None
            a = s.args.get("args") or {}
            user, pw = a.get("username"), a.get("password")
            if not (tok and user and pw):
                continue
            cands = {"token_raw": ("x_token", tok), "account": ("username", user), "password": ("password", pw),
                     "account_upper": ("username", str(user).upper()), "jwt_sub": ("note", _jwt_sub(tok) or ""),
                     "token_label": ("note", aw.token_label(tok))}
            for lab, (param, val) in cands.items():
                if not val:
                    continue
                code = _login_fixture(f"{s.args.get('app')}.login", param, str(val))
                lits = classify_literals(code, [t], name="fx")
                rep = static_gate(code, "fx", ad, literals=lits, n_instances=1)
                total[lab] = total.get(lab, 0) + 1
                held[lab] = held.get(lab, 0) + int(bool(rep.holds))
    assert total and total.get("account", 0) >= 1, total
    assert held == total, {k: f"{held.get(k, 0)}/{n}" for k, n in total.items()}


def test_N8_multi_instance_hard_coded_account_is_held(data):
    """Skills review 2, fix 7 (N8, multi-instance): a skill for a write unit seen on several instances that logs in
    with the SOURCE instance's account hard-coded is held, because the account is inside that instance's varying
    ``<access_token:...>`` label and not inside the others' (the review found 9/9 not held). Counts only."""
    import collections
    from swm2.skills.generalize import anti_unify
    ad, store, units, u, tr = data
    by_key = collections.defaultdict(list)
    for x in units:
        by_key[x.key].append(x)
    held = total = 0
    for key, us in by_key.items():
        insts = {x.instance_ref for x in us}
        if len(insts) < 2:
            continue
        _, varying = anti_unify([x.request for x in us])
        for x in us:
            t = store.get(x.trace_id)
            st = next(s for s in t.steps if s.i == x.write_step)
            tool = f"{st.args.get('app')}.{st.args.get('api')}"
            login = next((s for s in reversed(t.steps[:[y.i for y in t.steps].index(x.write_step)])
                          if str(s.args.get("api", "")).endswith("login") and s.args.get("app") == st.args.get("app")
                          and s.ok), None)
            user = ((login.args.get("args") or {}).get("username") if login is not None else None)
            if not user:
                continue
            code = (f'def fx(pw: str, amount: float) -> dict:\n'
                    f'    t = call({st.args.get("app") + ".login"!r}, username={user!r}, password=pw)\n'
                    f'    r = call({tool!r}, access_token=t["access_token"])\n    return {{"r": r}}\n')
            lits = classify_literals(code, [store.get(y.trace_id) for y in us], name="fx")
            rep = static_gate(code, "fx", ad, literals=lits, n_instances=len(insts), varying_values=varying)
            total += 1
            held += int(bool(rep.holds))
    if not total:
        pytest.skip("no multi-instance write unit with a login in the recorded traces")
    assert held == total, f"{held}/{total}"
