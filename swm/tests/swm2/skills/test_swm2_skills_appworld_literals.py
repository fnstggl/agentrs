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
