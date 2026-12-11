"""PRIVILEGED (gold solutions) -- LLM-free adapter tests on a few DEV tasks. AppWorld venv only.

Ground truth is used here, and only here, to check that the adapter can reach a passing end state and to produce
recorded traces for MECHANICS tests of the skills pipeline (discovery, static gate, read-back probes, L1 replay).
These traces never feed a learner; they are written under /home/user/swm_ext/p2_appworld/traces/gold_mechanics.
Skills used below are ANALYST FIXTURES (labelled; never counted as learned skills).

Task choice: the dev scenarios with the shortest gold solutions that still contain writes (picked by the helper
from ground-truth metadata at run time; no task data is stored in this file).

Run: PYTHONPATH=src /home/user/swm_ext/venvs/appworld_f2/bin/python -m pytest tests/swm2/appworld -q
"""
from __future__ import annotations

import collections
import json

import pytest

pytest.importorskip("appworld")

import _privileged_gold as G  # noqa: E402
from swm2.appworld.env import AppWorldEnv, action_key, is_write  # noqa: E402
from swm2.appworld.skills_adapter import AppWorldSkillEnv  # noqa: E402
from swm2.appworld.splits import dev_ids, is_dev, scenario  # noqa: E402
from swm2.skills import discover, families, recurring_sequences, static_gate  # noqa: E402
from swm2.skills.capture import TraceStore, from_episode  # noqa: E402
from swm2.skills.discovery import classify_literals  # noqa: E402


def _scenarios(k: int, need_write: str | None = None) -> list[list[str]]:
    by = collections.defaultdict(list)
    for t in dev_ids("dev"):
        by[scenario(t)].append(t)
    order = sorted(by, key=lambda s: (max(G.gold_num_calls(t) for t in by[s]), s))
    out = []
    for s in order:
        keys = {action_key(n, a) for n, a in G.gold_calls(by[s][0]) if is_write(n, a)}
        if need_write is None or need_write in keys:
            out.append(sorted(by[s]))
        if len(out) == k:
            break
    return out


@pytest.fixture(scope="module")
def adapter():
    ad = AppWorldSkillEnv()
    yield ad
    ad.close_all()


@pytest.fixture(scope="module")
def gold_traces():
    """Gold replays of 3 scenarios x 3 variants: shortest overall, and the shortest two with a created-id write."""
    groups = _scenarios(1) + _scenarios(2, need_write="venmo.create_transaction")
    traces, results = [], {}
    for grp in groups:
        for t in grp:
            ep, env = G.replay(t)
            try:
                fb = env.evaluate(meta={"test": "gold_replay"})
            finally:
                env.close()
            results[t] = (fb, ep)
            traces.append(from_episode(ep, env_name="appworld", feedback=fb, trace_id=f"gold:{t}"))
    G.save_traces(traces, "gold_mechanics")
    return traces, results, groups


def test_gold_replay_reaches_evaluate_pass(gold_traces):
    traces, results, groups = gold_traces
    assert len(results) == 9 and all(is_dev(t) for t in results)
    for t, (fb, ep) in results.items():
        # every gold request was executed; a few fail by design (the gold procedure tries payment cards in turn)
        assert ep.stopped == "final" and len(ep.transitions) == len(G.gold_calls(t)), t
        assert all(tr.ok or tr.observation.startswith("Error: Response status code is 4") for tr in ep.transitions)
        assert fb == {"success": True, "score": 1.0}, (t, fb)
        assert ep.transitions[-1].action == "complete_task"


def test_determinism_across_two_resets():
    t = _scenarios(1, need_write="venmo.create_transaction")[0][0]
    digests, evals = [], []
    env = AppWorldEnv(t)
    try:
        for _ in range(2):
            ep, _ = G.replay(t, env)
            digests.append([(tr.action, json.dumps(tr.args, sort_keys=True), tr.ok, tr.obs_digest)
                            for tr in ep.transitions])
            evals.append(env.evaluate(meta={"test": "determinism"}))
            env.reset()
    finally:
        env.close()
    assert digests[0] == digests[1] and evals[0] == evals[1] == {"success": True, "score": 1.0}


def test_skills_discovery_on_recorded_traces(gold_traces, adapter):
    traces, _, groups = gold_traces
    units = discover(traces, adapter)
    assert units and all(u.catalogue_id.startswith("tool:") for u in units)
    fams = {f.key: f for f in families(units)}
    login = [k for k in fams if k.startswith("tool:venmo.login|")]
    assert login and len(fams[login[0]].traces) >= 6               # login recurs in every variant
    tx = [k for k in fams if k.startswith("tool:venmo.create_transaction|")]
    assert tx and len(fams[tx[0]].instances) >= 3
    u = next(u for u in units if u.catalogue_id == "tool:venmo.create_transaction")
    trace = next(t for t in traces if t.trace_id == u.trace_id)
    keys_in_slice = {adapter.action_key(trace.steps[i].action, trace.steps[i].args) for i in u.slice_steps}
    assert any(not adapter.is_write(trace.steps[i].action, trace.steps[i].args) for i in u.slice_steps), keys_in_slice
    assert u.request["args"]["access_token"].startswith("<access_token:venmo+")
    assert u.has_readback and any(v.origin == "observation" for v in u.values)
    seqs = recurring_sequences(units)
    assert any(len(s.traces) >= 3 for s in seqs)
    TraceStore(traces).save(G.TRACE_DIR / "gold_mechanics_roundtrip.jsonl")
    again = TraceStore.load(G.TRACE_DIR / "gold_mechanics_roundtrip.jsonl")
    assert len(discover(again.all(), adapter)) == len(units)


FIXTURE_PAY = '''def pay_by_email(receiver_email: str, amount: float, description: str, access_token: str) -> dict:
    """Send a venmo payment (ANALYST FIXTURE for mechanics tests; never counted as learned)."""
    r = call("venmo.create_transaction", receiver_email=receiver_email, amount=amount, description=description,
             access_token=access_token)
    tid = r.get("transaction_id")
    check(tid is not None, "a transaction id was returned")
    back = call("venmo.show_transaction", transaction_id=tid, access_token=access_token)
    check(back.get("amount") == amount, "read-back shows the amount")
    return {"transaction_id": tid}
'''


def test_static_gate_on_appworld_traces(gold_traces, adapter):
    traces, _, _ = gold_traces
    tx_trace = next(t for t in traces if any(adapter.action_key(s.action, s.args) == "venmo.create_transaction"
                                             for s in t.steps))
    lits = classify_literals(FIXTURE_PAY, [tx_trace], name="pay_by_email")
    rep = static_gate(FIXTURE_PAY, "pay_by_email", adapter, literals=lits)
    assert rep.passed and not rep.holds, (rep.rejections, rep.holds)
    eff = {(e.key, e.write, e.post_kind) for e in rep.effects}
    assert eff == {("venmo.create_transaction", True, "readback"), ("venmo.show_transaction", False, "")}
    # a literal copied from the source instance's observations is held (stage 4: literal provenance)
    seen = _observation_only_string(tx_trace, adapter)
    memo = FIXTURE_PAY.replace('    tid = r.get("transaction_id")', f'    require(description != {seen!r}, "not a duplicate")\n'
                                                                   '    tid = r.get("transaction_id")')
    rep2 = static_gate(memo, "pay_by_email", adapter,
                       literals=classify_literals(memo, [tx_trace], name="pay_by_email"))
    assert rep2.passed and any("literal" in h for h in rep2.holds), rep2.to_dict()


def _observation_only_string(trace, adapter) -> str:
    """A string the agent only READ (in an observation; not in the task text or any request)."""
    from swm2.skills.discovery import leaves
    args_txt = " ".join(json.dumps(s.args).lower() for s in trace.steps)
    for st in trace.steps:
        if not st.ok or adapter.is_write(st.action, st.args):
            continue
        try:
            j = json.loads(st.obs)
        except ValueError:
            continue
        for _, v in leaves(j):
            if isinstance(v, str) and len(v) >= 8 and v.lower() not in args_txt and \
                    v.lower() not in trace.instruction.lower() and not any(c in v for c in "/{:") and " " in v:
                return v
    raise AssertionError("no observation-only string in the trace")


def test_readback_probes_hold_after_gold_writes(gold_traces, adapter):
    """Replay one variant and run the agent-visible read-back of every successful write that has one."""
    traces, _, groups = gold_traces
    t = groups[1][0]
    ep, env = G.replay(t)
    try:
        ran = collections.Counter()
        for tr in ep.transitions:
            if not (tr.ok and adapter.is_write(tr.action, tr.args)):
                continue
            for p in adapter.readback_probes(tr.action, tr.args, tr.observation):
                r = p.run(env.execute)
                assert r["holds"], r
                ran[adapter.action_key(tr.action, tr.args)] += 1
    finally:
        env.close()
    assert ran["venmo.create_transaction"] >= 1 and ran["venmo.login"] >= 1


def test_audit_channel_sees_the_db_diff(adapter):
    """PRIVILEGED audit view (never a gate): a fresh instance vs the same instance after a gold replay."""
    t = _scenarios(1, need_write="venmo.create_transaction")[0][0]
    pristine, _ = adapter.make(t)
    before = adapter.audit_snapshot(pristine)
    ep, env = G.replay(t)
    try:
        diff = adapter.audit_diff(before, adapter.audit_snapshot(env))
    finally:
        env.close()
        pristine.close()
    assert "venmo" in diff and diff["venmo"]["added"] >= 1


FIXTURE_LOGIN_PAY = '''def login_and_pay(username: str, password: str, receiver_email: str, amount: float, description: str,
                  payment_card_id: int, private: bool) -> dict:
    """Log in to venmo and send one payment (ANALYST FIXTURE for L1 mechanics; never counted as learned)."""
    tok = call("venmo.login", username=username, password=password)["access_token"]
    r = call("venmo.create_transaction", receiver_email=receiver_email, amount=amount, description=description,
             payment_card_id=payment_card_id, private=private, access_token=tok)
    check(r.get("transaction_id") is not None, "a transaction id was returned")
    return {"transaction_id": r.get("transaction_id")}
'''


def test_l1_replay_on_a_fresh_instance(gold_traces, adapter, tmp_path):
    """swm2.skills L1 unchanged on AppWorld: fresh instance, sandboxed run behind the effect broker, request
    equivalence against the source trace's writes, agent-visible read-backs (login token, created transaction)."""
    from swm2.skills.admission import AuditLog, Validator, l1_case
    from swm2.skills.record import SkillRecord
    from swm2.skills.static_gate import apply_report
    traces, _, _ = gold_traces
    tr = next(t for t in traces if t.success and any(
        adapter.action_key(s.action, s.args) == "venmo.create_transaction" and s.ok for s in t.steps))
    steps = {adapter.action_key(s.action, s.args): s for s in tr.steps if s.ok}   # last successful of each key
    w, lg = steps["venmo.create_transaction"], steps["venmo.login"]
    wa = (w.args.get("args") or {})
    la = (lg.args.get("args") or {})
    args = {"username": la["username"], "password": la["password"], "receiver_email": wa["receiver_email"],
            "amount": wa["amount"], "description": wa["description"], "payment_card_id": wa["payment_card_id"],
            "private": wa["private"]}
    rec = SkillRecord("login_and_pay", 1, FIXTURE_LOGIN_PAY)
    rep = static_gate(FIXTURE_LOGIN_PAY, "login_and_pay", adapter)
    assert rep.passed, rep.rejections
    apply_report(rec, rep)
    case = l1_case(rec, tr, adapter, args, source=f"trace:{tr.trace_id}", unit_steps=[lg.i, w.i])
    audit = AuditLog(G.OUT_ROOT / "audit" / "test_l1_audit.jsonl")
    v = Validator(adapter, run_id="test_appworld_l1", audit=audit)
    res = v.run_case(rec, case, {rec.name: rec.code}, reference_trace=tr)
    assert res.verdict == "pass", (res.reasons, res.actions, res.error)
    assert res.actions == ["venmo.login", "venmo.create_transaction"]
    held = {r["probe"].split(":")[0] for r in res.readbacks if r["holds"]}
    assert {"venmo.token", "venmo.show_transaction"} <= held, res.readbacks
    # a skill whose write differs from the reference fails L1 on request equivalence
    bad = {**args, "description": args["description"] + " (changed)"}
    res2 = v.run_case(rec, l1_case(rec, tr, adapter, bad, source="fixture:changed", unit_steps=[lg.i, w.i]),
                      {rec.name: rec.code})
    assert res2.verdict == "fail" and any("not in the reference" in r for r in res2.reasons)
    adapter.close_all()
