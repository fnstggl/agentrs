"""Review 3 (copy of review 2 appworld_check.py, output path changed only) -- AppWorld: the step-aware literal origin against the RECORDED fixture traces, and adversarial
login-token / account literals. The traces are read at run time from /home/user/swm_ext (AppWorld licence: never
copied); this script prints and writes COUNTS AND VERDICTS ONLY -- no value, no task text, no trace content.

 1. independent step-aware origin: for every string argument (>= 4 chars, not a token) that the agent sent in a
    write unit, the earliest source (instruction; else observation-before-agent-typed; else agent-arg) is computed
    here from the raw trace, and compared with classify_literals on a one-literal fixture skill;
 2. N8 adversarial literals per login: the raw access token, the login username (account), the password, two
    aliases of the account (upper-cased; the token's JWT ``sub`` claim), and the adapter's own token label; each
    classified and gated (single instance), hold or not.

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python -I \
        archaeology/raw/P2_review3_skills/appworld_check3.py
"""
from __future__ import annotations

import base64
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
OUT = HERE / "out" / "appworld"
TRACES = Path("/home/user/swm_ext/p2_appworld/traces/gold_mechanics/gold_mechanics.jsonl")

from swm2.appworld.skills_adapter import AppWorldSkillEnv, token_label  # noqa: E402
from swm2.appworld.splits import require_dev  # noqa: E402
from swm2.skills import discover, static_gate  # noqa: E402
from swm2.skills.capture import TraceStore  # noqa: E402
from swm2.skills.discovery import classify_literals  # noqa: E402


def fixture(tool: str, param: str, value: str) -> str:
    return (f'def fx(x: str) -> dict:\n    r = call({tool!r}, {param}={value!r}, access_token=x)\n'
            f'    return {{"r": r}}\n')


def independent_class(tr, value: str) -> str:
    v = value.lower()
    if v in tr.instruction.lower():
        return "instruction"
    t_obs = next((n for n, s in enumerate(tr.steps) if v in str(s.obs).lower()), None)
    t_arg = next((n for n, s in enumerate(tr.steps) if not str(s.source).startswith(("probe", "skill:"))
                  and v in json.dumps(s.args, ensure_ascii=False).lower()), None)
    if t_obs is not None and (t_arg is None or t_obs < t_arg):
        return "observation"
    return "agent-arg" if t_arg is not None else "unseen"


def jwt_sub(tok: str) -> str | None:
    try:
        p = tok.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(p + "=" * (-len(p) % 4)))["sub"]
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ad = AppWorldSkillEnv()
    ad.catalogue()
    store = TraceStore.load(TRACES)
    trs = store.all()
    for t in trs:
        require_dev(t.instance_ref)                       # raises for a non-development task
    units = discover(trs, ad)
    writes = [u for u in units]
    res: dict = {"traces": len(trs), "steps": sum(len(t.steps) for t in trs), "write_units": len(writes),
                 "unit_keys": len({u.key for u in writes})}
    # ---------------------------------------------------------------- 1. independent step-aware origin
    agree = collections.Counter()
    for u in writes:
        tr = store.get(u.trace_id)
        st = next(s for s in tr.steps if s.i == u.write_step)
        a = st.args.get("args") if isinstance(st.args.get("args"), dict) else {}
        tool = f"{st.args.get('app')}.{st.args.get('api')}"
        for k, v in a.items():
            if not isinstance(v, str) or len(v) < 4 or "token" in k or v.startswith("eyJ"):
                continue
            mine = independent_class(tr, v)
            lit = next((x for x in classify_literals(fixture(tool, k, v), [tr], name="fx") if x["value"] == v), None)
            theirs = lit["cls"] if lit else "not-a-literal"
            rep = static_gate(fixture(tool, k, v), "fx", ad, literals=[lit] if lit else [], n_instances=1)
            held = any("observations" in h for h in rep.holds)
            agree[(mine, theirs, "held" if held else "not held")] += 1
    res["step_aware_origin"] = {" / ".join(k): n for k, n in sorted(agree.items())}
    res["step_aware_disagreements"] = sum(n for (m, t, _), n in agree.items() if m != t)
    # ---------------------------------------------------------------- 2. N8: token / account literals
    n8 = collections.Counter()
    logins = 0
    for tr in trs:
        for n, s in enumerate(tr.steps):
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
            logins += 1
            app = s.args.get("app")
            sub = jwt_sub(tok)
            cands = {"token_raw": ("x_token", tok), "account_username": ("username", user), "password": ("password", pw),
                     "account_upper_alias": ("username", str(user).upper()),
                     "token_sub_claim": ("note", sub or ""), "token_label": ("note", token_label(tok))}
            for lab, (param, val) in cands.items():
                if not val:
                    n8[(lab, "no value")] += 1
                    continue
                code = fixture(f"{app}.login", param, str(val))
                lits = classify_literals(code, [tr], name="fx")
                lit = next((x for x in lits if x["value"] == str(val)), None)
                rep = static_gate(code, "fx", ad, literals=lits, n_instances=1)
                held = bool(rep.holds)
                n8[(lab, (lit or {}).get("cls", "not-a-literal"), "HOLD" if held else "NOT HELD")] += 1
    res["N8_logins"] = logins
    # multi-instance path (anti-unification over the unit key's requests, as SkillsKit.varying does): a skill for a
    # write unit that logs in with the SOURCE instance's account hard-coded
    from swm2.skills.generalize import anti_unify
    by_key = collections.defaultdict(list)
    for u in writes:
        by_key[u.key].append(u)
    multi = collections.Counter()
    for key, us in by_key.items():
        insts = {u.instance_ref for u in us}
        if len(insts) < 2:
            continue
        _, varying = anti_unify([u.request for u in us])
        for u in us:
            tr = store.get(u.trace_id)
            st = next(s for s in tr.steps if s.i == u.write_step)
            tool = f"{st.args.get('app')}.{st.args.get('api')}"
            login = next((s for s in reversed(tr.steps[:[x.i for x in tr.steps].index(u.write_step)])
                          if str(s.args.get("api", "")).endswith("login") and s.args.get("app") == st.args.get("app")
                          and s.ok), None)
            if login is None:
                continue
            user = (login.args.get("args") or {}).get("username")
            if not user:
                continue
            code = (f'def fx(pw: str, amount: float) -> dict:\n'
                    f'    t = call({st.args.get("app") + ".login"!r}, username={user!r}, password=pw)\n'
                    f'    r = call({tool!r}, access_token=t["access_token"])\n    return {{"r": r}}\n')
            lits = classify_literals(code, [store.get(x.trace_id) for x in us], name="fx")
            rep = static_gate(code, "fx", ad, literals=lits, n_instances=len(insts), varying_values=varying)
            lab_in_vv = any(str(user).lower() in str(v).lower() and str(user).lower() != str(v).lower()
                            for v in varying)
            multi[("held" if rep.holds else "NOT HELD", "account inside a varying token label" if lab_in_vv
                   else "account not inside any varying value")] += 1
    res["N8_multi_instance_hardcoded_account"] = {" / ".join(k): v for k, v in sorted(multi.items())}
    res["multi_instance_unit_keys"] = sum(1 for us in by_key.values() if len({u.instance_ref for u in us}) > 1)
    res["N8_token_and_account_literals"] = {" / ".join(k): v for k, v in sorted(n8.items())}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
