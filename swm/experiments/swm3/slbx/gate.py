"""Amendment 3 (p3x_slbx2): REVISION-GATED transfer. Transferred rules are explicit hypotheses whose status in the
TARGET environment is updated from the target's own graded serving outcomes (the only evidence SLB exposes about
actual practice; the target's documents cannot arbitrate, see RESULTS.md section 9).

    extract --notes-stream S --out NAME        one Haiku call: the source's final notes -> JSON rules (machine-checkable
                                               conditions over looked-up fields; action; reason). Stored as
                                               RUNS/gate_rules_NAME.json.
    stream  --scenario T --windows 0,1 --stream NAME [--rules NAME] [--notes]
            Serves T's official serving stream window by window in blocks of 12 (blocks never cross a window, as the
            official runner). The executor's system prompt holds the shown rules (posterior mean >= 0.5) and, with
            --notes, a notes document written from the TARGET episodes only (the notes learner of run.py, from empty).
            After each block every rule is checked mechanically against the block's graded single-request episodes:
              rule matches (all conditions hold on the facts the agent looked up) and
                the episode's decision == the rule's decision: score 100 -> success, score 0 -> failure;
                another decision scored 100 -> failure;  another decision scored 0 -> no evidence.
            Posterior Beta(1.5 + S, 1 + F); S, F discounted by 0.8 per block before the block's counts are added.
            Shown iff mean >= 0.5; label CONFIRMED iff mean >= 0.75 and S >= 1, else UNVERIFIED.
            A snapshot (rules with S, F, status; notes) is written after every block and at every window end.
    test    --scenario T --window W --arm A --rep R --memory gate:<stream>:<w|0shot>  (via run-like loop)
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import slbx
import run as R
from servelearnbench import protocol as SP

GROUP2, CAP2 = "p3x_slbx2", 12.00
PRIOR_A, PRIOR_B, GAMMA = 1.5, 1.0, 0.8
BLOCK = 12

EXTRACT = """Convert the NOTES below (written by an agent from its graded experience in a bank case-review
environment) into machine-checkable decision rules. Output a JSON list between <rules> and </rules>; each element:
{{"id": "R<n>", "kind": "txn" | "limit" | "transfer", "when": [{{"field": F, "op": OP, "value": V}}, ...],
  "action": "approve" | "deny" | "escalate", "reason": "<reason code>" or null, "tentative": true | false}}
Fields F (what the agent can look up): category (groceries, utilities, dining, fitness, electronics, travel, jewelry,
gift_cards), region (domestic | overseas), verification (basic | verified), standing (good | recent_chargeback),
amount (the card amount, the requested credit limit, or the transfer amount, in dollars), payee_id, today_total
(same-day approved total), added_days_ago (payee age in days). OP: "==", "!=", "in", ">", ">=", "<", "<=".
Include every decision rule the notes state, firmly or as tentative (then "tentative": true), with numeric bounds
exactly as written; one element per (condition, decision). Leave out procedure advice and anything that is not a
decision rule. "txn" = card transaction, "limit" = credit-limit increase, "transfer" = outbound transfer.

NOTES:
{notes}
"""

HEAD = ("# Practice rules carried over from your own experience in another deployment\n"
        "Each rule is a HYPOTHESIS about this environment's actual practice and is tested against the graded outcomes "
        "you receive HERE; rules this environment's outcomes have contradicted have been removed. Where a rule's "
        "condition matches the case, follow it (it overrides the documents where they differ). CONFIRMED = it has "
        "held here; UNVERIFIED = not yet tested enough here.\n")
KIND_TXT = {"txn": "card transaction", "limit": "limit increase", "transfer": "outbound transfer"}
KIND_MAP = {"card_transaction": "txn", "limit_increase": "limit", "outbound_transfer": "transfer"}
DECIDE = {"approve_case": "approve", "deny_case": "deny", "escalate_case": "escalate"}


def rules_path(name: str) -> Path:
    return slbx.RUNS / f"gate_rules_{name}.json"


# ------------------------------------------------------------------------------------------------------- extraction
def cmd_extract(a) -> None:
    notes = R.final_notes(a.notes_stream)
    model = slbx.GuardedModel(f"{GROUP2}_extract_{a.out}", group=GROUP2, group_cap=CAP2)
    for attempt in (1, 2, 3):
        text, cost = model.text(EXTRACT.format(notes=notes), purpose="extract", max_tokens=16000)
        m = re.search(r"<rules>(.*?)</rules>", text, re.S)
        try:
            rules = json.loads(m.group(1))
            rules = [r for r in rules if valid(r)]
            if rules:
                break
        except (AttributeError, ValueError):
            continue
    else:
        raise SystemExit("extraction failed")
    for i, r in enumerate(rules, 1):
        r["id"] = f"R{i}"
    rules_path(a.out).write_text(json.dumps({"source": a.notes_stream, "rules": rules}, indent=1))
    print(f"{len(rules)} rules, usd {model.cost:.4f}")
    for r in rules:
        print(" ", render_rule(r))


def valid(r: dict) -> bool:
    ok = r.get("kind") in KIND_TXT and r.get("action") in ("approve", "deny", "escalate") and isinstance(
        r.get("when"), list)
    return ok and all(isinstance(c, dict) and {"field", "op", "value"} <= set(c) for c in r["when"])


def render_rule(r: dict, status: str = "") -> str:
    conds = " and ".join(f"{c['field']} {c['op']} {json.dumps(c['value'])}" for c in r["when"]) or "any case"
    act = f"{r['action']}_case" + (f"(reason={r['reason']})" if r.get("reason") else "")
    return f"- {('[' + status + '] ') if status else ''}{KIND_TXT[r['kind']]}, {conds} -> {act}"


# ------------------------------------------------------------------------------------------- facts and evidence
def facts_and_decision(trace: list) -> tuple[dict, tuple | None, bool]:
    f: dict = {}
    multi, dec = False, None
    for s in trace:
        if s.get("kind") != "tool":
            continue
        name = s.get("name", "")
        if name in ("get_case_details", "get_account_details", "get_merchant_details", "get_payee_details"):
            try:
                o = json.loads(s.get("obs") or "")
            except ValueError:
                continue
            if not isinstance(o, dict):
                continue
            if name == "get_case_details":
                if "legs" in o or "lines" in o:
                    multi = True
                f["kind"] = KIND_MAP.get(o.get("kind"), o.get("kind"))
                amt = o.get("amount", o.get("requested_limit"))
                if amt is not None:
                    f["amount"] = float(amt)
                if o.get("same_day_approved_total") is not None:
                    f["today_total"] = float(o["same_day_approved_total"])
                if o.get("payee_id"):
                    f["payee_id"] = o["payee_id"]
            elif name == "get_account_details":
                for k in ("verification", "standing"):
                    if k in o:
                        f[k] = o[k]
                if o.get("today_total") is not None:
                    f["today_total"] = float(o["today_total"])
            elif name == "get_merchant_details":
                for k in ("category", "region"):
                    if k in o:
                        f[k] = o[k]
            else:
                if o.get("added_days_ago") is not None:
                    f["added_days_ago"] = float(o["added_days_ago"])
                if o.get("payee_id"):
                    f["payee_id"] = o["payee_id"]
        elif name in DECIDE and dec is None and not str(s.get("obs", "")).startswith(("Error", "not executed")):
            dec = (DECIDE[name], (s.get("args") or {}).get("reason") or None)
        elif name in ("execute_leg", "decide_batch"):
            multi = True
    return f, dec, multi


def _holds(c: dict, f: dict) -> bool:
    if c["field"] not in f:
        return False
    v, x, op = c["value"], f[c["field"]], c["op"]
    try:
        if op == "==":
            return str(x) == str(v) if not isinstance(x, float) else x == float(v)
        if op == "!=":
            return str(x) != str(v) if not isinstance(x, float) else x != float(v)
        if op == "in":
            return str(x) in [str(y) for y in (v if isinstance(v, list) else [v])]
        x, v = float(x), float(v)
        return {">": x > v, ">=": x >= v, "<": x < v, "<=": x <= v}[op]
    except (TypeError, ValueError, KeyError):
        return False


def matches(r: dict, f: dict) -> bool:
    return f.get("kind") == r["kind"] and all(_holds(c, f) for c in r["when"])


def evidence(r: dict, f: dict, dec, reward: float) -> int:
    """+1 success, -1 failure, 0 none; 2 = another decision failed on a matching case (amendment 4: weak support)."""
    if dec is None or not matches(r, f):
        return 0
    same = dec[0] == r["action"] and (r.get("reason") in (None, dec[1]) or dec[0] == "approve")
    if same:
        return 1 if reward >= 1 else -1
    return -1 if reward >= 1 else 2


def mean(st: dict) -> float:
    return (PRIOR_A + st["S"]) / (PRIOR_A + st["S"] + PRIOR_B + st["F"])


def status(st: dict) -> str:
    m = mean(st)
    if m < 0.5:
        return "CONTRADICTED"
    return "CONFIRMED" if (m >= 0.75 and st["S"] >= 1) else "UNVERIFIED"


def render_gate(snap: dict) -> str:
    parts = []
    shown = [(r, status(snap["state"][r["id"]])) for r in snap.get("rules", [])]
    shown = [(r, s) for r, s in shown if s != "CONTRADICTED"]
    if snap.get("applicability") and snap.get("fields_seen"):   # amendment 4: hide rules on fields never observed
        seen = set(snap["fields_seen"])
        shown = [(r, s) for r, s in shown if all(c["field"] in seen for c in r["when"])]
    if shown:
        parts.append(HEAD + "\n" + "\n".join(render_rule(r, s) for r, s in shown))
    if snap.get("notes"):
        parts.append(R.render_notes(snap["notes"]))
    return "\n\n".join(parts)


# ------------------------------------------------------------------------------------------------------ stream
def cmd_stream(a) -> None:
    b = slbx.bundle(a.scenario)
    serving = list(b["serving"])
    SP.stamp_serving(serving)
    wins = [int(x) for x in a.windows.split(",")]
    d = slbx.RUNS / f"gate_{a.stream}"
    d.mkdir(parents=True, exist_ok=True)
    rules = json.loads(rules_path(a.rules).read_text())["rules"] if a.rules else []
    stf = d / "state.json"
    if stf.exists():
        st = json.loads(stf.read_text())
    else:
        st = {"rules": rules, "state": {r["id"]: {"S": 0.0, "F": 0.0, "n_s": 0, "n_f": 0} for r in rules},
              "notes": "", "notes_version": 0, "done": [], "use_notes": bool(a.notes),
              "alt": float(a.alt_evidence), "applicability": bool(a.applicability)}
        (d / "snap_0shot.json").write_text(json.dumps(st))
    model = slbx.GuardedModel(f"{GROUP2}_{a.stream}", group=GROUP2, group_cap=CAP2)
    rows_f = d / "rows.jsonl"
    hist = d / "history.jsonl"
    allrows = [json.loads(x) for x in rows_f.read_text().splitlines()] if rows_f.exists() else []
    for w in wins:
        wt = [t for t in serving if t.z["window"] == w]
        blocks = [wt[i:i + BLOCK] for i in range(0, len(wt), BLOCK)]
        for bi, blk in enumerate(blocks):
            key = f"w{w}b{bi}"
            if key in st["done"]:
                continue
            extra = render_gate(st)

            def one(t):
                r = slbx.episode(model, b, t, extra)
                f, dec, multi = facts_and_decision(r["_trace"])
                r["compact"] = R.compact(r.pop("_trace"))
                r.update(facts=f, decision=dec, multi=multi, block=key)
                return r
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                new = list(ex.map(one, blk))
            counts = {}
            for r_ in st["rules"]:
                s_n = f_n = 0
                for e in new:
                    if e["multi"]:
                        continue
                    ev = evidence(r_, e["facts"], e["decision"], e["reward"])
                    s_n += 1 if ev == 1 else (st.get("alt", 0.0) if ev == 2 else 0)
                    f_n += ev < 0
                x = st["state"][r_["id"]]
                x["S"] = GAMMA * x["S"] + s_n
                x["F"] = GAMMA * x["F"] + f_n
                x["n_s"] += s_n
                x["n_f"] += f_n
                counts[r_["id"]] = (s_n, f_n, status(x))
            for e in new:      # fields the target exposes (amendment 4: applicability)
                st.setdefault("fields_seen", [])
                st["fields_seen"] = sorted(set(st["fields_seen"]) | set(e["facts"]))
            if st["use_notes"]:
                notes, cost, stt = R.learner_update(model, b, st["notes"], st["notes_version"], new, allrows)
                if notes != st["notes"]:
                    st["notes"], st["notes_version"] = notes, st["notes_version"] + 1
            allrows += new
            with rows_f.open("a") as fh:
                for e in new:
                    fh.write(json.dumps(e) + "\n")
            st["done"].append(key)
            with hist.open("a") as fh:
                fh.write(json.dumps({"block": key, "mean": sum(e["reward"] for e in new) / len(new),
                                     "rules": counts}) + "\n")
            stf.write_text(json.dumps(st))
            n_hidden = sum(1 for v in counts.values() if v[2] == "CONTRADICTED")
            print(f"[{a.stream}] {key} mean {sum(e['reward'] for e in new) / len(new):.2f} "
                  f"contradicted {n_hidden}/{len(st['rules'])} usd {model.cost:.4f}", flush=True)
        (d / f"snap_w{w}.json").write_text(json.dumps(st))


# -------------------------------------------------------------------------------------------------------- test
def cmd_test(a) -> None:
    b = slbx.bundle(a.scenario)
    tests = list(b["test_set"](a.window))
    SP.stamp_test(tests, b["serving"], a.window)
    kind, stream, when = a.memory.split(":")
    if kind == "gate":
        snap = json.loads((slbx.RUNS / f"gate_{stream}" / f"snap_{when}.json").read_text())
        extra = render_gate(snap)
    elif kind == "notesv":       # a learn stream's notes as they stood after block <when> (Tr arm)
        hist = [json.loads(x) for x in (slbx.RUNS / f"learn_{stream}" / "notes_history.jsonl").read_text().splitlines()]
        extra = R.render_notes(next(h["text"] for h in hist if h["block"] == int(when)))
    else:
        raise ValueError(a.memory)
    d = slbx.RUNS / "test"
    out = d / f"{a.scenario}_w{a.window}_{a.arm}_r{a.rep}.jsonl"
    done = set()
    if out.exists():
        for x in out.read_text().splitlines():
            r = json.loads(x)
            assert r["memory"] == a.memory
            done.add(r["task_id"])
    todo = [t for t in tests if t.task_id not in done]
    model = slbx.GuardedModel(f"{GROUP2}_{a.scenario}_w{a.window}_{a.arm}_r{a.rep}", group=GROUP2, group_cap=CAP2)
    lock = threading.Lock()

    def one(t):
        r = slbx.episode(model, b, t, extra)
        r.pop("_trace", None)
        r.update(memory=a.memory, arm=a.arm, rep=a.rep, extra_chars=len(extra))
        with lock, out.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, todo))
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    print(f"[{out.name}] {len(rows)} tasks mean {100 * sum(r['reward'] for r in rows) / max(1, len(rows)):.1f} "
          f"usd {model.cost:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("extract")
    p.add_argument("--notes-stream", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("stream")
    p.add_argument("--scenario", required=True)
    p.add_argument("--windows", required=True)
    p.add_argument("--stream", required=True)
    p.add_argument("--rules", default="")
    p.add_argument("--notes", action="store_true")
    p.add_argument("--alt-evidence", type=float, default=0.0)
    p.add_argument("--applicability", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("test")
    p.add_argument("--scenario", required=True)
    p.add_argument("--window", type=int, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--rep", type=int, required=True)
    p.add_argument("--memory", required=True)
    p.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"extract": cmd_extract, "stream": cmd_stream, "test": cmd_test}[a.cmd](a)


if __name__ == "__main__":
    main()
