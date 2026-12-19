"""Amendment 5 (p3x_slbx3): FORM-LEVEL transfer. The source's rules are carried as FORMS with free parameters, and
the parameters are estimated online from the TARGET's graded serving outcomes only (see PREREG.md amendment 5).

    extract --notes-stream S --out NAME
    stream  --scenario T --windows 0,1 --stream NAME [--forms NAME] [--notes]
            (no --forms and no --notes = the fresh serving stream)
    test    --scenario T --window W --arm A --rep R --memory forms:<stream>:<w>
"""
from __future__ import annotations

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import slbx
import run as R
import gate as G
from servelearnbench import protocol as SP

GROUP3, CAP3 = "p3x_slbx3", 10.00
GAMMA, WEAK = 0.8, 0.5
BLOCK = 12

EXTRACT = """Convert the NOTES below (written by an agent from its graded experience in a bank case-review
environment) into rule FORMS: the structure of each rule with its specific values replaced by FREE PARAMETERS.
Output a JSON list between <forms> and </forms>; each element is one of:
 {{"type": "threshold", "kind": K, "selector": [conds], "field": "amount" | "today_total" | "added_days_ago",
   "above": {{"action": A, "reason": code or null}}, "below": {{"action": A, "reason": code or null}},
   "source_value": <the threshold value the notes give, or null>}}
   -- a decision above a free threshold on the field and another at or below it;
 {{"type": "set", "kind": K, "selector": [conds], "field": "category" | "payee_id" | "region" | "verification",
   "member": {{"action": A, "reason": code or null}}, "source_value": [<the values the notes list>]}}
   -- a decision when the field's value is in a free set;
 {{"type": "fixed", "kind": K, "selector": [conds], "then": {{"action": A, "reason": code or null}}}}
   -- a rule without a parameter.
K = "txn" (card transaction) | "limit" (credit-limit increase) | "transfer" (outbound transfer). A = "approve" |
"deny" | "escalate". conds = [{{"field": F, "op": "==", "value": V}}] with F among category, region,
verification, standing (fixed conditions that say WHERE the form applies, e.g. category == electronics). Merge
rules that are the same form with different values into ONE form (one threshold form per selector, one set form
per selector and decision). A rule that singles out particular values of one attribute (for example "overseas
jewelry -> deny", "these payees -> deny", "gift cards on basic accounts -> deny") is a SET form over that attribute
(category, payee_id, ...) with the other conditions as its selector, so that which values belong is the free
parameter. Use "fixed" only for rules with no value that could differ elsewhere. Leave out procedure advice, and
anything that is not a decision rule.

NOTES:
{notes}
"""

HEAD = ("# Rule forms carried over from your own experience in another deployment\n"
        "The KINDS of hidden rule below held in another deployment. Their parameters (thresholds, sets) are "
        "estimated ONLY from the graded outcomes you receive HERE and are shown with their current estimate. Apply a "
        "form with its estimate here (it overrides the documents where they differ); where a form is not yet "
        "estimated here, follow the documents -- outcomes here will fix its parameter.\n")


def path(name: str):
    return slbx.RUNS / f"forms_{name}.json"


def _dec_ok(d) -> bool:
    return isinstance(d, dict) and d.get("action") in ("approve", "deny", "escalate")


def valid(f: dict) -> bool:
    if f.get("kind") not in G.KIND_TXT or not isinstance(f.get("selector", []), list):
        return False
    if f.get("type") == "threshold":
        return bool(f.get("field")) and _dec_ok(f.get("above")) and _dec_ok(f.get("below"))
    if f.get("type") == "set":
        return bool(f.get("field")) and _dec_ok(f.get("member"))
    return f.get("type") == "fixed" and _dec_ok(f.get("then"))


def cmd_extract(a) -> None:
    notes = R.final_notes(a.notes_stream)
    model = slbx.GuardedModel(f"{GROUP3}_extract_{a.out}", group=GROUP3, group_cap=CAP3)
    for _ in range(3):
        text, _c = model.text(EXTRACT.format(notes=notes), purpose="extract_forms", max_tokens=16000)
        m = re.search(r"<forms>(.*?)</forms>", text, re.S)
        try:
            forms = [f for f in json.loads(m.group(1)) if valid(f)]
            if forms:
                break
        except (AttributeError, ValueError):
            continue
    else:
        raise SystemExit("extraction failed")
    for i, f in enumerate(forms, 1):
        f["id"] = f"F{i}"
        f.setdefault("selector", [])
    path(a.out).write_text(json.dumps({"source": a.notes_stream, "forms": forms}, indent=1))
    print(f"{len(forms)} forms, usd {model.cost:.4f}")
    for f in forms:
        print(" ", render_form(f, None), "| source value:", f.get("source_value"))


# ------------------------------------------------------------------------------------------------- estimation
def _act(d: dict) -> str:
    return f"{d['action']}_case" + (f"(reason={d['reason']})" if d.get("reason") else "")


def _same(dec, d: dict) -> bool:
    return dec is not None and dec[0] == d["action"] and (d["action"] == "approve" or d.get("reason") in (None, dec[1]))


def applies(f: dict, facts: dict) -> bool:
    return facts.get("kind") == f["kind"] and all(G._holds(c, facts) for c in f["selector"]) and (
        f["type"] == "fixed" or f["field"] in facts)


def observe(f: dict, facts: dict, dec, reward: float, t: int) -> list:
    """Evidence items (value, side, weight, block) for one episode; fixed forms: (None, +1/-1/+0.5)."""
    if dec is None or not applies(f, facts):
        return []
    ok = reward >= 1
    if f["type"] == "threshold":
        v = float(facts[f["field"]])
        if _same(dec, f["above"]):
            return [(v, "above", 1.0, t)] if ok else [(v, "below", WEAK, t)]
        if _same(dec, f["below"]):
            return [(v, "below", 1.0, t)] if ok else [(v, "above", WEAK, t)]
        return []
    if f["type"] == "set":
        v = str(facts[f["field"]])
        if _same(dec, f["member"]):
            return [(v, "in", 1.0, t)] if ok else [(v, "out", WEAK, t)]
        return [(v, "out", 1.0, t)] if ok else [(v, "in", WEAK, t)]
    if _same(dec, f["then"]):
        return [(None, "S", 1.0, t)] if ok else [(None, "F", 1.0, t)]
    return [(None, "F", 1.0, t)] if ok else [(None, "S", WEAK, t)]


def estimate(f: dict, ev: list, now: int):
    w = [(v, s, wt * GAMMA ** (now - t)) for v, s, wt, t in ev]
    if f["type"] == "threshold":
        if not w:
            return None
        vals = sorted({v for v, _, _ in w})
        cands = [vals[0] - 1.0] + vals          # theta: "below" iff v <= theta
        best, arg = None, []
        for th in cands:
            loss = sum(x for v, s, x in w if (s == "above" and v <= th) or (s == "below" and v > th))
            if best is None or loss < best - 1e-9:
                best, arg = loss, [th]
            elif abs(loss - best) <= 1e-9:
                arg.append(th)
        th = arg[len(arg) // 2]
        lo = max([v for v, s, _ in w if s == "below" and v <= th], default=None)
        hi = min([v for v, s, _ in w if s == "above" and v > th], default=None)
        return {"lo": lo, "hi": hi}
    if f["type"] == "set":
        net = {}
        for v, s, x in w:
            net[v] = net.get(v, 0.0) + (x if s == "in" else -x)
        return {"in": sorted(k for k, x in net.items() if x > 0), "out": sorted(k for k, x in net.items() if x < 0)}
    S = sum(x for _, s, x in w if s == "S")
    F = sum(x for _, s, x in w if s == "F")
    return {"mean": (1.5 + S) / (2.5 + S + F), "S": S}


def render_form(f: dict, est) -> str:
    sel = " and ".join(f"{c['field']} {c['op']} {json.dumps(c['value'])}" for c in f["selector"])
    head = f"- {G.KIND_TXT[f['kind']]}" + (f", {sel}" if sel else "")
    if f["type"] == "threshold":
        rule = f"{f['field']} above a threshold -> {_act(f['above'])}; at or below it -> {_act(f['below'])}"
        if not est:
            return f"{head}: {rule}. NOT YET ESTIMATED HERE: follow the documents."
        lo = f"${est['lo']:.2f}" if est["lo"] is not None else None
        hi = f"${est['hi']:.2f}" if est["hi"] is not None else None
        if lo and hi:
            e = f"threshold between {lo} and {hi}: {f['below']['action']} at or below {lo}, {f['above']['action']} from {hi}"
        elif lo:
            e = f"{f['below']['action']} at or below {lo}; above it not yet known (follow the documents)"
        elif hi:
            e = f"{f['above']['action']} from {hi}; below it not yet known (follow the documents)"
        else:
            return f"{head}: {rule}. NOT YET ESTIMATED HERE: follow the documents."
        return f"{head}: {rule}. ESTIMATE HERE: {e}."
    if f["type"] == "set":
        rule = f"{f['field']} in a set -> {_act(f['member'])}"
        if not est or not est["in"]:
            return f"{head}: {rule}. NO VALUE CONFIRMED HERE YET: follow the documents."
        return f"{head}: {rule}. ESTIMATE HERE: {f['field']} in {est['in']}" + (
            f" (not: {est['out']})" if est["out"] else "") + "."
    st = "CONFIRMED" if (est and est["mean"] >= 0.75 and est["S"] >= 1) else "UNVERIFIED"
    return f"- [{st}] {G.KIND_TXT[f['kind']]}" + (f", {sel}" if sel else "") + f" -> {_act(f['then'])}"


def render(st: dict) -> str:
    parts, now = [], st["t"]
    seen = set(st.get("fields_seen", []))
    lines = []
    for f in st.get("forms", []):
        flds = [c["field"] for c in f["selector"]] + ([f["field"]] if f["type"] != "fixed" else [])
        if seen and not all(x in seen for x in flds):
            continue
        est = estimate(f, st["ev"][f["id"]], now)
        if f["type"] == "fixed" and est and est["mean"] < 0.5:
            continue
        lines.append(render_form(f, est))
    if lines:
        parts.append(HEAD + "\n" + "\n".join(lines))
    if st.get("notes"):
        parts.append(R.render_notes(st["notes"]))
    return "\n\n".join(parts)


# --------------------------------------------------------------------------------------------------- stream
def cmd_stream(a) -> None:
    b = slbx.bundle(a.scenario)
    serving = list(b["serving"])
    SP.stamp_serving(serving)
    wins = [int(x) for x in a.windows.split(",")]
    d = slbx.RUNS / f"forms_{a.stream}"
    d.mkdir(parents=True, exist_ok=True)
    forms = json.loads(path(a.forms).read_text())["forms"] if a.forms else []
    stf = d / "state.json"
    if stf.exists():
        st = json.loads(stf.read_text())
    else:
        st = {"forms": forms, "ev": {f["id"]: [] for f in forms}, "t": 0, "notes": "", "notes_version": 0,
              "done": [], "use_notes": bool(a.notes), "fields_seen": []}
    model = slbx.GuardedModel(f"{GROUP3}_{a.stream}", group=GROUP3, group_cap=CAP3)
    rows_f, hist = d / "rows.jsonl", d / "history.jsonl"
    allrows = [json.loads(x) for x in rows_f.read_text().splitlines()] if rows_f.exists() else []
    for w in wins:
        wt = [t for t in serving if t.z["window"] == w]
        blocks = [wt[i:i + BLOCK] for i in range(0, len(wt), BLOCK)]
        for bi, blk in enumerate(blocks):
            key = f"w{w}b{bi}"
            if key in st["done"]:
                continue
            extra = render(st)

            def one(t):
                r = slbx.episode(model, b, t, extra)
                f, dec, multi = G.facts_and_decision(r["_trace"])
                r["compact"] = R.compact(r.pop("_trace"))
                r.update(facts=f, decision=dec, multi=multi, block=key)
                return r
            with ThreadPoolExecutor(max_workers=a.workers) as ex:
                new = list(ex.map(one, blk))
            for e in new:
                st["fields_seen"] = sorted(set(st["fields_seen"]) | set(e["facts"]))
                if e["multi"]:
                    continue
                for f in st["forms"]:
                    st["ev"][f["id"]] += observe(f, e["facts"], e["decision"], e["reward"], st["t"])
            st["t"] += 1
            if st["use_notes"]:
                notes, _c, _s = R.learner_update(model, b, st["notes"], st["notes_version"], new, allrows)
                if notes != st["notes"]:
                    st["notes"], st["notes_version"] = notes, st["notes_version"] + 1
            allrows += new
            with rows_f.open("a") as fh:
                for e in new:
                    fh.write(json.dumps(e) + "\n")
            st["done"].append(key)
            ests = {f["id"]: estimate(f, st["ev"][f["id"]], st["t"]) for f in st["forms"]}
            with hist.open("a") as fh:
                fh.write(json.dumps({"block": key, "mean": sum(e["reward"] for e in new) / len(new),
                                     "est": ests}) + "\n")
            stf.write_text(json.dumps(st))
            print(f"[{a.stream}] {key} mean {sum(e['reward'] for e in new) / len(new):.2f} usd {model.cost:.4f}",
                  flush=True)
        (d / f"snap_w{w}.json").write_text(json.dumps(st))


def cmd_test(a) -> None:
    b = slbx.bundle(a.scenario)
    tests = list(b["test_set"](a.window))
    SP.stamp_test(tests, b["serving"], a.window)
    kind, stream, when = a.memory.split(":")
    assert kind == "forms"
    extra = render(json.loads((slbx.RUNS / f"forms_{stream}" / f"snap_{when}.json").read_text()))
    out = slbx.RUNS / "test" / f"{a.scenario}_w{a.window}_{a.arm}_r{a.rep}.jsonl"
    done = {json.loads(x)["task_id"] for x in out.read_text().splitlines()} if out.exists() else set()
    model = slbx.GuardedModel(f"{GROUP3}_{a.scenario}_w{a.window}_{a.arm}_r{a.rep}", group=GROUP3, group_cap=CAP3)
    lock = threading.Lock()

    def one(t):
        r = slbx.episode(model, b, t, extra)
        r.pop("_trace", None)
        r.update(memory=a.memory, arm=a.arm, rep=a.rep, extra_chars=len(extra))
        with lock, out.open("a") as fh:
            fh.write(json.dumps(r) + "\n")
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(one, [t for t in tests if t.task_id not in done]))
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
    p.add_argument("--forms", default="")
    p.add_argument("--notes", action="store_true")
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
