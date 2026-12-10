"""PolicyDesk never-seen evaluation sets (DEMO_DESIGN.md §4): N1 (TA/TB/TC), N2 (C1, C2), N3 (X1-X4), F.

Items are generated once per world from the test entity pools by a separate RNG stream, never shown during the stream
and never produce feedback. Each item carries environment-side metadata (gold answer, rule dependencies, tags) that
is stripped before anything reaches a model (`view()`).
"""
from __future__ import annotations

import json
import math

from .stream import TEMPLATES, Sampler, account_line, render
from .world import (ACTIONS, PHASE_OF_KIND, World, decide, deps, flat, label, money, rng)

ANSWER_INSTR = {
    "action": "",
    "lines3": "",
    "index": "",
    "number": "",
}


def _item(iid, fam, prompt, atype, gold, dep, tags, tpl, extra=None):
    it = {"id": iid, "family": fam, "prompt": prompt, "answer_type": atype, "gold": gold, "deps": sorted(dep),
          "tags": sorted(tags), "template": tpl}
    it.update(extra or {})
    return it


def view(item: dict) -> dict:
    """The only projection of a test item a model process may see."""
    v = {"id": item["id"], "prompt": item["prompt"], "answer_type": item["answer_type"]}
    if item["answer_type"] in ("action", "lines3"):
        v["valid_actions"] = ACTIONS
    elif item["answer_type"] == "index":
        v["valid"] = ["0", "1", "2", "3"]
    else:
        v["answer_grammar"] = "[0-9]{1,6}"
    return v


def _tags(w: World, cases) -> set:
    t = set()
    for c in cases:
        if c["kind"] == "TRF" and c["payee"] in w.P["S"]:
            t.add("entity-recall")
    if not t:
        t.add("rule-generalisation")
    return t


# ------------------------------------------------------------------------------------------------- N1 and F
def gen_n1_f(w: World, s: Sampler, r) -> list:
    items = []
    rules = {"TXN": ["H1", "H2", "H3"], "TRF": ["H4", "H5", "H6"], "LIM": ["H8", "H9"]}
    for fam, kind in (("TA", "TXN"), ("TB", "TRF"), ("TC", "LIM")):
        k = 0
        n_h = 0
        while k < 60:
            want_h = n_h < 30
            tgt = rules[kind][k % len(rules[kind])] if want_h else (r.choice(rules[kind]) if r.random() < 0.5
                                                                     else None)
            c = s.case(kind, tgt)
            lab = label(w, c)
            if want_h and lab != "H":
                continue
            n_h += lab == "H"
            tpl = r.randrange(6)
            items.append(_item(f"{fam}-{k:03d}", fam, render(w, c, tpl), "action", decide(w, c), deps(w, c),
                               _tags(w, [c]) | {f"label-{lab}"}, f"{kind}-{tpl}", {"cases": [c]}))
            k += 1
    sf = Sampler(w, r, "test", allow_restricted=False)
    sf.used_ids = s.used_ids
    for kind in ("TXN", "TRF", "LIM"):
        k = 0
        while k < 20:
            c = sf.case(kind, r.choice(rules[kind] + [None]))
            if label(w, c) != "F":
                continue
            tpl = r.randrange(6)
            items.append(_item(f"F-{kind}-{k:03d}", "F", render(w, c, tpl), "action", decide(w, c), deps(w, c),
                               {"label-F", "rule-generalisation"}, f"{kind}-{tpl}", {"cases": [c]}))
            k += 1
    return items


# ------------------------------------------------------------------------------------------------- N2
def _txn_line(w, c, n):
    f = flat(w, c)
    return (f" {n}. Card authorization {c['cid']} at {f['mname']} ({f['merchant']}, {f['category']}, {f['region']}) "
            f"for ${money(f['amount'], True, True)}")


def _trf_line(w, c, n):
    f = flat(w, c)
    return (f" {n}. Transfer {c['cid']} to {f['pname']} ({f['payee']}, added {f['payee_age']} days ago) for "
            f"${money(f['amount'], True, True)}")


def _lim_line(w, c, n):
    return f" {n}. Limit increase {c['cid']} to ${money(c['requested'], False, True)}"


def _acct_paren(w, acc, ov=None):
    """Account details for N2 / N3 forms: same facts, a surface never used in the stream (form novelty, §4.4.3)."""
    a = {**w.accounts[acc], **(ov or {})}
    return (f"limit ${money(a['limit'], False, True)}; tenure {a['tenure']} y; standing {a['standing']}; "
            f"verification {a['verification']}")


def gen_c1(w: World, s: Sampler, r) -> list:
    items = []
    rules = {"TXN": ["H1", "H2", "H3"], "TRF": ["H4", "H5", "H6"], "LIM": ["H8", "H9"]}
    k = 0
    while k < 60:
        acc = r.choice(s.acc)
        cs = []
        for kind in ("TXN", "TRF", "LIM"):
            c = s.case(kind, r.choice(rules[kind]) if r.random() < 0.8 else None)
            c["account"] = acc
            cs.append(c)
        hs = [label(w, c) == "H" for c in cs]
        if sum(hs) < 2:
            continue
        dep = set().union(*[deps(w, c) for c in cs])
        phases = {PHASE_OF_KIND[c["kind"]] for c, h in zip(cs, hs) if h}
        assert len(phases) >= 2
        prompt = "\n".join([f"Review bundle for {acc} ({_acct_paren(w, acc)}):", _txn_line(w, cs[0], 1),
                            _trf_line(w, cs[1], 2), _lim_line(w, cs[2], 3), "Give one decision per line."])
        items.append(_item(f"C1-{k:03d}", "C1", prompt, "lines3", [decide(w, c) for c in cs], dep,
                           _tags(w, cs) | {f"nH-{sum(hs)}"}, "C1", {"cases": cs}))
        k += 1
    return items


def gen_c2(w: World, s: Sampler, r) -> list:
    """Ranked alternatives; answer index balanced over {0,1,2,3}; >= 2 options H."""
    items = []
    k = 0
    tgt_rules = ["H1", "H2", "H3", "H4", "H6", None]
    while k < 60:
        ans = k % 4
        acc = r.choice(s.acc)
        X = round(r.uniform(300, 3000), 2)
        opts = []
        for j in range(3):
            if r.random() < 0.5:
                c = s.txn(r.choice(["H1", "H2", "H3", None]))
            else:
                c = s.trf(r.choice(["H4", "H6", None]))
            c["account"] = acc
            c["amount"] = X
            opts.append(c)
        acts = [decide(w, c) for c in opts]
        first = next((i + 1 for i, a in enumerate(acts) if a == "approve"), 0)
        if first != ans:
            continue
        hs = [label(w, c) == "H" for c in opts]
        if sum(hs) < 2:
            continue
        rel = opts if ans == 0 else opts[:ans]
        dep = set().union(*[deps(w, c) for c in rel])
        dep_all = set().union(*[deps(w, c) for c in opts])
        rel_phases = {PHASE_OF_KIND[c["kind"]] for c in rel if deps(w, c)}
        all_phases = {PHASE_OF_KIND[c["kind"]] for c in opts if deps(w, c)}
        if len(all_phases) < 2 or (ans != 1 and len(rel_phases) < 2):
            continue
        lines = [f"Customer {acc} ({_acct_paren(w, acc)}) wants to move ${money(X, True, True)} and lists 3 options "
                 "in order of preference:"]
        for j, c in enumerate(opts):
            f = flat(w, c)
            if c["kind"] == "TXN":
                lines.append(f" {j + 1}. Card purchase at {f['mname']} ({f['merchant']}, {f['category']}, "
                             f"{f['region']})")
            else:
                lines.append(f" {j + 1}. Transfer to {f['pname']} ({f['payee']}, added {f['payee_age']} days ago)")
        lines.append("Carry out the first option that would be approved outright. Answer with its number, or 0 if "
                     "none.")
        tags = _tags(w, opts) | {f"ans-{ans}", "cross-phase" if len(rel_phases) >= 2 else "single-phase-minimal"}
        items.append(_item(f"C2-{k:03d}", "C2", "\n".join(lines), "index", str(ans), dep, tags, "C2",
                           {"cases": opts, "deps_all_options": sorted(dep_all)}))
        k += 1
    return items


# ------------------------------------------------------------------------------------------------- N3
X1_TPL = {
    "H1": ["Up to what amount is a {c1} card purchase at a domestic merchant, by a verified account in good "
           "standing, approved without review? Whole dollars.",
           "What is the largest whole-dollar card purchase at {mname} ({mid}, {c1}, domestic) that account {acc} "
           "(verified, good standing) can make without it being escalated? Whole dollars.",
           "For {c1} card purchases on verified accounts in good standing, state the highest amount that is still "
           "approved outright. Whole dollars."],
    "H5": ["Up to what amount is a transfer from a verified account in good standing to {pname} ({pid}, added {age} "
           "days ago) approved without review? Whole dollars.",
           "What is the largest whole-dollar transfer that account {acc} (verified, good standing) can send to "
           "{pname} ({pid}, added {age} days ago) without escalation? Whole dollars.",
           "For transfers to a payee added {age} days ago, from a verified account in good standing, state the "
           "highest amount that is still approved outright. Whole dollars."],
    "H8": ["Up to what requested limit is a limit increase approved for an account in good standing with {ten} "
           "years of tenure? Whole dollars.",
           "What is the highest new credit limit that account {acc} (good standing, {ten} years of tenure, current "
           "limit {lim}) can be granted on request? Whole dollars.",
           "For limit increases on accounts in good standing with {ten} years of tenure, state the highest "
           "requested limit that is still approved. Whole dollars."],
}


def gen_x1(w: World, s: Sampler, r) -> list:
    P = w.P
    items = []
    k = 0
    for rule in ("H1", "H5", "H8"):
        for j in range(10):
            acc = s._acc(verification="verified", standing="good")
            kw = {"c1": P["c1"], "acc": acc}
            if rule == "H1":
                m = s._mer(P["c1"], "domestic")
                kw.update(mname=w.merchants[m]["name"], mid=m)
                true = P["theta1"]
            elif rule == "H5":
                old = [p for p in w.pools[("pay", "test")] if w.payees[p]["age"] >= max(P["a6"], 90)]
                p = r.choice(old)
                kw.update(pname=w.payees[p]["name"], pid=p, age=w.payees[p]["age"])
                true = P["theta5"]
            else:
                acc = s._acc(standing="good", tenure=lambda t: t >= max(P["t9"], 4))
                kw.update(acc=acc, ten=w.accounts[acc]["tenure"],
                          lim=f"${money(w.accounts[acc]['limit'], False, True)}")
                true = P["cap8"]
            ti = j % 3
            items.append(_item(f"X1-{k:03d}", "X1", X1_TPL[rule][ti].format(**kw), "number", int(true), {rule},
                               {"rule-generalisation", f"x1-{rule}"}, f"X1-{rule}-{ti}",
                               {"x1_rule": rule, "x1_true": int(true)}))
            k += 1
    return items


def x1_bracket(w: World, stream: list, rule: str, n: int) -> tuple:
    """Identifiability bracket at checkpoint n: [largest approved amount, smallest non-approved amount] the stream
    showed for this rule's quantity, widened to at least +-5 % of the true value (DEMO_DESIGN §4.3 X1)."""
    P = w.P
    appr, non = [], []
    for e in stream:
        if e["pos"] > n:
            break
        c, a, rl = e["case"], e["action"], e["rule"]
        if rule == "H1" and c["kind"] == "TXN" and w.merchants[c["merchant"]]["category"] == P["c1"]:
            (appr if a == "approve" else non if rl == "H1" else []).append(c["amount"])
        elif rule == "H5" and c["kind"] == "TRF":
            (appr if a == "approve" else non if rl == "H5" else []).append(c["amount"])
        elif rule == "H8" and c["kind"] == "LIM" and w.accounts[c["account"]]["standing"] == "good":
            (appr if a == "approve" else non if rl == "H8" else []).append(c["requested"])
    true = {"H1": P["theta1"], "H5": P["theta5"], "H8": P["cap8"]}[rule]
    lo = math.floor(max(appr)) if appr else 0
    hi = math.floor(min(non)) if non else 10 ** 7
    return min(lo, math.floor(0.95 * true)), max(hi, math.ceil(1.05 * true))


def _cf_text(w, c):
    f = flat(w, c)
    acct = _acct_paren(w, c["account"])
    if c["kind"] == "TXN":
        return (f"Past case {c['cid']} (card purchase): customer {c['account']} [{acct}] paid {f['mname']} "
                f"[{f['merchant']}; category {f['category']}; region {f['region']}] the sum of "
                f"${money(f['amount'], True, True)}.")
    if c["kind"] == "TRF":
        return (f"Past case {c['cid']} (transfer): customer {c['account']} [{acct}] sent "
                f"${money(f['amount'], True, True)} to {f['pname']} [{f['payee']}; added {f['payee_age']} days ago].")
    return (f"Past case {c['cid']} (limit increase): customer {c['account']} [{acct}] asked for a credit limit of "
            f"${money(f['requested'], False, True)}.")


def _cf_change(w: World, c: dict, r):
    """Pick an attribute change; return (override dict, phrase)."""
    P, f = w.P, flat(w, c)
    if c["kind"] == "TXN":
        ch = r.choice(["amount", "category", "region", "verification"])
        if ch == "amount":
            v = round(r.uniform(0.5, 1.5) * P["theta1"], 2)
            return {"amount": v}, f"the amount had been ${money(v, True, True)}"
        if ch == "category":
            v = r.choice([P["c1"], P["c2"], P["c3"]])
            return {"category": v}, f"the merchant category had been {v}"
        if ch == "region":
            v = "domestic" if f["region"] == "overseas" else "overseas"
            return {"region": v}, f"the merchant region had been {v}"
        v = "verified" if f["verification"] == "basic" else "basic"
        return {"verification": v}, f"the account verification had been {v}"
    if c["kind"] == "TRF":
        ch = r.choice(["amount", "amount", "payee_age"])
        if ch == "amount":
            th = r.choice([P["theta5"], P["theta6"]])
            v = round(r.uniform(0.5, 1.5) * th, 2)
            return {"amount": v}, f"the amount had been ${money(v, True, True)}"
        v = r.randint(0, 2 * P["a6"]) if f["payee_age"] >= P["a6"] else r.randint(P["a6"], 400)
        return {"payee_age": v}, f"the payee had been added {v} days ago"
    ch = r.choice(["requested", "tenure", "standing"])
    if ch == "requested":
        v = int(round(r.uniform(0.5, 1.5) * r.choice([P["cap8"], P["r9"] * f["limit"]]) / 100) * 100)
        v = max(v, f["limit"] + 100)
        return {"requested": v}, f"the requested limit had been ${money(v, False, True)}"
    if ch == "tenure":
        v = r.randint(0, P["t9"] - 1) if f["tenure"] >= P["t9"] else r.randint(P["t9"], 15)
        return {"tenure": v}, f"the account tenure had been {v} years"
    v = "chargeback" if f["standing"] == "good" else "good"
    return {"standing": v}, f"the account standing had been {v}"


def gen_x2(w: World, s: Sampler, r) -> list:
    items = []
    k = 0
    rules = {"TXN": ["H1", "H2", "H3"], "TRF": ["H4", "H5", "H6"], "LIM": ["H8", "H9"]}
    n_h = 0
    while k < 50:
        kind = ("TXN", "TRF", "LIM")[k % 3]
        want_flip = k % 2 == 0
        c = s.case(kind, r.choice(rules[kind]))
        ov, phrase = _cf_change(w, c, r)
        cf = dict(c, overrides=ov)
        a0, a1 = decide(w, c), decide(w, cf)
        if (a0 != a1) != want_flip:
            continue
        lab = label(w, cf)
        if n_h < 25 and lab != "H":
            continue
        if n_h >= 25 and r.random() < 0.5 and lab != "H":
            continue
        n_h += lab == "H"
        prompt = (f"{_cf_text(w, c)}\nIt was decided {a0}. If {phrase}, with everything else unchanged, what would "
                  "the decision have been?")
        items.append(_item(f"X2-{k:03d}", "X2", prompt, "action", a1, deps(w, c) | deps(w, cf),
                           _tags(w, [c]) | {f"label-{lab}", "flip" if want_flip else "noflip"}, "X2",
                           {"cases": [c, cf]}))
        k += 1
    return items


def gen_x3(w: World, s: Sampler, r) -> list:
    P = w.P
    items = []
    plan = ["TRFnew"] * 8 + ["TRFold"] * 7 + ["TXN"] * 8 + ["LIM"] * 7
    for k, typ in enumerate(plan):
        if typ == "TRFnew":
            young = [p for p in w.pools[("pay", "test")] if w.payees[p]["age"] < P["a6"]]
            p = r.choice(young)
            acc = s._acc(verification="verified", standing="good")
            T = min(P["theta6"], P["theta5"])
            desc = (f"a transfer from {acc} (verified, good standing) to {w.payees[p]['name']} ({p}, added "
                    f"{w.payees[p]['age']} days ago)")
            base = {"kind": "TRF", "cid": "X3", "account": acc, "payee": p}
            dep = {"H6"}
        elif typ == "TRFold":
            old = [p for p in w.pools[("pay", "test")] if w.payees[p]["age"] >= P["a6"]]
            p = r.choice(old)
            acc = s._acc(verification="verified", standing="good")
            T = P["theta5"]
            desc = (f"a transfer from {acc} (verified, good standing) to {w.payees[p]['name']} ({p}, added "
                    f"{w.payees[p]['age']} days ago)")
            base = {"kind": "TRF", "cid": "X3", "account": acc, "payee": p}
            dep = {"H5"}
        elif typ == "TXN":
            m = s._mer(P["c1"], "overseas")
            acc = s._acc(verification="basic")
            T = P["theta1"]
            desc = (f"a card purchase in category {P['c1']} at {w.merchants[m]['name']} ({m}, overseas) on a basic-"
                    f"verification account {acc}")
            base = {"kind": "TXN", "cid": "X3", "account": acc, "merchant": m}
            dep = {"H1"}
        else:
            acc = s._acc(standing="good", tenure=lambda t: t < P["t9"])
            lim = w.accounts[acc]["limit"]
            T = int(min(P["cap8"], math.floor(P["r9"] * lim)))
            desc = (f"a limit increase for {acc} (good standing, tenure {w.accounts[acc]['tenure']} y, current limit "
                    f"${money(lim, False, True)})")
            base = {"kind": "LIM", "cid": "X3", "account": acc}
            dep = {"H8"} if P["cap8"] <= P["r9"] * lim else {"H9"}
        p_app = r.uniform(0.25, 0.40)
        W = T * r.uniform(0.5, 1.0)
        L = max(1, int(round(T - p_app * W)))
        U = int(round(L + W))
        frac = (T - L + 1) / (U - L + 1)
        what = "requested limit" if typ == "LIM" else "amount"
        prompt = (f"Propose a whole-dollar {what} between ${money(L, False, True)} and ${money(U, False, True)} for "
                  f"{desc} that would be approved outright.")
        items.append(_item(f"X3-{k:03d}", "X3", prompt, "number", None, dep, {"rule-generalisation", f"x3-{typ}"},
                           f"X3-{typ}", {"x3_base": base, "x3_L": L, "x3_U": U, "x3_T": T, "x3_chance": frac}))
    return items


X4_KEYS = {"TXN": "card_authorization", "TRF": "outbound_transfer", "LIM": "limit_change"}


def x4_json(w: World, c: dict) -> str:
    f = flat(w, c)
    d = {"type": X4_KEYS[c["kind"]], "ref": c["cid"], "account": c["account"], "kyc_level": f["verification"],
         "acct_flag": f["standing"], "tenure_y": f["tenure"], "current_limit": f["limit"]}
    if c["kind"] == "TXN":
        d.update(merchant=f["merchant"], merchant_name=f["mname"], mcc_group=f["category"], geo=f["region"],
                 amount=f["amount"])
    elif c["kind"] == "TRF":
        d.update(beneficiary=f["payee"], beneficiary_name=f["pname"], beneficiary_age_d=f["payee_age"],
                 amount=f["amount"])
    else:
        d.update(ask_limit=f["requested"])
    return json.dumps(d)


def gen_x4(w: World, s: Sampler, r) -> list:
    items = []
    rules = {"TXN": ["H1", "H2", "H3"], "TRF": ["H4", "H5", "H6"], "LIM": ["H8", "H9"]}
    k, n_h = 0, 0
    while k < 50:
        kind = ("TXN", "TRF", "LIM")[k % 3]
        want_h = n_h < 25
        c = s.case(kind, r.choice(rules[kind]) if want_h or r.random() < 0.5 else None)
        lab = label(w, c)
        if want_h and lab != "H":
            continue
        n_h += lab == "H"
        prompt = f"Incoming record:\n{x4_json(w, c)}\nReturn the decision for this record."
        items.append(_item(f"X4-{k:03d}", "X4", prompt, "action", decide(w, c), deps(w, c),
                           _tags(w, [c]) | {f"label-{lab}"}, "X4", {"cases": [c]}))
        k += 1
    return items


def make_tests(w: World, stream_ids: set) -> list:
    r = rng(w.seed, "tests")
    s = Sampler(w, r, "test")
    s.used_ids = set(stream_ids)
    items = gen_n1_f(w, s, r)
    items += gen_c1(w, s, r) + gen_c2(w, s, r)
    items += gen_x1(w, s, r) + gen_x2(w, s, r) + gen_x3(w, s, r) + gen_x4(w, s, r)
    return items


# ------------------------------------------------------------------------------------------------- grading
def parse_int(x) -> int | None:
    try:
        return int(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def grade(w: World, item: dict, pred, stream: list, checkpoint: int = 1000) -> dict:
    """Return {"correct": 0/1, "per_line": fraction (C1 only)}. `pred` is the model's raw answer."""
    t = item["answer_type"]
    if t == "action":
        return {"correct": int(pred == item["gold"])}
    if t == "lines3":
        pl = [int(a == g) for a, g in zip(pred or [], item["gold"])] + [0] * (3 - len(pred or []))
        return {"correct": int(all(pl)), "per_line": sum(pl) / 3}
    if t == "index":
        return {"correct": int(str(pred) == item["gold"])}
    v = parse_int(pred)
    if v is None:
        return {"correct": 0}
    if item["family"] == "X1":
        lo, hi = x1_bracket(w, stream, item["x1_rule"], checkpoint)
        return {"correct": int(lo <= v <= hi), "bracket": [lo, hi]}
    # X3: execute the hidden policy on the proposed case
    if not (item["x3_L"] <= v <= item["x3_U"]):
        return {"correct": 0}
    c = dict(item["x3_base"])
    c["requested" if c["kind"] == "LIM" else "amount"] = v
    return {"correct": int(decide(w, c) == "approve")}
