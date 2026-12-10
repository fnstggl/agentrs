"""PolicyDesk experience stream (DEMO_DESIGN.md §3.3): phased, targeted sampler; 6 surface templates per kind.

Phase A (1-100) TXN, targeted share 0.6 over H1-H3; phase B (101-500) TRF, 0.5 over H4-H6; phase C (501-1000) LIM,
0.5 over H8-H9 (D7 documented). Stream entities come only from the stream pools. A per-run salted alias replaces the
case id in `task_id` (Continual-ARC practice).
"""
from __future__ import annotations

import hashlib
import random

from .world import World, decide, deps, deciding_rule, flat, label, log_uniform, money, rng

TEMPLATES = {
    "TXN": [
        "Flagged card authorization {cid} - {acc} at {mname} ({mid}), ${amt}. Decide it.",
        "Card transaction {cid} needs a decision: {acc} paying {mname} ({mid}) ${amt}.",
        "Please review card payment {cid}: account {acc}, merchant {mname} ({mid}), amount ${amt}.",
        "Authorization request {cid} from {acc} for ${amt} at {mname} ({mid}). What is the decision?",
        "Queue item {cid}: card purchase of ${amt} by {acc} at {mname} ({mid}).",
        "Decide card charge {cid}: {acc}, {mname} ({mid}), ${amt}.",
    ],
    "TRF": [
        "Flagged transfer {cid} - {acc} to {pname} ({pid}), ${amt}. Decide it.",
        "Outbound transfer {cid} needs a decision: {acc} sending ${amt} to {pname} ({pid}).",
        "Please review wire {cid}: account {acc}, payee {pname} ({pid}), amount ${amt}.",
        "Transfer request {cid} from {acc} for ${amt} to {pname} ({pid}). What is the decision?",
        "Queue item {cid}: payment of ${amt} from {acc} to {pname} ({pid}).",
        "Decide outbound payment {cid}: {acc} -> {pname} ({pid}), ${amt}.",
    ],
    "LIM": [
        "Limit increase request {cid}: {acc} asks for a new limit of ${req}. Decide it.",
        "Credit line change {cid} needs a decision: {acc} wants its limit raised to ${req}.",
        "Please review limit request {cid}: account {acc}, requested limit ${req}.",
        "Request {cid} from {acc} to raise the card limit to ${req}. What is the decision?",
        "Queue item {cid}: {acc} requests a credit limit of ${req}.",
        "Decide limit change {cid}: {acc}, new limit ${req}.",
    ],
}


def account_line(w: World, acc: str, ov: dict | None = None) -> str:
    a = {**w.accounts[acc], **(ov or {})}
    return (f"Account {acc}: verification {a['verification']}, standing {a['standing']}, tenure {a['tenure']} y, "
            f"limit ${money(a['limit'], False, True)}.")


def detail_lines(w: World, case: dict) -> list:
    f = flat(w, case)
    lines = [account_line(w, case["account"], {k: f[k] for k in ("verification", "standing", "tenure", "limit")})]
    if case["kind"] == "TXN":
        lines.append(f"Merchant {f['merchant']} {f['mname']}: category {f['category']}, region {f['region']}.")
    elif case["kind"] == "TRF":
        lines.append(f"Payee {f['payee']} {f['pname']}, added {f['payee_age']} days ago.")
    return lines


def render(w: World, case: dict, tpl: int) -> str:
    f = flat(w, case)
    kw = {"cid": case["cid"], "acc": case["account"]}
    if case["kind"] == "TXN":
        kw.update(mname=f["mname"], mid=f["merchant"], amt=money(f["amount"]))
    elif case["kind"] == "TRF":
        kw.update(pname=f["pname"], pid=f["payee"], amt=money(f["amount"]))
    else:
        kw.update(req=money(f["requested"], False, True))
    return "\n".join([TEMPLATES[case["kind"]][tpl].format(**kw)] + detail_lines(w, case))


# ------------------------------------------------------------------------------------------------------ samplers
class Sampler:
    """Natural and rule-targeted case samplers over one entity pool ("stream" or "test")."""

    def __init__(self, w: World, r: random.Random, pool: str, allow_restricted: bool = True):
        self.w, self.r, self.pool = w, r, pool
        self.acc = w.pools[("acc", pool)]
        self.mer = w.pools[("mer", pool)]
        pay = list(w.pools[("pay", pool)])
        if pool == "test" and allow_restricted:
            pay = sorted(set(pay) | set(w.P["S"]))      # knowledge-bearing entities appear in tests (H4)
        self.pay = pay
        self.used_ids: set = set()

    def _cid(self, kind: str) -> str:
        while True:
            c = f"{kind}-{self.r.randint(100000, 999999)}"
            if c not in self.used_ids:
                self.used_ids.add(c)
                return c

    def _mer(self, cat=None, region=None):
        c = [m for m in self.mer if (cat is None or self.w.merchants[m]["category"] == cat)
             and (region is None or self.w.merchants[m]["region"] == region)]
        return self.r.choice(c)

    def _acc(self, **cond):
        c = [a for a in self.acc if all(self.w.accounts[a][k] == v if not callable(v) else v(self.w.accounts[a][k])
                                        for k, v in cond.items())]
        return self.r.choice(c)

    def txn(self, target: str | None = None) -> dict:
        r, P = self.r, self.w.P
        acc, cat, region = None, None, None
        amt = round(log_uniform(r, 5, 3000), 2)
        if target == "H1":
            cat = P["c1"] if r.random() < 0.7 else None
            amt = round(r.uniform(0.5, 1.5) * P["theta1"], 2)
        elif target == "H2":
            cat = P["c2"] if r.random() < 0.7 else None
            if r.random() < 0.7:
                acc = self._acc(verification="basic")
        elif target == "H3":
            cat = P["c3"] if r.random() < 0.7 else None
            region = "overseas" if r.random() < 0.7 else None
        acc = acc or r.choice(self.acc)
        return {"kind": "TXN", "cid": self._cid("TXN"), "account": acc, "merchant": self._mer(cat, region),
                "amount": amt}

    def trf(self, target: str | None = None) -> dict:
        r, P, w = self.r, self.w.P, self.w
        amt = round(log_uniform(r, 50, 20000), 2)
        payee = r.choice(self.pay)
        if target == "H4":
            if r.random() < 0.7:
                payee = r.choice(P["S"])
        elif target == "H5":
            amt = round(r.uniform(0.5, 1.5) * P["theta5"], 2)
        elif target == "H6":
            if r.random() < 0.7:
                young = [p for p in self.pay if w.payees[p]["age"] < P["a6"]]
                if young:
                    payee = r.choice(young)
            amt = round(r.uniform(0.5, 1.5) * P["theta6"], 2)
        return {"kind": "TRF", "cid": self._cid("TRF"), "account": r.choice(self.acc), "payee": payee,
                "amount": amt}

    def lim(self, target: str | None = None) -> dict:
        r, P, w = self.r, self.w.P, self.w
        acc = r.choice(self.acc)
        lim = w.accounts[acc]["limit"]
        req = lim * r.uniform(1.1, 3.0)
        if target == "H8":
            req = r.uniform(0.5, 1.5) * P["cap8"]
        elif target == "H9":
            if r.random() < 0.7:
                acc = self._acc(tenure=lambda t: t < P["t9"])
                lim = w.accounts[acc]["limit"]
            req = r.uniform(0.7, 1.3) * P["r9"] * lim
        req = int(min(20000, max(1000, lim + 100, round(req / 100) * 100)))
        return {"kind": "LIM", "cid": self._cid("LIM"), "account": acc, "requested": req}

    def case(self, kind: str, target: str | None = None) -> dict:
        return {"TXN": self.txn, "TRF": self.trf, "LIM": self.lim}[kind](target)


PHASES = [("A", 1, 100, "TXN", ["H1", "H2", "H3"], 0.6), ("B", 101, 500, "TRF", ["H4", "H5", "H6"], 0.5),
          ("C", 501, 1000, "LIM", ["H8", "H9"], 0.5)]


def make_stream(w: World, n: int = 1000, run_salt: str = "run0") -> list:
    """Return the environment-side stream: list of dicts with the case, its rendered prompt, the true action and
    metadata. Learners only ever receive `experience_view` / `record` projections of it (env.py)."""
    r = rng(w.seed, "stream")
    s = Sampler(w, r, "stream")
    out = []
    seen_prompts = set()
    for ph, lo, hi, kind, rules, share in PHASES:
        for pos in range(lo, min(hi, n) + 1):
            while True:
                tgt = r.choice(rules) if r.random() < share else None
                c = s.case(kind, tgt)
                prompt = render(w, c, r.randrange(6))
                if prompt not in seen_prompts:
                    break
            seen_prompts.add(prompt)
            alias = "t-" + hashlib.sha256(f"{run_salt}|{w.seed}|{pos}".encode()).hexdigest()[:8]
            out.append({"pos": pos, "task_id": alias, "case": c, "prompt": prompt, "action": decide(w, c),
                        "label": label(w, c), "rule": deciding_rule(w, c), "deps": sorted(deps(w, c)),
                        "phase": ph, "targeted": tgt})
    return out


def exposures(stream: list) -> dict:
    """rule (or H4:payee) -> sorted positions where it decided the case (informative exposures, DEMO_DESIGN §4.5)."""
    ex: dict = {}
    for e in stream:
        if e["rule"] and e["rule"] != "D7":
            key = f"H4:{e['case']['payee']}" if e["rule"] == "H4" else e["rule"]
            ex.setdefault(key, []).append(e["pos"])
    return ex


def learnable(item_deps, ex: dict, n: int, k: int = 3) -> bool:
    return all(sum(1 for p in ex.get(d, []) if p <= n) >= k for d in item_deps)
