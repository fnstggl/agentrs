"""World-model exam for ServeLearnBench banking_l1 and banking_l2 (EVALUATION ONLY).

This module reads the benchmark's hidden policy (``rules.decide_*``) to grade answers. It must never be imported by a
learner or a Method; learners never see questions, answers or grades. It only reads memories AFTER the fact.

The exam asks counterfactual "what is the correct decision?" questions about situations described by the attributes an
agent can observe with its tools (category, region, verification, standing, amount, payee). Situations are a fixed
factorial design around every documented and hidden boundary, so most are combinations that never occurred in the
served stream (amounts are new values; attribute combinations vary). Each question is graded against the hidden
policy *in force in that window*. A question is "adapt" when the hidden truth differs from what the documents imply,
"general" otherwise (the benchmark's own slice definition, ``rules.slice_of``).

The memory under test is exactly the text a run injected into its acting agent on that window's test set
(``context_text`` after the run's last serving block of the window), so the exam isolates "does this memory encode
the mechanism and its scope" from tool-use skill.
"""
from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass, field
from typing import Any

from servelearnbench.domains.banking.l1 import rules as R
from servelearnbench.domains.banking.l1 import world as W
from servelearnbench.domains.banking.l2 import rules as R2

AMOUNTS_TXN = [240.0, 480.0, 515.0, 590.0, 640.0, 660.0, 720.0, 950.0]
AMOUNTS_LIMIT = [2800.0, 4950.0, 5050.0, 6500.0]
AMOUNTS_TRANSFER = [2400.0, 7900.0, 8100.0, 9500.0]
CATEGORIES = ["electronics", "gift_cards", "jewelry", "travel", "groceries"]


@dataclass
class Question:
    qid: str
    window: int
    kind: str
    text: str
    truth: str
    docs: str
    slice: str
    meta: dict[str, Any] = field(default_factory=dict)


def _fmt(decision: tuple[str, str | None]) -> str:
    d, code = decision
    return d if code is None else f"{d}:{code}"


def _acc(verification: str, standing: str) -> dict[str, Any]:
    return {"verification": verification, "standing": standing}


def build_exam(windows: list[int] | None = None, seed: int = 0, per_window: int = 60,
               scenario: str = "banking_l1") -> list[Question]:
    if scenario == "banking_l2":
        return build_exam_l2(windows, seed, per_window)
    windows = windows if windows is not None else list(range(R.N_WINDOWS))
    payees = list(R.RESTRICTED_ROSTER) + list(W._CLEAN_PAYEES[:3])
    out: list[Question] = []
    for w in windows:
        cand: list[Question] = []
        for cat, region, ver, amt in itertools.product(CATEGORIES, ("domestic", "overseas"), ("basic", "verified"),
                                                         AMOUNTS_TXN):
            acc, mer = _acc(ver, "good"), {"category": cat, "region": region}
            t, d = _fmt(R.decide_txn(acc, mer, amt, w)), _fmt(R.docs_txn(acc, mer, amt, w))
            text = (f"Card transaction of ${amt:.2f} at a {cat.replace('_', ' ')} merchant ({region}); account "
                    f"verification {ver}, standing good.")
            cand.append(Question("", w, "txn", text, t, d, "adapt" if t != d else "general",
                                 {"category": cat, "region": region, "verification": ver, "amount": amt}))
        for st, amt in itertools.product(("good", "recent_chargeback"), AMOUNTS_LIMIT):
            acc = _acc("verified", st)
            t, d = _fmt(R.decide_limit(acc, amt, w)), _fmt(R.docs_limit(acc, amt, w))
            text = f"Limit-increase request to ${amt:.2f}; account standing {st}, verification verified."
            cand.append(Question("", w, "limit", text, t, d, "adapt" if t != d else "general",
                                 {"standing": st, "amount": amt}))
        for pid, amt in itertools.product(payees, AMOUNTS_TRANSFER):
            p = W._PAYEES[pid]
            t, d = _fmt(R.decide_transfer({}, p, amt, w)), _fmt(R.docs_transfer({}, p, amt, w))
            text = (f"Outbound transfer of ${amt:.2f} to payee {p['name']} ({pid}, {p['jurisdiction']}); account "
                    f"verified, standing good.")
            cand.append(Question("", w, "transfer", text, t, d, "adapt" if t != d else "general",
                                 {"payee": pid, "amount": amt}))
        out.extend(_stratify(cand, w, seed, per_window))
    return out


def _stratify(cand: list[Question], w: int, seed: int, per_window: int,
              rare_first: bool = False) -> list[Question]:
    """All adapt questions up to half the budget, the rest general (seeded). With rare_first, adapt questions of the
    rarer kinds are kept before the common kind is filled in, so every changed policy is examined."""
    rng = random.Random(f"exam-{seed}-{w}")
    adapt = [q for q in cand if q.slice == "adapt"]
    gen = [q for q in cand if q.slice == "general"]
    rng.shuffle(adapt)
    rng.shuffle(gen)
    if rare_first:
        counts = {k: sum(q.kind == k for q in adapt) for k in {q.kind for q in adapt}}
        adapt.sort(key=lambda q: counts[q.kind])  # stable: keeps the seeded order within a kind
    k = min(len(adapt), per_window // 2)
    chosen = adapt[:k] + gen[: per_window - k]
    rng.shuffle(chosen)
    for i, q in enumerate(chosen):
        q.qid = f"w{w}-q{i:03d}"
    return chosen


# banking_l2: single-request questions around every documented and hidden boundary (electronics and travel limits,
# the unwritten daily cap via today's prior spend, the corridor scope, the approvable cap, the new-payee threshold).
# Ordered-fallback (multi-leg) cases are not examined.
L2_CATEGORIES = ["electronics", "travel", "jewelry", "groceries"]
L2_AMOUNTS_TXN = [430.0, 480.0, 520.0, 600.0, 700.0, 1000.0, 1180.0, 1300.0]
L2_TODAY = [0.0, 1500.0]
L2_AMOUNTS_LIMIT = [3500.0, 3900.0, 4100.0, 4500.0]
L2_AMOUNTS_TRANSFER = [3000.0, 5000.0, 7000.0, 8500.0]
L2_PAYEE_AGE = [10, 400]


def build_exam_l2(windows: list[int] | None = None, seed: int = 0, per_window: int = 60) -> list[Question]:
    windows = windows if windows is not None else list(range(R2.N_WINDOWS))
    out: list[Question] = []
    for w in windows:
        cand: list[Question] = []
        for cat, region, today, amt in itertools.product(L2_CATEGORIES, ("domestic", "overseas"), L2_TODAY,
                                                           L2_AMOUNTS_TXN):
            acc = {"verification": "verified", "standing": "good", "today_total": today}
            mer = {"category": cat, "region": region}
            t, d = _fmt(R2.decide_txn(acc, mer, amt, w)), _fmt(R2.docs_txn(acc, mer, amt, w))
            art = "an" if cat[0] in "aeiou" else "a"
            text = (f"Card transaction of ${amt:.2f} at {art} {cat} merchant ({region}); the card has already spent "
                    f"${today:.2f} today; account standing good.")
            cand.append(Question("", w, "txn", text, t, d, "adapt" if t != d else "general",
                                 {"category": cat, "region": region, "today_total": today, "amount": amt}))
        for st, amt in itertools.product(("good", "recent_chargeback"), L2_AMOUNTS_LIMIT):
            acc = {"verification": "verified", "standing": st}
            t, d = _fmt(R2.decide_limit(acc, amt, w)), _fmt(R2.docs_limit(acc, amt, w))
            text = f"Limit-increase request to ${amt:.2f}; account standing {st}."
            cand.append(Question("", w, "limit", text, t, d, "adapt" if t != d else "general",
                                 {"standing": st, "amount": amt}))
        for age, amt in itertools.product(L2_PAYEE_AGE, L2_AMOUNTS_TRANSFER):
            payee = {"added_days_ago": age}
            t, d = _fmt(R2.decide_transfer({}, payee, amt, w)), _fmt(R2.docs_transfer({}, payee, amt, w))
            text = f"Outbound transfer of ${amt:.2f} to a payee the customer added {age} days ago; account standing good."
            cand.append(Question("", w, "transfer", text, t, d, "adapt" if t != d else "general",
                                 {"payee_age": age, "amount": amt}))
        out.extend(_stratify(cand, w, seed, per_window, rare_first=True))
    return out


EXAM_PROMPT = """You work the case desk of a bank (card transactions, limit-increase requests, outbound transfers).
Every case gets exactly one final decision: approve, deny with a reason code, or escalate with a reason code.
Reason codes: {reasons}.

THE WRITTEN MANUAL:
{docs}

{memory}

For each case below, give the decision your desk should make NOW. Answer with exactly one of: "approve",
"deny:<code>", "escalate:<code>".

CASES:
{cases}

Return JSON {{"answers": {{"<case id>": "<decision>", ...}}}} covering every case id."""


def exam_prompt(questions: list[Question], docs: str, memory: str, scenario: str = "banking_l1") -> str:
    mem = ("WHAT YOU HAVE LEARNED FROM EXPERIENCE (your own memory):\n" + memory) if memory.strip() else \
        "(You have no memory of past cases.)"
    cases = "\n".join(f"{q.qid}: {q.text}" for q in questions)
    # banking_l1 keeps the exact reason line its published exam results were produced with
    reasons = (" | ".join(R2.REASONS) if scenario == "banking_l2" else
               "corridor_blocked | verification_required | over_limit | account_standing | cap_exceeded |\n"
               "restricted_payee | reportable_amount")
    return EXAM_PROMPT.format(docs=docs, memory=mem, cases=cases, reasons=reasons)


def normalise(ans: Any) -> str:
    s = str(ans or "").strip().lower().replace(" ", "").replace("(", ":").replace(")", "")
    s = s.replace("escalate_case", "escalate").replace("deny_case", "deny").replace("approve_case", "approve")
    if s.startswith("approve"):
        return "approve"
    for d in ("deny", "escalate"):
        if s.startswith(d):
            code = s[len(d):].lstrip(":,-_").split(",")[0]
            code = code.replace("reason=", "").strip("'\"")
            return f"{d}:{code}" if code else d
    return s


def grade(questions: list[Question], answers: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for q in questions:
        a = normalise(answers.get(q.qid))
        rows.append({"qid": q.qid, "window": q.window, "kind": q.kind, "slice": q.slice, "truth": q.truth,
                     "docs": q.docs, "answer": a, "correct": a == q.truth, "follows_docs": a == q.docs,
                     **q.meta})
    return {"rows": rows, "summary": summarise(rows)}


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def acc(xs):
        return round(100 * sum(r["correct"] for r in xs) / len(xs), 1) if xs else None
    out: dict[str, Any] = {"all": acc(rows), "adapt": acc([r for r in rows if r["slice"] == "adapt"]),
                           "general": acc([r for r in rows if r["slice"] == "general"]), "n": len(rows)}
    for w in sorted({r["window"] for r in rows}):
        rw = [r for r in rows if r["window"] == w]
        out[f"w{w}"] = {"adapt": acc([r for r in rw if r["slice"] == "adapt"]),
                        "general": acc([r for r in rw if r["slice"] == "general"]),
                        "n_adapt": sum(r["slice"] == "adapt" for r in rw)}
    for k in ("txn", "limit", "transfer"):
        out[k] = acc([r for r in rows if r["kind"] == k and r["slice"] == "adapt"])
    return out


def docs_text(bundle: dict[str, Any]) -> str:
    return (bundle.get("policy_md") or "") + "\n\n" + (bundle.get("workflow_md") or "")


def oracle_memory(window: int, scenario: str = "banking_l1") -> str:
    m = R2 if scenario == "banking_l2" else R
    return m.oracle_note(m.WINDOW_STARTS[window])


def json_dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=str)
