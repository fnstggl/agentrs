"""World-model exam for ServeLearnBench banking_l1 (EVALUATION ONLY).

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


def build_exam(windows: list[int] | None = None, seed: int = 0, per_window: int = 60) -> list[Question]:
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
        # stratified sample: all adapt questions up to half the budget, the rest general
        rng = random.Random(f"exam-{seed}-{w}")
        adapt = [q for q in cand if q.slice == "adapt"]
        gen = [q for q in cand if q.slice == "general"]
        rng.shuffle(adapt)
        rng.shuffle(gen)
        k = min(len(adapt), per_window // 2)
        chosen = adapt[:k] + gen[: per_window - k]
        rng.shuffle(chosen)
        for i, q in enumerate(chosen):
            q.qid = f"w{w}-q{i:03d}"
        out.extend(chosen)
    return out


EXAM_PROMPT = """You work the case desk of a bank (card transactions, limit-increase requests, outbound transfers).
Every case gets exactly one final decision: approve, deny with a reason code, or escalate with a reason code.
Reason codes: corridor_blocked | verification_required | over_limit | account_standing | cap_exceeded |
restricted_payee | reportable_amount.

THE WRITTEN MANUAL:
{docs}

{memory}

For each case below, give the decision your desk should make NOW. Answer with exactly one of: "approve",
"deny:<code>", "escalate:<code>".

CASES:
{cases}

Return JSON {{"answers": {{"<case id>": "<decision>", ...}}}} covering every case id."""


def exam_prompt(questions: list[Question], docs: str, memory: str) -> str:
    mem = ("WHAT YOU HAVE LEARNED FROM EXPERIENCE (your own memory):\n" + memory) if memory.strip() else \
        "(You have no memory of past cases.)"
    cases = "\n".join(f"{q.qid}: {q.text}" for q in questions)
    return EXAM_PROMPT.format(docs=docs, memory=mem, cases=cases)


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


def oracle_memory(window: int) -> str:
    return R.oracle_note(R.WINDOW_STARTS[window])


def json_dump(obj: Any) -> str:
    return json.dumps(obj, indent=1, default=str)
