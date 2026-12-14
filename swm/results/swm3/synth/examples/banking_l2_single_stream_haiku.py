# synthesised policy program (claude-haiku-5-5, suite banking_l2__fix6_banking_l2_w0_r1, seed 0, 1 iteration(s), consistent=True)
# generated code: run only inside swm2.sandbox (swm2.synth.execbox)
# Documented policy with inferred edits (see cases).
CATEGORY_LIMITS = {"electronics": 700.0, "travel": 1000.0}   # documented: 500 / 1200
DAILY_CAP_TOTAL = 2000.0          # amount + same-day approved total above this -> daily_cap
CORRIDOR_BLOCKED = {("jewelry", "overseas")}
APPROVABLE_CAP = 4200.0
REPORTING_THRESHOLD = 8000.0
NEW_PAYEE_DAYS = 30
NEW_PAYEE_REVIEW_MIN = 7000.0     # documented: any amount for new payees


def _get(lookups, tool, key=None, val=None):
    """First lookup result for a tool (optionally matching one argument)."""
    fallback = None
    for lk in lookups or []:
        if lk.get("tool") != tool:
            continue
        res = lk.get("result") or {}
        if key is None:
            return res
        if (lk.get("args") or {}).get(key) == val:
            return res
        if fallback is None:
            fallback = res
    return fallback or {}


def _card_verdict(amount, same_day, category, region):
    if (category, region) in CORRIDOR_BLOCKED:
        return ("deny", "corridor_blocked")
    if amount + (same_day or 0.0) > DAILY_CAP_TOTAL:
        return ("escalate", "daily_cap")
    lim = CATEGORY_LIMITS.get(category)
    if lim is not None and amount > lim:
        return ("escalate", "over_limit")
    return ("approve", None)


def _limit_verdict(requested, standing):
    if standing == "recent_chargeback":
        return ("deny", "account_standing")
    if requested > APPROVABLE_CAP:
        return ("deny", "cap_exceeded")
    return ("approve", None)


def _transfer_verdict(amount, added_days):
    if added_days is not None and added_days <= NEW_PAYEE_DAYS and amount >= NEW_PAYEE_REVIEW_MIN:
        return ("escalate", "new_payee_review")
    if amount > REPORTING_THRESHOLD:
        return ("escalate", "reportable_amount")
    return ("approve", None)


def _call(verdict, case_id, leg=None):
    v, reason = verdict
    if v == "approve":
        if leg is not None:
            return {"tool": "execute_leg", "args": {"case_id": case_id, "leg": leg}}
        return {"tool": "approve_case", "args": {"case_id": case_id}}
    tool = "deny_case" if v == "deny" else "escalate_case"
    return {"tool": tool, "args": {"case_id": case_id, "reason": reason}}


def decide(request):
    lookups = request.get("lookups") or []
    case = _get(lookups, "get_case_details")
    cid = case.get("case_id")
    account = _get(lookups, "get_account_details", "account_id", case.get("account_id"))
    kind = case.get("kind")

    # Payment batch: each line decided by the transfer rules.
    if kind == "payment_batch" or "lines" in case:
        decisions = []
        for ln in case.get("lines", []):
            v = _transfer_verdict(ln.get("amount", 0.0), ln.get("payee_added_days_ago"))
            if v[0] == "approve":
                decisions.append({"action": "approve", "line": ln["line"]})
            else:
                decisions.append({"action": "escalate", "line": ln["line"], "reason": v[1]})
        return {"tool": "decide_batch", "args": {"case_id": cid, "decisions": decisions}}

    # Ranked alternatives: first approvable leg; otherwise first leg's decision.
    if "legs" in case:
        verdicts = []
        for leg in case.get("legs", []):
            if kind == "limit_increase":
                v = _limit_verdict(leg.get("requested", 0.0), account.get("standing"))
            elif kind == "outbound_transfer":
                payee = _get(lookups, "get_payee_details", "payee_id", leg.get("payee_id"))
                added = leg.get("payee_added_days_ago", payee.get("added_days_ago"))
                v = _transfer_verdict(leg.get("amount", 0.0), added)
            else:
                merchant = _get(lookups, "get_merchant_details", "merchant_id", case.get("merchant_id"))
                same_day = case.get("same_day_approved_total", account.get("today_total", 0.0))
                v = _card_verdict(leg.get("amount", 0.0), same_day,
                                  merchant.get("category"), merchant.get("region"))
            verdicts.append((leg.get("leg"), v))
        for num, v in verdicts:
            if v[0] == "approve":
                return _call(v, cid, leg=num)
        return _call(verdicts[0][1], cid)

    # Single request.
    if kind == "limit_increase":
        v = _limit_verdict(case.get("requested_limit", 0.0), account.get("standing"))
    elif kind == "outbound_transfer":
        payee = _get(lookups, "get_payee_details", "payee_id", case.get("payee_id"))
        v = _transfer_verdict(case.get("amount", 0.0), payee.get("added_days_ago"))
    else:
        merchant = _get(lookups, "get_merchant_details", "merchant_id", case.get("merchant_id"))
        same_day = case.get("same_day_approved_total", account.get("today_total", 0.0))
        v = _card_verdict(case.get("amount", 0.0), same_day,
                          merchant.get("category"), merchant.get("region"))
    return _call(v, cid)
