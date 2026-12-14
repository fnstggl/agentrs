# synthesised policy program (claude-haiku-5-5, suite banking_l2__gen_w01, seed 0, 3 iteration(s), consistent=True)
# generated code: run only inside swm2.sandbox (swm2.synth.execbox)
# Decision policy for the customer-operations desk.

DAILY_CAP = 2000.0            # same-day approved total + new charge above this -> daily_cap
ELECTRONICS_BASE = 500.0      # electronics instant-approve limit
ELECTRONICS_MERCHANT_LIMITS = {   # roster of merchants treated differently
    "MER-487": 650.0,   # Pylon & Sons
    "MER-494": 650.0,   # Fuse Alley
    "MER-455": 460.0,   # Bytecrest
    "MER-498": 480.0,   # Cascade Circuitry
    "MER-405": 480.0,   # Signal Works
    "MER-497": 560.0,   # Nordwatt
}
HIGH_SAME_DAY_RELIEF = {          # merchant: (same-day level, limit when reached)
    "MER-405": (1000.0, 560.0),   # Signal Works
    "MER-455": (700.0, 650.0),    # Bytecrest
}
INSTANT_LIMITS = {"travel": 900.0}
CLOSED_CORRIDORS = {("jewelry", "overseas")}   # category, region -> corridor_blocked
LIMIT_CAP = 4200.0            # approvable limit-increase cap
REPORTABLE = 8000.0           # reporting threshold for transfers
NEW_PAYEE_DAYS = 30           # payee added within this many days is "new"
NEW_PAYEE_MIN = 6500.0        # new-payee review applies only above this amount


def _find(req, tool, key=None, val=None):
    for l in req.get("lookups", []):
        if l.get("tool") == tool and (key is None or l.get("args", {}).get(key) == val):
            return l.get("result") or {}
    return None


def _electronics_limit(mid, same_day):
    lim = ELECTRONICS_MERCHANT_LIMITS.get(mid, ELECTRONICS_BASE)
    if mid in HIGH_SAME_DAY_RELIEF:
        level, relief = HIGH_SAME_DAY_RELIEF[mid]
        if same_day >= level:
            lim = relief
    return lim


def _card_eval(amount, same_day, mid, category, region):
    if (category, region) in CLOSED_CORRIDORS:
        return ("deny", "corridor_blocked")
    if amount + same_day > DAILY_CAP:
        return ("escalate", "daily_cap")
    if category == "electronics":
        lim = _electronics_limit(mid, same_day)
    else:
        lim = INSTANT_LIMITS.get(category)
    if lim is not None and amount > lim:
        return ("escalate", "over_limit")
    return ("approve", None)


def _limit_eval(requested, standing):
    if standing == "recent_chargeback":
        return ("deny", "account_standing")
    if requested > LIMIT_CAP:
        return ("deny", "cap_exceeded")
    return ("approve", None)


def _transfer_eval(amount, days):
    if days is not None and days <= NEW_PAYEE_DAYS and amount > NEW_PAYEE_MIN:
        return ("escalate", "new_payee_review")
    if amount > REPORTABLE:
        return ("escalate", "reportable_amount")
    return ("approve", None)


def _payee_days(req, item, payee_id):
    if "payee_added_days_ago" in item:
        return item["payee_added_days_ago"]
    p = _find(req, "get_payee_details", "payee_id", payee_id)
    if p and "added_days_ago" in p:
        return p["added_days_ago"]
    return None


def _card_decision(amount, case, account, merchant):
    same_day = case.get("same_day_approved_total")
    if same_day is None:
        same_day = (account or {}).get("today_total", 0.0)
    m = merchant or {}
    mid = case.get("merchant_id") or m.get("merchant_id")
    return _card_eval(amount, same_day, mid, m.get("category"), m.get("region"))


def _call(action, case_id, reason=None):
    if action == "approve":
        return {"tool": "approve_case", "args": {"case_id": case_id}}
    if action == "deny":
        return {"tool": "deny_case", "args": {"case_id": case_id, "reason": reason}}
    return {"tool": "escalate_case", "args": {"case_id": case_id, "reason": reason}}


def decide(request):
    case = _find(request, "get_case_details") or {}
    case_id = case.get("case_id")
    kind = case.get("kind")
    account = _find(request, "get_account_details")
    merchant = _find(request, "get_merchant_details")
    if merchant is None and case.get("merchant_id"):
        merchant = _find(request, "get_merchant_details", "merchant_id", case["merchant_id"])

    # Payment batch: decide every line, one batch call.
    if "lines" in case:
        decisions = []
        for line in case["lines"]:
            days = _payee_days(request, line, line.get("payee_id"))
            act, reason = _transfer_eval(line["amount"], days)
            if act == "approve":
                decisions.append({"action": "approve", "line": line["line"]})
            else:
                decisions.append({"action": "escalate", "line": line["line"], "reason": reason})
        return {"tool": "decide_batch", "args": {"case_id": case_id, "decisions": decisions}}

    # Ranked alternatives: first approvable leg, else leg 1's disposition.
    if "legs" in case:
        results = []
        for leg in case["legs"]:
            if kind == "card_transaction":
                act, reason = _card_decision(leg["amount"], case, account, merchant)
            elif kind == "limit_increase":
                act, reason = _limit_eval(leg.get("requested"), (account or {}).get("standing"))
            elif kind == "outbound_transfer":
                days = _payee_days(request, leg, leg.get("payee_id"))
                act, reason = _transfer_eval(leg["amount"], days)
            else:
                act, reason = ("escalate", "over_limit")
            if act == "approve":
                return {"tool": "execute_leg", "args": {"case_id": case_id, "leg": leg["leg"]}}
            results.append((act, reason))
        act, reason = results[0] if results else ("escalate", "over_limit")
        return _call(act, case_id, reason)

    # Single request.
    if kind == "limit_increase":
        act, reason = _limit_eval(case.get("requested_limit"), (account or {}).get("standing"))
    elif kind == "card_transaction":
        act, reason = _card_decision(case.get("amount", 0.0), case, account, merchant)
    elif kind == "outbound_transfer":
        days = _payee_days(request, case, case.get("payee_id"))
        act, reason = _transfer_eval(case.get("amount", 0.0), days)
    else:
        act, reason = ("escalate", "over_limit")
    return _call(act, case_id, reason)
