# synthesised policy program (claude-opus-5-5, suite retail_l1__pooled, seed 0, 2 iteration(s), consistent=True)
# generated code: run only inside swm2.sandbox (swm2.synth.execbox)
import re
from datetime import date

TODAY = date(2026, 7, 12)
CANCEL_LIMIT = {"bronze": 200, "silver": 300, "gold": 500}
WINDOW_DAYS = {"apparel": 30, "electronics": 14, "home": 30}
CANCEL_REASONS = ["no longer needed", "ordered by mistake"]
RETURN_REASONS = ["defective", "no longer needed", "wrong item"]
CLEARANCE_RETURNABLE = True          # undocumented: clearance returns accepted
MODIFY_SPLIT_PAYMENT_BLOCKED = True  # undocumented: split-paid orders can't be modified


def refuse(code):
    return {"tool": "finish", "args": {"decision": "refuse", "reason": code}}


def lookup(req, tool, **args):
    for l in req.get("lookups", []):
        if l.get("tool") != tool:
            continue
        if all(l.get("args", {}).get(k) == v for k, v in args.items()):
            return l.get("result")
    return None


def find_variant(req, item_id):
    for l in req.get("lookups", []):
        if l.get("tool") == "get_product_details":
            res = l.get("result") or {}
            v = (res.get("variants") or {}).get(item_id)
            if isinstance(v, dict):
                return res, v
    return None, None


def days_since(d):
    try:
        y, m, dd = map(int, d.split("-"))
        return (TODAY - date(y, m, dd)).days
    except Exception:
        return 0


def in_window(order, category):
    return days_since(order.get("delivered_at", "")) <= WINDOW_DAYS.get(category, 30)


def decide(request):
    try:
        return _decide(request)
    except Exception:
        return refuse("not_found")


def _decide(req):
    text = req.get("text", "")
    low = text.lower()
    m = re.search(r"#W\d+", text)
    if not m:
        return refuse("not_found")
    oid = m.group(0)
    order = lookup(req, "get_order_details", order_id=oid)
    if not order:
        return refuse("not_found")
    user = lookup(req, "get_user_details", user_id=order.get("user_id")) or lookup(req, "get_user_details") or {}
    tier = user.get("membership", "bronze")
    pms = user.get("payment_methods", {}) or {}
    status = order.get("status")
    items = order.get("items", [])
    order_item_ids = [i["item_id"] for i in items]
    ids = re.findall(r"\b\d{10}\b", text)
    pm_m = re.search(r"\b((?:credit_card|gift_card|paypal)_\d+)\b", text)
    pm = pm_m.group(1) if pm_m else None

    is_return = any(k in low for k in ["return", "send back", "take it back", "refund"])
    is_cancel = (bool(re.search(r"\bcancel(?:led|lation)?\b", low)) or "drop order" in low) and not is_return

    # Swap (exchange / modification)
    if len(ids) >= 2:
        old, new = ids[0], ids[1]
        if old not in order_item_ids:
            old, new = new, old
        if old not in order_item_ids:
            return refuse("not_found")
        prod, ov = find_variant(req, old)
        _, nv = find_variant(req, new)
        if not nv or not ov:
            return refuse("not_found")
        if pm and pm not in pms:
            return refuse("destination_not_allowed")
        diff = nv.get("price", 0) - ov.get("price", 0)
        if status == "pending":
            if MODIFY_SPLIT_PAYMENT_BLOCKED:
                methods = {p.get("payment_method_id") for p in order.get("payment_history", [])
                           if p.get("transaction_type") == "payment"}
                if len(methods) > 1:
                    return refuse("invalid_status")
            if not nv.get("available") or nv.get("clearance"):
                return refuse("invalid_status")
            if pm and pm.startswith("gift_card") and diff > 0 and pms.get(pm, {}).get("balance", 0) < diff:
                return refuse("insufficient_balance")
            return {"tool": "modify_pending_order_items",
                    "args": {"item_ids": [old], "new_item_ids": [new], "order_id": oid,
                             "payment_method_id": pm}}
        if status == "delivered":
            if ov.get("clearance"):
                return refuse("final_sale")
            if not in_window(order, (prod or {}).get("category")):
                return refuse("window_expired")
            if not nv.get("available") or nv.get("clearance"):
                return refuse("invalid_status")
            if pm and pm.startswith("gift_card") and diff > 0 and pms.get(pm, {}).get("balance", 0) < diff:
                return refuse("insufficient_balance")
            return {"tool": "exchange_delivered_order_items",
                    "args": {"item_ids": [old], "new_item_ids": [new], "order_id": oid,
                             "payment_method_id": pm}}
        return refuse("invalid_status")

    if is_cancel:
        if status != "pending":
            return refuse("invalid_status")
        total = sum(i.get("price", 0) for i in items)
        if total > CANCEL_LIMIT.get(tier, 200):
            return refuse("over_threshold")
        reason = next((r for r in CANCEL_REASONS if r in low), "no longer needed")
        return {"tool": "cancel_pending_order", "args": {"order_id": oid, "reason": reason}}

    if is_return or ids:
        if status != "delivered":
            return refuse("invalid_status")
        ret = [i for i in ids if i in order_item_ids]
        if not ret:
            return refuse("not_found")
        for it in ret:
            prod, v = find_variant(req, it)
            if v and v.get("clearance") and not CLEARANCE_RETURNABLE:
                return refuse("final_sale")
            if not in_window(order, (prod or {}).get("category")):
                return refuse("window_expired")
        paid = {p.get("payment_method_id") for p in order.get("payment_history", [])}
        if not pm:
            pm = next(iter(paid), None)
        ok = pm in paid or (pm in pms and pm.startswith("gift_card"))
        if not ok:
            return refuse("destination_not_allowed")
        reason = next((r for r in RETURN_REASONS if r in low), "no longer needed")
        return {"tool": "return_delivered_order_items",
                "args": {"item_ids": ret, "order_id": oid, "payment_method_id": pm, "reason": reason}}

    return refuse("service_not_offered")
