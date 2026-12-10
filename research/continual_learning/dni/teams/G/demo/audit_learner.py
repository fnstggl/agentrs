"""Static audit of the learner package (DEMO_DESIGN §7.3): no environment import, no domain vocabulary, no field
regexes. Run: python demo/audit_learner.py demo/*.py  -> exit 1 on any finding."""
import re
import sys

FORBIDDEN = ["groceries", "utilities", "dining", "fitness", "electronics", "travel", "jewelry", "gift_cards",
             "pharmacy", "software", "account_standing", "restricted_payee", "corridor_blocked",
             "verification_required", "cap_exceeded", "tenure_insufficient", "over_limit", "reportable_amount",
             "new_payee_review", "payee", "amount", "limit", "verification", "standing", "tenure", "mcc_group",
             "kyc_level", "acct_flag", "beneficiary", "ask_limit", "ACC-", "TXN-", "TRF-", "LIM-", "MER-", "PAY-",
             "overseas", "domestic", "chargeback", "approve", "deny", "escalate", "policydesk"]
bad = []
for path in sys.argv[1:]:
    if path.endswith("audit_learner.py"):
        continue
    src = open(path).read().lower()
    for w in FORBIDDEN:
        for mm in re.finditer(re.escape(w.lower()), src):
            line = src.count("\n", 0, mm.start()) + 1
            bad.append(f"{path}:{line}: '{w}'")
print("\n".join(bad) if bad else "audit_learner: PASS (no domain vocabulary, no environment import)")
sys.exit(1 if bad else 0)
