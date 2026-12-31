# Rejected initial late comparison

The [initial diagnostic](late.py) stored original selections with
keys 16, 24 and 32. It then added intervention results with keys 25
through 32. Key 32 was used twice. All 240 counterfactual sets are
intact. Their original final selection was lost **in this diagnostic
copy**. The original [full lock](select.py) and all [judged
deployments](judge.py) are separate and unchanged.

The consistency guard on deployment detected the first differing
answers at fixed, group zero, Last, after three coincident direct
outputs. Preserve the three partial receipts and mark the whole v1
comparison invalid. Do not count them as measured outcomes.

[Recovery](late_recover.py) keeps the purchased counterfactual
records byte-equivalent as JSON values. It names them swap25 through
swap32. Rerun the original 32 selection from its original recorded
prefix, require agreement in graph and statistics with the immutable
selection, then insert it under its distinct key. Require all 13
unique entries, matching prefix commitments and distinct purchases
before scoring. Validate the fresh results against the original
16 and 32 deployments. No new device purchases for the repair.
Keep the original and corrected CPU bills separately. The failed
partial row was detected before storage so its CPU is unmetered.
