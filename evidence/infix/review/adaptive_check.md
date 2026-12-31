# Checking the interactive calibration tree

The [audit](adaptive_check.py) runs the supplied buyer unmodified. Its callback accepts a packed list, checks the question, and returns one integer. The buyer gets no group number, clock, teacher annotations, other buyer outputs or model parameters. The audit uses the independent strongest-first reduction in [preflight_check.py](preflight_check.py), memoized after translating the physical keys to their equal-meaning keys in the identity dictionary.

Both signs were tested for each of the 559,873 possibilities after grouping the buttons by primitive behavior. The [receipt](adaptive_check.json) includes a digest of the raw replies after isolation. At each depth the check indexes a proposed next word by only the **previous** coded replies. It requires the same action at every recurrence. After the 21 fixed requests there were 1, 3, 12, 72, 432, 2,592, 15,552 and 93,312 distinct histories asking one more question per polarity. Immediate stopped after two extra questions. Each structural device used exactly eight. Every returned dictionary was exact up to the irrelevant rank assignment under immediate evaluation. The literal 1 fixes the readout uniquely even when the other ratings happen to equal 3.

The exhaustive runs assign consecutive triples to each function in turn. For an arbitrary bijective dictionary, replace each canonical triple by the increasing list of physical button indices having that function. A missing button 20 is last in its triple and fills the only deficit of one. These lists are precisely what the buyer builds from the isolated replies. The subsequent templates use only positions in those lists and ranks recovered so far. Replacing each button by its corresponding physical position preserves every operation, level and answer, so the audit covers arbitrary interleavings by relabeling. The extra 1,008 synthetic tests place each of the 21 codes at the unmeasured last position and exercise both stopping policies, both signs and all styles.

The 29-purchase bound applies when the multiplicity shortcut is enabled with `all_keys=False`. It uses 89 packed ratings and 60 key settings on each structural run. Immediate costs 23 purchases. The default measures all buttons and costs one additional purchase. This is a noiseless prior-specific identification result. It gives no guarantee after only 16 purchases or outside the stated operation multiplicities. The check concerns the buyer's observable schedule and decoded model. It does not certify wall-clock isolation of arbitrary Python callbacks.

Run the short adversarial tests or reproduce the sweep from the evidence directory. The full sweep used about 108 CPU seconds on a single thread.

```sh
OPENBLAS_NUM_THREADS=1 python -B -m unittest infix.review.test_adaptive_check
OPENBLAS_NUM_THREADS=1 python -B -m infix.review.adaptive_check | cmp - infix/review/adaptive_check.json
```
