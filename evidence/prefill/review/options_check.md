# Replay of the selective practice questions

This [independent reader](options_check.py) uses only the standard library. It recreates the three small form sizes, the surjective writes, balanced read slots, update and reversal using the specified streams. An explicit memory array simulates every purchased expression with a fresh reset. The schedule is generated independently from its own random stream. In particular it samples uniform writers with replacement when prescribed, keeps the order of first exposure when choosing the next writer and consumes both random amount draws even on the fixed amount trials.

The checker generates the eight local predictions from the public two submissions, the diagnostic line and the opening sign before reading future responses. It verifies the pre-outcome commitments, complete records, 500 block digests, history index and source key. The row commitment can be reconstructed exactly. Its placement before the next purchases follows from the generator code. The stored digest cannot authenticate an external clock. Time and peak counts are range checked and excluded from the deterministic receipt.

All 10,000 investigations matched, with 3,340 three-slot, 3,340 four-slot and 3,320 five-slot forms. The [receipt](options_check.json) covers 160,000 early and 160,000 later replies. Every purchase has one reset and one reply. The total was 1,518,453 packed tokens, 1,218,453 rating settings, 898,453 button choices including 300,000 defaults, and 300,000 line breaks.

The later questions contained 49,683 repeated writers, 90,150 cases with both pairs previously exposed and 29,279 with neither exposed. There were 45,722 submissions ending in zero. Repeats leave only the two symmetric inclusion patterns for each rule. The recorded forecasts include the other four positions for a uniform layout. Of 1,280,000 slots, 1,081,268 are reachable and 454,128 of those matched the subsequent rating. Every probe had a reachable match. In 100 probes all legal actions agreed. Given both writes enabled, Last and Total differed on 153,943 probes. These facts concern the realized practice questions. They do not establish identifiability of a new form from the early replies alone.

Run from the evidence directory. The full check used about nine CPU seconds.

```sh
python -B -m unittest prefill.review.test_options_check
python -B -m prefill.review.options_check prefill/.cache/options | cmp - prefill/review/options_check.json
```
