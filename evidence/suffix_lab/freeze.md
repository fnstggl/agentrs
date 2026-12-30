# Implementation lock

Training is complete on 64 practice cases. Decode train.xz.b64 by base64
then xz to suffix_lab/train.jsonl before running python -m suffix_lab.final.
The practice generator is python -m suffix_lab.buyer. Log timings vary.
Training used 32 goals per action. stop/random/balance/probe whole-stream
totals on arithmetic were 352/512/512/512 and on text 400/451/423/410
out of 512. Both null controls saturated. No new evaluation cases yet.

One early integrity test tried a conflicting first bit as an example of
later disproof. The consistency guard rejected non-deterministic input.
Keep that rejection and separately change an unobserved final bit in
test_reject_stale. No practice or evaluation was run on the failed test.
A conventional solver includes an even-pivot reduction for missing first
symbols, censored at 1,024 solutions per transform, weights 0..95.
Both search methods fall back to ordinary merge on failure.

The swap rotates graph features one position forward in the declared
order integer, unicode, keep, inverse, shift, toggle within each seed.
The two unseen variants share weights. The second toggles if both previous
latent bits were one. For probing, use the pilot schedule. The buyer's fee
is in units of whole-word success. Report paired empirical differences.
With n=16 per class bounded intervals may be uninformative. A tie vetoes.
No extrapolation from diagnostic CPU times. The buyer has one block choice.
A stop never earns post-stop labels for buyer utility. Additional evidence
is available to all mandatory fits and the strong restart. At 16 and 32
report both the same locked artifact and the actual revision path.
