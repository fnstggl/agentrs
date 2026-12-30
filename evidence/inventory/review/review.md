# Independent internal review of the 22c33783 pilot

From evidence/ with Python 3.12, NumPy 2.5.4, one BLAS thread and pipefail,
run `python inventory/review/reader.py | cmp - inventory/review/result.json`
and `python inventory/review/test_reader.py`. Local cost about three CPU
seconds plus one for the tests. All 15 corruptions were rejected.

Without application imports I reconstructed 24 histories, 768 tests costing
10,752 units, all 576 adaptive or blind predictions, D01 bytes against
hashes, readout fits and packed predictions. No differences. The probabilities
are in decoded polarity. The old station needs its namesake tool. Leaving
a different required tool out of otherwise full stock keeps that original
outcome fixed while changing the new response. The first eight tests hide
the mode. A full, unrefilled pair distinguishes it. The privileged program
achieved 128/128 every time. The exposed laws are simulated.

A conservative screen count per history is 7,141,056 hypothesis responses.
Count both adaptive prediction calls, dense mode-by-station mask tests,
all conditioning prefixes and four medoid simulations. Even adding two
512-by-512 three-job simulations stays below ten million by this measure.
The screen records no full execution counter. This estimate excludes
arithmetic, memory, training, overhead and VM work.

## A competing fit proposed before development outcomes

For returned equipment each slot is present for the final job with
probability q = 1 − .28 × .65². For two triples the agreement probability
is 1 − 2q³ + 2q raised to the size of their union, with the exponent
applying to q alone. Maximize posterior agreement per station subject
to a common surviving anchor. Use exact integer arithmetic and preserve
the multiplicity of physical plants explained by different anchors.
For depletion or unresolved mode, choose a posterior medoid from 512
draws on 512 unlabeled jobs. Preserve a compatible old plant. Never fit
to evaluation jobs.

Changed cases sum to 1,536 decisions across repeated buyers. At 16 the
challenger scored 1,219, the joint medoid 1,206 and its first sample
1,211. On the shared buyer the challenger scored 376/512 versus 405/512
for the joint medoid. With a new 32 fit the respective totals were 1,451
and 1,461 out of 1,536. Keep both. This pilot has only two generator
groups. The reported sample diversity is not an exact support count.

## Information limit

Under the declared uniform law there are 8 × 21⁵ equally likely latent
bindings for a changed plant. Exact physical support by inclusion-exclusion
is 8 × 21⁵ − 28 × 6⁵ + 56. With mode given, the second reply adds no mask
information. At 16 a decision tree has at most 256 leaves. Only 56 plants
have three compatible anchors. Others have at most two. Thus exact recovery
is bounded by 568 / 32,672,808. At 32 the bound from all anchor repeats
is (2²⁴ + 217,672) / 32,672,808, about 52%. These are population bounds
for exact identification under independent draws. Final-job accuracy can
be much higher. In the changed pilot the exact number of surviving plants
was 64,395 to 413,506 at 16 and one to 36 at 32. This is development
evidence only. No gate approval or external certification.
