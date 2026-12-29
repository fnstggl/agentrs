# Sign ambiguity in learned instructions

Protocol for fresh synthetic development data. Mixed_0 to mixed_11 informed
the hypothesis. The first nine diagnostic histories of signs.jsonl were
visible before writing this plan. They suggest a single arbitrary sign
choice can break composition. Do not use these as confirmation.

Run from the repository root with one thread per BLAS and PyTorch pool.

    python evidence/convention_study.py confirm_sign --fresh --blocks 12 --seed 867000 --n 4 --blind 0

Each independently trained history uses the same distribution as mixed.md,
with four recipients in each of old, switch and compose. No new family here.
The original policy buys 24 additional labels from 48 offers. The primary
comparison holds these rows fixed for every graph fit. Selection uses all
support labels and no query outcomes. Independent active and passive policies
also get their own rows. No data-dependent endpoint or early success stop.

Primary endpoint: mean reduction in 32-observation composition query MSE
using joint orientation and graph inference vs original, paired by training
history. Require the lower endpoint of paired 95% percentile bootstrap
(seed 233, 5000 resamples, 12 histories) above zero. Report the fraction of
true trees recovered and mean harm on old and switch. Flag any mean harm
above .01. Report the best pooled fixed orientation even if picked with
hindsight and the penalty for stripping both signs after graph selection.
These control whether a constant convention would suffice. The original
sign is control zero, a fixed rule. It still sees labels to select a graph.

Separate questions, same interval rule, exploratory. Does locking signs at
eight but continuing to update wiring cost performance? Does fixing the
whole graph at eight cost performance? What happens with replies from a
different task during graph selection, restored for final refitting?
Does learning the second operation on sixteen fresh tasks beat repeating
four tasks at equal training steps, and does that advantage grow from eight
to 32? The additional four selection tasks are common. Report nulls.

The orientation search evaluates four times as many candidate fits as the
original. Four separate fixed orientations together evaluate the same number
of candidate fits. Distinguish equal data, equal search count and elapsed
compute. Keep exact operations, role identities and correlation probes in
the judge. These results cannot establish general acquisition or recursion.
