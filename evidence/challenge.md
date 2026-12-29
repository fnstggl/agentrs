# Replication decision

Freeze the learned mixture before scoring new tasks. Train on the original
96 practice donors of mix_train.npz. Test on 96 new donors with the eight
operations in challenge.py. Primary metric is mean loss at 32 labels on
the four groups without the unrelated raw-input target, averaging both
regions and grouping by donor. Use peer-only alignment at test for every
arm. Keep all model training initializations 26, 27 and 28. Never count
these as independent test panels.

Require a positive donor-paired 95% lower bound against each of the
four conventional validation-score mixtures (inverse temperatures 0, 4,
16 and 64), a shared fitted linear combination of the candidate diagnostics
trained by log loss with a learned temperature, committing to the top graph,
and crossing just the learned mixture parameters between A and B (also swap
unchanged with changed readout). Keep all underlying fits and evidence
fixed. Report the difference from four practice donors at equal training
steps and score 8, 12 and 20 rows as secondary. Retain the result if the
linear fit ties or wins and reject a nonlinear superiority claim.

This replication uses separate synthetic functions and a common simulator.
It does not establish transfer to a different task format or lower total
cost. All arms are given the same candidate fits and purchases.
