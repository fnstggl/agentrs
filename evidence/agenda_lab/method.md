# Practice only, no buyer or gate score

Prior fit on 8,000 independently generated arithmetic trees. For each
usable tree select a subtree. Compare its contribution and substituting
different unfinished expressions on 32 withheld training outputs, measuring
accuracy change from replacing that subtree by an input. The predictor
sees summaries of candidate values versus observed target values on
a disjoint prefix. It learns a search priority, never the true formula
at deployment. Counterfactual credit depends on the other branches of
the generating program during practice. One 48-unit hidden layer. The
vocabulary and unrolling schedule are engineered.

Check 24 practice seeds 7200..7223 at 3, 5, and 6 operations, without
filtering out reducible or constant tasks. Generate all pairs of retained
intermediates within each tree size, remove matching output vectors on
paid examples and retain ten per size. Compare ranking by absolute
error, exact count, random and learned value. Continue after 8 and 12
examples by reading the existing layers, or use one wider pass with
the same model at 16 or 32. Record CPU, primitive operations, coverage
of each hidden subtree in the generated set and after truncation, and
scores on 128 unseen random inputs. Instrumentation may only observe,
never choose the program. Reproduce every decision without it. The wider
arm is a headroom check. This is not work matching. The short arm is
a shallow beam, not an exhaustive solver. Stop before a campaign if
the proposal score cannot preserve useful terms. Keep every failure.
