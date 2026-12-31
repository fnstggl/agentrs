# Additional pooled reference before pilot scoring

On separate synthetic fixtures a fresh optimization at 32 sometimes
missed a correct program recovered at 16. Keep the registered fresh
fit in its own column. Also re-score every exposed 16 and 32 survivor
on all 32, refitting sign and minimizing absolute error. Prefer the
fresh program in ties, then earlier entries in the returned lists.
Pay for both searches, assembling the joint shortlist, rebuilding and
refitting. This additional reference cannot affect selection at 16
or the later readout of the graph locked at 16. It can block an
advantage over the fresh solver alone. No pilot replies informed
this addition.
