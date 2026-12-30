# A useful subprogram and a failure to replace it

Frozen 346729d, synchronized host a3a5671. Author development experiment.
Forty cases from eight seeds, 200 buyer trajectories and 2160 scored fits
(see stats.txt for rows per case). All cases included. Eight recipient
resets cost 192 binary actions and 80 labelled bits in addition to the
donor. Never interpret this as eight individual binary examples.

With the inferred tap program from an earlier device the first eight
recipient traces gave 817/1024 exact held tails on cascades and 969/1024
on mixed devices. Removing the donor before search gave 533 and 572,
and replacing it by the other donor gave 533 and 559. At this point
11/16 transferred programs reproduced the operation for all possible
15-bit contexts, compared to 1/16 without transfer.

After sixteen resets the learned buyer scored 1024 and 1024, including
every possible context after both clean refits. Removing the subprogram's
output connection decreased exact held tails to 328 and 325 at 16.
Sham and restoration maintained the scores. But passive, disagreement,
trained blind, simple donor expansion and a fresh restart each solved
every related device as well. Only adversarial buying showed obvious
harm. No learned buyer win. A 32-refit cannot improve on 100 percent.

On misleading transfers, using the donor cost 136/1024 exact predictions
at eight. The continuing learner at 16 reached 872/1024, a new same-prior
search on those rows 917, full grammar 1024. All three bad locks had
nonzero train error (6, 12, 13 bits). The inner programs of the successful
full search were absent in each. As direct predictors they ranked at
best 14th, 196th and 364th. Training loss as a standalone predictor
does not measure utility inside a composition. The next test should
replace whole subprograms conditioned on the residual of the enclosing
computation. Preserve cold and exact rivals. G2 fails.

Reproduce with matched.py START 2 for START in 20401, 20403, 20405, 20407.
pack.unpack('data') returns the concatenated raw JSONL as bytes. Restore
practice.json by LZMA after base64 decoding training.txt. pilot00.txt
uses pack.unpack('pilot'). Run audit.py to reproduce all.txt, then
stats.py to reproduce stats.txt. Each all.txt value counts incorrect
final bits on 32768 possible contexts. Maximum lag is fourteen so these
cover every scored position. Regrading independently from typed operands
checks hashes, refitted outputs, forecasts and isolated deployments.
This is a second implementation by the same author. Comparisons share
training seeds and related problems. The hand-supplied operators span
the target class. Cost, leakage, novel structure and confirmation gates
remain binding. No sealed or human data used.
