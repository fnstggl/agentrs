# Training lock for the pair writer

Use the public practice sequences, with 500 extra episodes excluded
from gradients. Training sees the noisy 30 membership answers after
the openings and their submitted masks, in ordinary orientation.
For each chosen support length among 6, 10, 14, 20 and 24, update
only on the likelihood of the remaining reported bits, through the
known noise channel. No target graph, host or grader in the trainer.
The feature for an input contains a constant, the twelve centered
binary flags, and all pair products. Supply the two sums of each
feature, unweighted and weighted by the reported sign, divided by
the square root of the support size. These are additive statistics.
New evidence can undo previous estimates.

Use the code in lab/alias_writer.py. A shared pair encoder reads its
own statistics and a symmetric description of both endpoints.
Neighbor messages inform flag updates. A pooled state and messages
from the endpoints revise each edge. Train at width 24, batch 64,
AdamW learning rate .002, gradient norm limit 3. Keep the last
parameters with 100, 1,000, 10,000 accessible episodes at steps 100,
600, 3,000. The shuffled negative uses a cyclic roll of complete
reported series among the available episodes. The prefix and its
own held replies remain together while their correspondence with
inputs is destroyed. Fix all sampling seeds independent of evaluation.
Lock the final ordinary model even if an earlier one scores better.
Round 32 times each bounded output to an integer for the VM. A
strictly positive signed sum makes the delayed assignment. A
fixed negative decision on a tie. Track noise likelihood, bit
accuracy, gradient norms, optimizer and checkpoint costs, stopped
and resumed parity. This small shared model is a feasibility
intervention. No scale or convergence claim.
