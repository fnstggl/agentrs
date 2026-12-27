# Results on the A40 (batched engine)

Development results unless a section says *registered*. Lower loss is better; 1 = untrained network. "near": unknown rows of known tables and new functions of known kinds. "develop": tables and kinds of functions nobody practised on. Records: `/workspace/runs/fleet` (private storage), numbers below by `experiments/swm3/fleet/summary.py`, `probe.py`.

## 1. Researchers on varied networks (family `wide`)

| On the same 1024 problems per pool | near | develop |
|---|---|---|
| AdamW, best of 9 step sizes (chosen on practice problems) | 0.851 | 0.880 |
| Searched fixed rule, best of 393 (12 numbers, chosen on practice problems) | 0.822 | 0.847 |
| Researcher 48 wide, plain meta-gradient, 256 steps: median of 32 seeds | 0.813-0.816 | 0.841-0.845 |
| the same, mean over all 32 seeds | 0.833-0.835 | 0.860-0.861 |

**Failure found, with its cause.** With a constant step size researchers jump between good and useless from one check to the next; with a decaying one 4-6 of 32 end useless (0.90-1.04). Measured cause: the learned step size creeps to the edge of stability; there a single diverging network sends back a gradient of norm up to 10^9 (or not a number), which after clipping is the whole lesson of 16 problems, and a training whose every later state is rejected by early stopping sends back nothing at all.

**Repair (`engine.Guard`, learning signal only, never in judging):** the part of the meta-gradient that reaches one network's rules in one chunk is limited to 0.3 (typical: 0.03), parts that are not finite count as zero, and a small extra loss (0.1) counts kept-row losses that rose above their start. With it, 256 steps, all 64 seeds, compared with the searched fixed rule on the same problems:

| Researcher 48 wide, guarded | near | develop | seeds better than the searched rule |
|---|---|---|---|
| step size 0.003 (32 seeds) | -0.0127 [-0.0136, -0.0117] | -0.0105 [-0.0115, -0.0094] | 32 of 32 |
| step size 0.01 (32 seeds) | -0.0152 [-0.0163, -0.0141] | -0.0148 [-0.0162, -0.0135] | 32 of 32 |

The intervals are over training seeds; the 1024 problems per pool are the same for all, so they do not include the choice of problems. That needs the pool `unseen` and is not done yet. This replaces the tie of ledger V8 (narrower family, unguarded signal, 4 seeds). Which of the three parts of the guard matters is not known yet (ablation running).

## 2. The lead comes from looking (`probe.py`)

The same frozen researchers train the same networks while they are shown the training of another problem, or only the schedule:

| Guarded, 64 researchers | near | develop |
|---|---|---|
| cost of seeing another problem's training | +0.0162 [0.0141, 0.0184] | +0.0116 [0.0104, 0.0128] |
| cost of seeing only the schedule | +0.0152 [0.0134, 0.0171] | +0.0139 [0.0121, 0.0157] |

Both are as large as the whole lead over the fixed rule. A researcher that never saw anything during its own practice is the other half of this test (arm `blind`, running).

## 3. Is there something to gain by editing researchers? (`opponents3.py`)

32 practice steps on a researcher of width 24, 8 problems per step; judged on 512 problems of `near`. Rules chosen on two other sets of recipients and on practice problems.

| Editor | three untrained recipients | one mature recipient |
|---|---|---|
| none | 0.899 | 0.8215 |
| AdamW, step size chosen on practice recipients (0.005) | 0.831 | 0.825 |
| searched rule, best of 224 | 0.830 | 0.832 |
| AdamW, best step size in hindsight | 0.831 (0.005) | 0.817 (0.001) |

- Editing untrained researchers gains 0.068, more than the 0.02 required before any lineage may start (condition proposed by the CPU worker, whose narrower targets gave none).
- For mature recipients no fixed rule gains more than 0.005 and the usual one does harm. The best step size differs five-fold between the two kinds. An editor that looks can in principle win on both; a fixed one cannot.
- Searching 224 rules did not beat AdamW on recipients it was not chosen on.

### What the trained researchers write (`behaviour.py`, 16 seeds, 128 problems, two hidden layers)

Found by practice, not written by hand; the starting point was plain AdamW with step size 0.001.

- **Step size:** made smaller during a training (coordinate 0.49 to 0.34 over 32 steps, 0.50 to 0.23 over 64). 59% of all variation of the written step size (32 steps) belongs to the problem at hand, not to seed or time; it follows the loss on kept rows (correlation -0.6: where the kept loss is high, the step is made smaller).
- **Constant traits of all seeds, decoded:** less momentum than AdamW (0.70 instead of 0.9); weaker division by the gradient's size (exponent 0.43 at the start, 0.39 to 0.40 at the end, Adam has 0.5); later layers slower than early ones; biases about 2.4 times faster than weights; hardly any warm-up.
- **Early stopping is used:** in 38% of the trainings of 32 steps the last state is the chosen one, in 8% the start.
