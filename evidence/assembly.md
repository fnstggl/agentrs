# Learning a reusable instruction with unknown input assignments

Run `node evidence/assembly.js > result.json` with Node 24.24.0. The three
assembly_*.jsonl files hold result.data by idx (one training seed per line).
assembly_results.json holds the other keys with timing information. For raw
records use the corresponding rows and example keys in each line. V8 runs
can differ on near-ties in active purchase order. The gradient check uses
centered finite differences. An independent rerun in another V8 environment
gave 0.015983 vs 0.015980 mean squared error on the deeper endpoint.

Each of three laws has four independent training seeds. In each training
stream four initial tasks provide 32 noisy rows each. One continuation has
12 additional tasks at 32 rows each, the other repeats the first four.
The task index sampler, optimizer steps and candidate counts match. No
task provides an operation or binding label. The latent task graph is
an ordered sequence without replacement. A learned two-input function
is applied repeatedly then an unknown linear output is fitted per task.
The graph family, shared function assumption and polynomial basis are
provided. Each example has four candidate input columns in practice and
six at evaluation. Practice graphs have two or three leaves. Evaluation
graphs have four. All 510 graphs with two to four leaves are considered.

Learning minimizes a soft minimum across graphs of squared profile loss
after fitting a slope and intercept, annealing the temperature. There is
a small ridge term on the slope. A two-leaf function is ambiguous under
sign reversal and argument exchange. Keep both signs and orders, score
the four alternatives per start on all practice tasks and refine the top
two through the repeated function. The flat optimizer uses four starts
directly on full graphs, with different total work. Only new vs replay
has the same training schedule. New fits use six sets of 130 gradient
steps after the common 130-step initial fit. Data sampled can repeat.

Each test has 8 initial observations, 24 single purchases out of 48
unlabeled offers, and 96 separate scoring rows. The active buyer maximizes
disagreement over predictions from reweighted graphs. It always spends
the budget. The deployed artifact contains a single graph and a fresh
affine refit on actual purchases. Controls include locking the initial
wiring, replacing inner calls alone with a random cell, and restoring it.
The baseline selects among 15 conventional kernel/ridge pairs via leave-one-out
on the same observations, with no pretraining. These tests compare
quality given labels. They do not demonstrate all-in compute savings.

On 96 deeper compositions, the new arm recovers 62 exact wirings at 8
and 95 at 32. The 32-row loss is about .016 vs .066 with the first graph
locked and .330 after removing learned inner calls. Replaying four tasks
already reaches about .017. The extra diversity gain is small. On 48
tasks with a different cosine generator the new arm reaches .692 vs
.663 for kernel regression and .604 locking the first graph. Adaptive
search can hurt badly under a wrong prior. The boundary heuristic also
fails to solve this. All are development results with just three practice
laws. The public Node benchmark is independent of the Python caller.
The local rerun used 24.925 process seconds including Node overhead.
The separate V8 run took 89.247 summed wall seconds across its blocks.
These are different clocks and do not include pilots or previous work.
