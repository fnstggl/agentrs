# Reconstruction of the two-slot practice and three-slot selections

Run at the evidence root in the same single-thread NumPy environment. No original solver, network, evaluator or host imports. The optional cache check also compares every local state, measurement file and receipt. No tensors are written.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC backlog/review/read_queue.cpp -o /tmp/read_queue.so
READ_QUEUE=/tmp/read_queue.so python -B -m unittest backlog.review.test_read_practice
python -B -m backlog.review.read_practice /tmp/read_queue.so | cmp - backlog/review/read_practice.json
```

For an existing local replay, append `--cache work/.cache/backlog/practice` to the Python command. CPU time goes to stderr. The measured cache-inclusive check used 18.95 CPU seconds for practice and 2.82 for selection. Hash equality uses the recorded float64 environment and common operation order. Another BLAS, compiler, log library or reduction order may need numeric comparisons.

## Inputs and credit

The reader redraws all two-slot inputs, including the shared prefix length per block of 100. It simulates all six denial possibilities using indexed simultaneous writes to effective signed loads. It checks the input and extra-word seals independently. Across 80,000 installations there are 2,598,400 orders, 36,377,600 moves, 62,361,600 fields and 31,180,800 responses. The 640,000 additional orders are included. Controls share these experiences. The first 100 for each history are reused for repeated updates.

Using only paid observations, the reader accumulates signed coefficient rows, fixes type zero, solves normal equations by symmetric elimination and checks 480,000 fitted proposals, all their statistics and 46,080,000 forecasts on the later inputs. These use physical loads and advance only after each forecast. Relative log scores add the constant log(2) to the actual Bernoulli log score. Neither the installation parameters nor synthetic rule identifiers label training. Generation and scoring are in one process, so this is a data-dependency and replay check. It cannot authenticate historical isolation or clock order.

Of 1,440,000 fold and full fits, 41,953 systems lie within 1e−9 of a relevant half-integer. The independent reader there uses an upper triangular Cholesky solve with the recorded floating convention. Omitting that convention changes rounding in 2,519 systems. The reader reproduces the recorded data exactly. This is a reproducibility concern for alternate implementations.

## Learning and controls

The reconstruction rebuilds centered features and targets, pre-update forecasts, selections, gradient, Adam moments and every parameter state in 32,000 updates across four modes. The separate directional finite differences cover 64 perturbations at the beginning and end of histories, with worst absolute discrepancy below 6e−12. All 800 full state digests and the individual forecast and update records agree. Tests include simulated resume and deliberate corruption of state, observations and selector records. The chain proves continuity at committed boundaries. It cannot recover unrecorded partial work between saves. The charge sums use the logged component meters, excluding file I/O outside those meters.

The last 1,000 installations per history give centered mean log reward .007639 live, .006378 repeated, −.000176 scrambled and .001170 blind. These choices use parameters from before that block's updates. The extra responses already exist when the predictions are computed, but only the prefix features enter prediction. This is prequential measurement on practice and uses a different loss and smaller grammar than deployment. Blind masks explicit reply-derived ranking features. It retains request repetition rate, which may indirectly reflect earlier replies in adaptive designs. Gain fitting and control admission still use the paid replies.

## Decisions

For five buyer histories at both deadlines, every one of 7,200 candidate records, 93,600 scores and 5,200 release decisions agrees, including first-maximum ties, controls, byte-identity replay and graph serialization. The reader checks the supplied tape commitments, all candidate scores, emitted bytes and meter fields. It does not independently verify the buyer or grade responses. Integer likelihood products confirm all bypasses. Of 240 memoryless deadlines 199 bypass the structural selector. No structural case bypasses. Live selected the true wiring in 40 of 160 structural cases, versus 68 for in-sample and 127 for the two-rule selector. Assess deployment accuracy separately from wiring identity.

The explicit matrix check uses exact rational solves at 89 near-boundary full candidates. Rounding exact halves away from zero changes 36 complete gain vectors relative to the actual floating convention. Ten selected releases use such vectors, all for initial, Hold-only or paired controls. The receipt enumerates them. These are sensitivity counts before any reranking or rescoring. No archived decision has been replaced.
