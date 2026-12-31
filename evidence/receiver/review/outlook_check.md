# Checking conditional draw features and eight-weight training

This reader uses independent C++17 support and distance calculations, Python reconstruction of both practice ports and a separate NumPy optimizer. It imports no application module. Inputs are the public practice and outlook records plus training logs. It shares the specified sorted grammar, deterministic generators, public seeds and numeric runtime. The archive unpackers are the project's own utilities.

From the evidence directory, on a single CPU thread with GCC, Python and NumPy, run

```
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
R=$(mktemp -d)
export OUTLOOK_CHECK="$R/reader.so"
g++ -std=c++17 -O3 -march=native -fPIC -shared receiver/review/outlook_check.cpp -o "$OUTLOOK_CHECK"
python -B -m receiver.pair_data experience unpack "$R/input"
python -B -m receiver.cost_data risk unpack "$R/input"
python -B -m unittest receiver.review.test_outlook_check
python -B -m receiver.review.outlook_check "$R/input" "$OUTLOOK_CHECK" | cmp - receiver/review/outlook_check.json
```

The local input root can also be `receiver/.cache`. When present, each original raw matrix and final checkpoint is compared as well. The local replay took about 13 CPU seconds excluding compilation. The tests use a separate synthetic case, enumerating every eligibility guard for every direct-compatible approval, a Python implementation of the needed MT19937-64 outputs, explicit forecasts and independent bit counts. They check reversal, reward perturbation, centering invariance and malformed openings.

## Conditional support and timing of evidence

Two clauses give C(8,4) × 3 × 16 = 3,360 disjoint signed guards. For each episode the checker selects side i mod 2 and removes the coding bit using that side's first opening. It applies the six direct tests to a bit vector of approvals. Each fork with old context x, candidate retry context z and reversed context v either fixes its own answer or asks for a fact about eligibility. If A(x) is true the answer is 1−A(v). If both A(x) and A(z) are false the answer is zero. Otherwise the answer is D(x) under Latch and D(x)D(z) under Recheck. The eight positions requiring these facts form a bit pattern for each compatible A. Cache the two corresponding masks of allowed D for that pattern. Counts are exact sums of mask sizes.

Decode 64 independent uniform ranks with replacement in ascending approval, mode and eligibility order using the specified rejection rule. Each draw is checked against all prefix answers. For each draw form eight bit vectors over the 256 contexts. They represent approval, eligibility, entry, success, waiting, the rule switch and the two fork simulations. For every unordered pair add the XOR population count of each vector to both corresponding totals. The second fork context uses the fixed public random tape. Identical draws at different positions remain separate.

The proposal function receives a seed, the public schedule and only the selected side's normalized 14 post-opening bits. It cannot read either future or the paired port. The measurement checker reconstructs the receipt through its prior-to-reward hash before comparing any error. It then computes 16 binary errors per draw against the selected side in the same orientation. After that comparison it reconstructs public device draws and both response sequences independently. Selected laws numbered 4,977 Latch and 5,023 Recheck, including 2,495 and 2,527 reversed cases respectively. This checks observed data and code dependencies. A digest alone cannot establish wall-clock order.

All 10,000 episode commitments, counts and receipts agreed, including the 640,000 draws, 10,240,000 prediction bits, all eight feature totals by digest, error vectors and 500 original raw blocks. Compatible structural counts ranged from 4 to 754,184 with median 17,211.5. In 65 cases only one mode survived. The sample contained 3,748 repeated descriptions across 2,065 episodes. The stored `duplicates` work field is zero because it counts optimizer proposal rejections. Repeats here are legal draws, counted separately by this reader. Forecasting used no new device calls.

## Training, repair and limits

The first implementation divided by 256 × 64 including each position's zero self-distance. The [repair](../normalization.md) uses 256 × 63, the specified average over other positions. This changes every input scale relative to the fixed target and can affect fitted weights. Both runs are retained.

Center the residual of the mixture against observed error within each episode. Its mean is zero, so the gradient with respect to mixture weights can use the uncentered feature matrix. Multiply by the full softmax Jacobian, then update Adam with bias correction written in the effective rate. The shuffled run exchanges the two halves of each batch of 20 target vectors. Each denominator was checked for live, shuffled and parity. All 3,000 logged updates matched within absolute tolerance 1e−11 on losses, gradients, logits and weights. Central differences at steps 1, 5, 50 and 500 matched gradients within 1e−10. The reader round-trips its own parity state through JSON at step 5. All scientific fields in the recorded live and parity trajectories were identical for each denominator. The final checkpoints and counters do not independently timestamp an interruption.

The denominator repair moved the final live mixture by 0.009507 in total variation, with largest absolute weight shift 0.005192. For shifted training total variation was 0.000464. Corrected live weights put 0.418850 on initial approval mismatch, 0.377151 on complementary forks and 0.140511 on random forks. These are fitted relative costs. No held deployment, causal efficacy or superiority claim follows from this replay.
