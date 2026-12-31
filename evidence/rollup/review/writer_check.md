# Independent checks on writing longer expressions

The [reader](writer_check.py) takes a directory containing `dense/`, `paired/`, `active/`, and `writer/` with their source keys, original measurements, proposal records and grade records. It uses the earlier [measurement](rollup_check.json) and [training](train_check.json) receipts. It also requires six local model snapshots. Missing files or mismatched parameter digests stop the check. The optional second argument sets a separate root for the snapshot directories.

From the evidence directory, set `DATA` to the unpacked data directory, including `practice/` with its index and 500 blocks. To regenerate the model snapshots in an empty directory, use

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WEIGHTS=$(mktemp -d)
ln -s "$(realpath "$DATA/practice")" "$WEIGHTS/practice"
for mode in live single shifted
do
    python -B -m rollup.train "$WEIGHTS" "$mode"
done
```

When the original snapshots are available instead, set `WEIGHTS="$DATA"`. Run the reader with the seeded solver built from the recorded sources.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ROLLUP_SEED_LIB="$(mktemp -d)/libseeded.so"
g++ -std=c++17 -O3 -march=native -shared -fPIC rollup/seeded.cpp -o "$ROLLUP_SEED_LIB"
python -B -m unittest rollup.review.test_writer_check
python -B -m rollup.review.writer_check "$DATA" "$WEIGHTS" | cmp - rollup/review/writer_check.json
```

## What was reconstructed

Every case uses the original measured 16-log prefix. The same original 32 logs determine the second sign fit. The reader regenerates buyer schedules and source responses, ties both prefix commitments to the earlier measured data, and matches the source key and the link between each proposal lock and grade. It checks reported CPU and wall brackets and peak memory for consistency. The [receipt](writer_check.json) excludes timing values. Historical execution order, process isolation and clocks cannot be inferred from a saved digest.

The [proposal replay](writer_path.py) reconstructs the common schedule, balanced copy of one column, positions of unary steps, and every Gumbel draw. It enumerates the alternatives independently, checks each eligibility mask and rebuilds every expression from the selected slots. Binary operations require distinct current positions, including when two positions carry equal values. Temporal operators cannot wrap another temporal root. Operands of commutative operations use their **mean** and absolute difference. The writer document calls the first statistic a sum.

All zero and correlation forecasts were recomputed, along with six model forecasts on nine cases. Those cases use dense group 3, paired group 8 and active group 13, with both structural changes and one rotating control per group. The reader computes intermediate values and 58 input features separately and shares the PyTorch Writer layers. It checks the full logit digest before applying temperature and perturbations. Elsewhere neural winners are treated as supplied eligible choices. A separate cross-case check compares proposal fingerprints whenever visible inputs match and replies coincide up to a global sign. All features are invariant under this sign change. For the flat writer the action path is independent of the entire transcript.

All 96 expressions per arm receive a fresh signed cost calculation and the earliest minimizing slot wins directly. The 128 future logs are used for scoring after selection. Unselected seeds have their complete predicted traces recomputed and checked against the recorded array digest. Direct and hybrid winners use the shared D01 builder and a separate integer interpreter from the [earlier review](rollup_math.py). Every selected program is checked at both sign fits, including its serialized hash, resource fields, final-tick hits, all-tick hits, complete trajectories and absolute error. The 32-log grade retains the selected syntax. Coverage maxima in the receipt are diagnostics across the 96 seeds. They may come from different slots.

## Injection and limits

The first native pool has at most three leaves per expression and the early pair merges have at most six. Every supplied syntax has seven leaves and two windows. Thus the pre-injection overlap is empty. Each executed restart evaluates each distinct supplied syntax once at insertion. Repeats within the 96 inputs are cache hits. Raw-channel fits can bypass every restart. The reader restores the displaced 48 random and 48 merge slots for baseline work accounting. It checks restart identities, ordered first-syntax indices, raw behavior diversity, paid costs, signs, survivor ranks, profile diversity, archive membership and literal winner identity. The globally best archived rank must dominate all evaluated proposals. The same native binary is replayed on the nine sampled cases for all eight supplies. The remaining internal population and archive lists are checked for consistency only.

Membership records identify literal syntax. They do not identify ancestors or demonstrate which input caused a different result. Different random tapes and stopping times remain possible under equal insertion counts. The receipt sums rows by buyer, change and rule. Its changed totals combine branch and path across buyers on the same groups. The repeated measurements do not constitute independent replications.

## Recorded scope

The 240 cases and eight arms yielded 1,920 proposal paths and 1,474,560 individual decisions. All paths passed syntax and eligibility replay. Numerical forecast replay covered 534 paths and 36,312,000 logits. The sign-invariance comparison covered 47 repeated prefixes for each data-dependent policy, plus all 239 repeats of the flat path. The two deployments per arm yielded 3,840 graph records and 7,680 checked grades.

Each list of 96 was internally distinct. The channel shortcut skipped 1,152 lists. The remaining 768 lists supplied 73,728 distinct slots within arms and 173,472 attempted insertions across restarts. Initial retention counted 1,390 admissions or 1,251 after reducing repeated restarts within each arm. None of the original supplied expressions appeared literally in a recorded last population, archive or returned shortlist. Across branch and path, no supplied expression achieved zero paid cost or perfect final-tick accuracy on all 128 future logs. This statement concerns the finite measured panel.
