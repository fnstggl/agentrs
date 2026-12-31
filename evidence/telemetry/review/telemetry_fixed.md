# Independent replay of the three fixed designs

Run from the evidence directory with NumPy available. Each reader writes its compact JSON to stdout and reads the original gzip records. The commands below reproduce `telemetry_fixed.json`, `telemetry_ident_fixed.json` and `telemetry_ceiling.json` in order.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest telemetry.review.test_telemetry
python -B -m telemetry.review.telemetry_check --fit base --grade checks blind cover mixed
python -B -m telemetry.review.telemetry_ident blind cover mixed
python -B -m telemetry.review.telemetry_ceiling
```

The standalone readers use the public draw protocol, canonical records, Python's Random stream and the earlier integer interpreter in `joints.review.integer_read`. The hardware unit test uses the emitter to create additional fixtures. No production simulator, search, scorer or encoder is needed by the readers. Tests include altered prices and sensor bits with a recomputed digest, reversed timing, malformed state and lookup tables, invalid meters, stale heads, changed grades and small exhaustive counts.

## Paid histories and grades

All 120 complete tapes matched. Each design paid for 1,280 traces at 32, including 33,280 actions and 10,240 displayed bits. The 16 prefix is part of this total. The independent logger checks changed bits against an adjacency list, updates its reference on the clean event or unconditionally, and applies a shared random stream only at display. It reconstructed all 122,880 held probabilities over the 40 devices.

For all 240 single-pair choices we formed timestamp masks per changed channel and intersected them. Integer likelihood sums over the 18 nuisance settings recovered the maximum and exact ties. Ties occurred in 16 Blind, 55 Cover and 24 Mixed fits and resolved in endpoint enumeration order. This audit includes the start and privileged oracle controls. The largest graph had 155 nodes, 17 cells and 6,828 charged units.

The decoder follows store and output dependencies back through the serialized instructions, checking all byte lookup entries and every pair. On a high byte only the high-byte latch changes. On a marked low byte, each delta compares a bit of the assembled frame to the reference before any writes. The sum of pair products indexes a positive-count indicator. All 16 reference bits update together on the marked step under the appropriate guard. From zero initial cells this proves the recurrence by induction. The separate integer stepper also ran the paid and held sequences, reusing identical program and input executions. It reproduced every bit digest and agreed with the independent logger.

The 480 fitted artifacts produced 840 deadline records covering 2,580,480 held predictions. Fresh posterior means use exact integer weights and rational probabilities, with no reuse of the 16 head at 32. Absolute discrepancies were below 4.83e-15 on heads and 5.45e-15 on grades, including walk, sparse and inverse. Eligibility was recomputed from recorded CPU and memory, with no invalid deployments. Timing totals in the receipts are sums of recorded meters. This replay does not verify the original physical timings, process isolation or durability of a pre-answer commitment.

## Perfect-instrument diagnostic

`telemetry_ident` treats the orders as fixed and reconstructs clean events solely for this diagnostic. Under each putative memory policy the logged events determine the references. We form an incidence column per pair across frame indices. A column hitting any quiet frame is forbidden. Each event requires a selected column. Drop duplicate and subsumed requirements and commit singleton requirements. With P remaining candidates and L remaining selections, inclusion–exclusion adds a term for each subset S of remaining requirements. Its signed weight is (−1)^|S| times the binomial coefficient choosing L from P minus the size of the union of columns in S. Identical unions combine before summation. This counts exactly without branching on the first selected pair.

All 192 counts matched with zero censored results. Each ledger entry gives group, actual law, prefix length, count under Adjacent and count under Posted. The reader confirms true membership, replay of every saved example and a legal separating trace for each distinct alternative. A pair in the symmetric difference separates different graphs. Two consecutive singleton endpoints of an installed edge separate different policies on one graph.

| Buyer | Unique at 16 out of 16 | Unique at 32 out of 16 | Wrong policy compatible at 16 and 32 |
|---|---:|---:|---:|
| Blind | 1 | 12 | 0 |
| Cover | 0 | 0 | 16 |
| Mixed | 0 | 9 | 0 |

All 74 nonunique histories across the two deadlines have witnesses. These are counts under perfect labels on particular sequences. Every possible displayed history still has positive likelihood given every graph and policy in the noisy model.

## Additional finite-pair bound for Cover

This retrospective diagnostic uses only the archived Cover tapes and goals. Each pair trial starts and ends with zero reference and gives identical true events under both policies, including when the pair is absent. The openings also match. Within each group both changed cases therefore have identical complete inputs to a deterministic paid-only predictor at either deadline and identical evaluation words. Their targets differ.

On one frame with true displayed probabilities a,b, the average squared error of any common prediction u is (a−b)²/4 plus (u−(a+b)/2)². Even arbitrary predictions must pay the first term. The midpoints have three possible values spaced by t, half the difference between the two display rates. Write L,M,H for their ordered multiplicities, N for their sum. A binary readout can use at most two prices in the group. Even granting arbitrary assignment of frames and arbitrary prices, the best quantizer merges one adjacent pair and charges at least

    t² M / N × min(L/(L+M), H/(H+M))

in addition. With two ordered prices nearest assignment has a single threshold, and the weighted mean minimizes within-bucket loss. The checker also exhausts all eight partitions of the three values.

The mean paired Q ceiling over the eight groups is 0.978666 for unrestricted predictions and 0.963009 for the two-price interface. Seven groups have a binary ceiling below .97, preventing both matched cases from reaching .97 there. Only the matched Cover histories with one common decision per pair are covered. With independent randomization and equal conditional laws the same bound applies in expectation. It gives no realized guarantee for independently randomized fits, privileged oracles, buyers with different histories or other groups. It uses the evaluation targets to bound performance, never to select a decision.
