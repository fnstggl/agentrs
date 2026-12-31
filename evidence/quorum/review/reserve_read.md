# Conventional follow-up readback

Reconstructed 680 service, 280 delayed and 240 recipient grades from the three records. This covers every original group and both controls. The readers use the separate world, machine, tape and search checkers, including their alternative C++ row scorer and the shared standard D01 interpreter. For every required prefix we regenerate the 48 terminal visits per changed law plus the literal fallback, or just the compatible literal. Identical replay requests share deterministic calculations. We preserve candidate multiplicity and order, verify every stored loss and bank digest, and rebuild every selected graph. Each distinct graph and paid history is exercised against separate majority evolution. All displayed predictions, per-length bit counts and exact boards, head ties, release and cumulative budget decisions matched. This replays the stated bounded search. It does not prove global optimality of the visits.

## Repeated service

The time totals below sum the recorded procedure and fresh display calibration at each deadline. The buyer and held evaluation are separate. Peak retained bytes count the canonical prior candidate list, excluding interpreter and runtime memory. No procedure exceeded a deadline in these records. The independent final call matched the fresh release and cost 1.6054 CPU seconds over the forty cases.

| Procedure | Cumulative CPU seconds | Rebuilds after first | Peak retained bytes | Worst bit accuracy change vs fresh |
|---|---:|---:|---:|---:|
| Fresh | 6.4435 | 120 | 0 | 0 |
| Cache | 3.2309 | 20 | 113 | −.002075 |
| Incremental | 3.0679 | 15 | 15,877 | −.002075 |
| Frozen | 2.0786 | 0 | 113 | −.172811 |

Fresh reissues the full procedure at all four deadlines including any immediate literal success. Cache and Incremental carry an ordered list forward, discard contradictions and restart only if empty. The incremental bank saved 52.39% against Fresh and 5.05% over Cache in the observed arithmetic. Cache itself saved 49.86% against Fresh. Both lost 51 out of 24,576 bits at the final Lag deadline. The speed and quality cutoffs describe this small sample. Timing fields are historical measurements. This calculation checks their arithmetic and does not certify their clocks or population-level savings.

## Delayed access

The reader rebuilt all three 32-order branches per installation with the blank block at positions 17–24 in the actual branch. The suppressed view sees only the first 24 paid replies and uses the matching 32-order acquisition bill. The first contradictory board is determined against the original release and its original head. There were nine already contradicted by 16, seven first contradicted after 24, and 24 with no contradiction. The seven late cases comprised four Once, two Relay and one Lag. All seven revised programs changed their predictions when new evidence entered. In that cohort the revision and independent rebuild each scored 21,453 of 21,504 bits. Frozen, repeated, neutral and suppressed conditions each scored 20,969. The other cohorts are retained in the receipt. In particular repeating evidence on the already inconsistent histories can change a bounded search by changing loss multiplicities.

## Rebinding

The transfer reader verifies each original donor decision as a paid minimum and reconstructs the entire fresh recipient including the rotated slots, new wires, display and fresh goal draw. It checks the six bytes or empty message, the entire re-ranked recipient bank, modified rows, restored bytes, comparison outcomes and charge components. Donor discovery, calibration and stripping costs are preserved separately. The recipient release timer comprises its own search, binding and calibration. Transmission is represented by byte count. Transformation of the wrong wire occurs outside the measured binding call.

Sixteen literal donors sent no bytes. The 24 other donors each sent six. The format has no separate mode field. However, one out-of-order triple reveals that the **fitted** donor is Lag. This happened in eight of nine fitted Lag donors, seven of them true Lag. An empty message identifies a literal donor. The receiver mechanically inserts the order for every nonliteral mechanism. The wire alone cannot be assumed statistically independent of mode.

On changed recipients, intact minus absent lost 67 bits for Once, 1,337 for Relay and 1,258 for Lag out of 24,576 per law. The deletion and absence conditions, and separately intact and restored, agreed exactly. The misleading donor comes from the next group on the entire cycle. Its paired effects are descriptive. Treating that cycle as one independent bounded contrast yields only the trivial distribution-free range [−1,1] on mean accuracy differences here.

A separate post-selection diagnostic compares transferred rows to their true sources, allowing only immediate-source permutations under Lag. Both rows matched for 7/8 Once, 5/8 Relay and 4/8 Lag donors. Those sixteen transfers gained 215 total bits relative to absence, entirely on Lag. The eight others lost 2,877 bits. Neither the wrong nor the misleading variants matched even one row in these cases. This split uses privileged truth for error localization only. It is unavailable as a recipient strategy.

## Reproduction

One-thread replay took 22.45, 17.29 and 10.35 CPU seconds respectively for service, delayed and transfer, with verification work charged separately from the service. Use the same C++ standard library and numerical versions as the earlier search check. From the evidence root run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export QUORUM_ROW_CHECK="$(mktemp -d)/librowcheck.so"
c++ -std=c++17 -O3 -fPIC -shared quorum/review/row_check.cpp -o "$QUORUM_ROW_CHECK"
python -B -m unittest quorum.review.test_reserve_read
python -B -m quorum.review.reserve_read service | cmp - quorum/review/reserve_service.json
python -B -m quorum.review.reserve_read late | cmp - quorum/review/reserve_late.json
python -B -m quorum.review.receive_read | cmp - quorum/review/reserve_reuse.json
python -B -m quorum.review.reserve_diagnose | cmp - quorum/review/reserve_diagnose.json
```
