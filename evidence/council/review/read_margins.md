# Check of learned ballot inputs

From the evidence root use NumPy and single-threaded CPU PyTorch.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest council.review.test_read_margins
python -B -m council.review.read_margins
```

The reader verifies ordered panel membership, both purchased prefixes, training history and parameter digests, stage schedules and proposal gains in all four ballot archives. It derives the directed features from paid evidence by an independent incumbent-index recurrence. For exact byte checks it passes these features through the submitted float32 network and compares the raw matrix hash, the route logit itself and the integer margin hash. Separately, `council_numpy` reconstructs the entire inference in double precision. Any repeated Live and Fresh calls with identical weights and inputs within a device reuse one computation. The checker decodes the retained rank strings and sums the winning directions of the majority over nonidle pairs. No hidden truths or goal measurements enter this calculation.

All 1,120 banks and 3,520 stage records matched, including 640 Flat records. The 2,880 network steps gave 2,720 distinct computations after reuse. All 16,205 reported candidate utilities matched exactly under the deployed float32 calculation. The receipt reports original setup and generation meters, including both recorded feedback-buyer setups. Timing authenticity is outside the scope of this replay.

**Precision sensitivity.** The greatest double-versus-float32 differences were below 2.00e-6 in comparison logits and 1.01e-6 in route logits. Route signs agreed. Rounding 1,000 times the hyperbolic tangent of the half-logit changed 32 unordered pair margins by one unit in 18 calls, 28 involving two nonidle roles. The example records give group, case, bank, prefix, two role IDs and the float32-derived and double-derived margins, respectively. Rescoring the fixed saved candidate pools changed 166 gains and no first maximum. This test leaves the edit path and candidate set fixed. Earlier rounding changes could affect reinsertion or survival if an implementation changed precision.

The reviewer contributed to the conventional solver. That solver, its objective, the edit search, final programs and held grades are outside this check.
