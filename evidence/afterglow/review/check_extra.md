# Independent supplemental readback

I reconstructed all 2,280 graded releases, including unchanged graphs, calibration failures if present, and all controls. None missed a measured deadline. The largest difference in Q was below 6e-16. The 275 paired summaries and charges match the raw records. Every reported simultaneous interval spans the full possible difference from −100 to 100 percentage points. These are descriptive results on eight groups.

## Reproduction

Use the evidence root with the project's Python and the regenerated training and survival checkpoints described in `read_terminal.md`. Use Python's default assertion checks. The review uses the separate public arithmetic, VM, tape, grade, walk and terminal readers. It does not import the diagnostic producers. The two timed receipts include local process seconds which can vary.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
build=$(mktemp -d)
export AFTERGLOW_PROOF="$build/proof.so"
c++ -std=c++17 -O3 -fPIC -shared afterglow/review/walk_proof.cpp -o "$AFTERGLOW_PROOF"
python -B -m unittest afterglow.review.test_extra
python -B -m afterglow.review.check_extra
python -B -m afterglow.review.check_extra_service
python -B -m afterglow.review.check_extra_tables
```

The tests cover changed registered history, sham addressing, rotation and invalid messages, altered cached statistics, history commitments, altered cumulative charges, calibration, byte identity and replay tampering. The main and service checks took about 10.93 and 16.14 CPU seconds, respectively, excluding compilation and tests.

## Interventions and delayed evidence

- **Cuts.** Only 11 of the 40 graphs differ from their Reheat anchor. Returning to the anchor raises mean 16-order Q from .89420 to .92356 on Fade and .88828 to .89197 on Trail. The same direction persists at 32 after refitting. Sham and restoration preserve forecasts. Removing history drives 16-order Q to .63352 and .63421. It collapses the white–black and black–black second reads, previously separated by 10 for Fade and 5 for Trail. That intervention tests a supplied memory mechanism.
- **Delayed evidence.** The exchanged preset is inactive through order 24. The dynamic twins first disagree on orders 25–27. In contrast, 15 of 16 opening releases already made a clean integer mistake by order 16. The independent receipt lists opening error first and twin onset second. With the true suffix all 16 dynamic cases replace the old graph and agree with cold rebuild. Mean Fade and Trail Q rise from .85447 and .81816 with head refits alone to .93494 and .94332. Repeating with new noise gives .88506 and .88476. Replaying the first readings gives .85894 and .81966. Sixteen repeats with fresh responses use 32 paid resets in all. Replay uses 16, suppression 24. The separate common opening builds and heads cost 7.622 CPU seconds over 40 cases. The late work table lists subsequent builds and heads alone. Each arm's cumulative allowance includes its opening.
- **Transfer.** Messages contain just five ordered speeds per dynamic donor, totaling 80 bytes. The other 24 donors send nothing. Each dynamic law has 4/8 exact source messages. On Fade, Q goes from .87381 without a message to .86906 intact. On Trail it goes from .81752 to .82173. The paid-fit guard rejects 5/8 and 6/8 intact messages, respectively. It rejects every reversed and every next-group dynamic message. Guarded intact Q is .87475 and .81752. Deletion and restoration recover the corresponding bytes and outputs. The next-group donor rotates this same eight-group pool. Its extraction costs are separate from the original donor total.

I regenerated schedules, simulated responses and noise, replayed paid forecasts, verified pricing, and checked the old-versus-new and recipient guard decisions by independently fitting their penalized signed losses. For late and reuse I treated search nominations as inputs and checked the recorded anchor and chosen objective where supplied. I did not reconstruct all intermediate searches. Alt enters only through its recorded artifacts and their downstream behavior. This reader does not assess the Alt inference implementation.

## Service

The independent reader rebuilds learned proposals at all four deadlines using the saved 16/32 Reheat starts and the separately regenerated 20/24 starts. It verifies the learned ranking from public checkpoint statistics, the warm and incremental banks and the single-selection caches. All 600 lookups match, including rejections. All 1,160 output memory lengths and digests match, including empty states. Erase and Cache give identical decisions. The 80 extra starts cost 16.434 audit CPU seconds and are excluded from original service timing.

Warm reuses 109 times, Increment 115 and Cache 109. Including 12.464 CPU seconds of common acquisition, Warm saves 45.88% against Fresh. Its largest mean Q loss to Fresh across laws and deadlines is .01794 on Fade at 20. Against Increment, Warm costs 17.60% more. The receipt's `against_fresh` column compares each method to Fresh. The published savings compare Warm to each method. Final issues just one deadline and has a different workload. Hardware timings are reported measurements. The checks cover recorded prices and eligibility, without authenticating clocks, original process boundaries, or the unrecorded portion of an interrupted launch.
