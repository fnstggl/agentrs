# I2: proposed registry edits

The coordinator merges these. I have not read the current registries (brief), so the IDs are provisional.

## Proposed HYPOTHESES entries

**I2-H1: library-relative compounding.**
- **Claim.** A learner that admits new frozen units only as recombinations of existing ones, gated by Bayesian
  evidence, beats the *same* learner with its library frozen and perfect raw memory on tasks whose structure is
  introduced after freezing. The gap grows with depth.
- **Status.** Supported (discovery) on the synthetic boolean concept-DAG world (`dni/teams/I2/RESULTS.md`; K=128,
  5 worlds): L4 0.959 vs 0.755 and L5 0.872 vs 0.677.
- **Kill.**
  - The gap vanishes on a perceptual stream when compared against frozen-CLIP + k-NN (PROPOSAL_I2 B-E1);
  - or it vanishes when the pool reaches 10³-10⁴ and screened recombination replaces exhaustive search (A-E4).

**I2-H2: evidence-starvation threshold.**
- **Claim.** Evidence-gated growth has a per-acquisition sample threshold. Below it, the system is identical to a
  frozen learner with memory.
- **Status.** Supported (discovery). At K=32 the gap is 0.000; at K=64 it is +0.15 at L4; at K=128 it is +0.20.
- **Prediction.** Pooling evidence across revisits moves the threshold. Supported: 2 passes at K=64 give L5
  0.703 → 0.833.

**I2-H3: error cascade under append-only freezing.**
- **Claim.** Partly correct units admitted under weak evidence propagate error to their dependents. This, not
  forgetting, is the dominant failure of frozen compositional growth.
- **Status.** Observed. At K=64, 82% of L5 tasks are uncommitted and about 5 frozen heads per run test below 0.9.
- **Open.** Does supersession with dependent re-binding (re-fitting children onto an upgraded parent) recover
  this?

## Proposed FAILED_IDEAS entries

Details are in `dni/teams/I2/FAILED.md`.
- KT per-cell evidence for lookup-table units: over-penalises wide tables and freezes partial abilities.
- Re-entry without new information: zero upgrades in a single pass.
- Coalition (cooperative) helper funding as a fix for hidden intermediates: +0.004, because the right helper is
  found but cannot be paid for while its own parents are imperfect.
- Two-compartment parent prior as a plasticity fix: −0.022.
- Strict admission (only low-error units become reusable): neutral.

## Lab-ops note

During this session two processes from `dni/teams/G` were pinned to CPU 103 (I2's lane). Lane allocation should
be checked.
