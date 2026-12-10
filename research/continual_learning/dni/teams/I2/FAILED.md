# I2: failed or discarded ideas, and what each taught

These are discovery-mode results on the toy described in `RESULTS.md`, using world seeds 0-2 (or 0-4), with
K=64 examples per task unless stated.

1. **KT (per-cell Bernoulli) evidence.** Discarded in favour of the deterministic-table likelihood.
   - KT charges about 0.5·log2(n) + 1 bits for *every* table cell. With K=64, an 8-cell fan-in-3 table therefore
     loses to a 1-parent approximation (about 76% accurate), which then gets frozen.
   - Lesson: the likelihood model *is* the sample-efficiency knob. Its mis-specification shows up as frozen partial
     abilities, not as a lower score.
   - Kill-relevant: an evidence-gated learner is only as good as its noise model.

2. **Re-entry with a single pass over the stream.** Produced zero upgrades.
   - Keeping low-affinity tasks open and re-searching when the library grows rarely changes the verdict. The
     task's data are fixed, and the missing parent is usually hidden or imperfect, not merely late.
   - Lesson: re-entry needs *new information*, either fresh data for the task or a new unit that is accurate.
   - Re-entry does pay off with a second pass (see `RESULTS.md`, 2-pass condition).

3. **Coalition (cooperative) helper funding.** Committed no helper on seed 0, and 1 helper in 3 runs overall.
   - Main-all +0.004 (0.884 vs 0.880) for 2.5× compute; with 2 passes, 0.947 vs 0.946.
   - The joint-evidence score ranked the TRUE hidden concept first: c31 = XOR(c25, c23), with 4 client tasks.
   - Its parent c23 was itself an imperfect (0.88) frozen unit, so the summed gain stayed below the margin.
   - Lesson: hidden-concept discovery fails *downstream* of the error cascade. Fixing parents beats smarter
     helpers.

4. **Strict admission** (only units with training error ≤ tau may become reusable). Neutral: 0.880 vs 0.880
   main-all over 3 seeds.
   - Pollution and missing building blocks roughly cancel at K=64.

5. **Two-compartment parent prior** (1 bit for raw-vs-library, then uniform inside the compartment). Discarded.
   - 3 seeds, main-all: 0.858 versus 0.880 for the uniform prior. Accuracy on the novel late block was unchanged
     (0.979).
   - It makes raw inputs *more* expensive whenever the library is small, and mixed raw+library heads become
     costlier.
   - Lesson: the measured "library tax" on novel tasks (0.979 versus 0.990 for raw-only search) is not mainly
     prior dilution. Treat it as an open question.

6. **Evidence starvation at K=32** (a failure regime of the whole architecture, not one idea).
   - About 5 units are committed and 40 of 45 tasks stay open.
   - CRL ≈ its frozen-library and raw ablations: 0.717 / 0.721 / 0.712.
   - Lesson: evidence-gated freezing has a sample threshold per acquisition step. Below it there is no growth, and
     therefore no compounding, and the failure is silent: accuracy looks like that of a reasonable frozen learner.
