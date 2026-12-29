# Rewarding the ability to teach

This follow-up tests the failed child result in [inquiry](inquiry.md) using new banks. The prior teacher minimized how badly a policy did when trained directly by it. In the new arm the teacher first updates a new updater. That pupil trains a new policy. The cost of the resulting choices on held-out practice problems flows back through both learning processes. A competing explanation is that the extra level only learns quirks of the small practice archive or adds gradient noise.

## Locked methods

Four starts. All use the same 12 acquisition practice histories. Six for training the parent, three to teach a fresh updater and the remaining three for fitting the final buying policy. In each parent update a permutation assigns three of the first six to pupil training, two to fitting a policy and one to grading. Start from the same 32-update root. Use three generations of eight updates, same initialization and reset schedule for all continuations. Compute both gradients in every continuation. No additional optimizer state or information passes between generations.

* self uses the gradient through a three-step pupil and a four-step policy. Each generation uses the previous frozen self as the update rule.
* direct uses only the four-step policy gradient and the same self-training schedule. This is the matched objective intervention.
* frozen uses the pupil gradient with the original trained update rule held fixed as teacher.
* ordinary uses the pupil gradient with the conventional moment rule as teacher.
* Also freeze the original trained and conventional rules as fixed alternatives. Compare against maximum disagreement, leverage, product and uniform choices.

Test all 14 procedures both directly and through a fresh pupil. This yields 112 decisions per problem counting the four starts. In every chain use identical starting parameters and no extra memory. Publish digests of each final decision policy before scoring. Only histories of reusable operations and priors can be prepared for evaluation before locking.

Use 16 new banks from 8532000, four recipients each. Fresh versions of the chain tasks from mentor_trial, with a nonlinear input dependence on two of four recipients per history. The available programs and the sensory interface are limited to the existing synthesizer. Buy one reply after eight examples, reopen the choice within the existing beam, export and refit. Compare the first program freshly refit on all nine with the final one. This includes internal operation revisions. One rotating third-generation child per recipient must run through the actual caller and agree with counterfactual grading within 2e-5. Score all alternatives on 96 queries.

Primary test is child generation three versus child direct three. Require lower mean MSE in each start, changed actions and a positive lower endpoint of the paired 95% interval across histories after averaging starts. Use 5000 paired resamples with seed 233. For an improvement over practice require the same versus frozen three, ordinary three, conventional, original and self two, and a positive lower bound against all fixed acquisition heuristics. Publish all generations and failures. One task family and one training archive cannot prove general recursive improvement.

## Commands

Use the inquiry plan's environment, practice archive and cache.

    python evidence/test_consequence.py
    python evidence/fork_banks.py operation_cache 8532000 {0..15} > lineage_banks.jsonl
    python evidence/consequence_study.py freeze question_dev > check.json
    python evidence/consequence_study.py run question_dev {0..15} > descendants.jsonl
    python evidence/consequence_study.py read descendants.jsonl

The freeze's CPU field can vary. The runner checks the digests in consequence_lock.json. Each alignment entry is start, arm, medians across eight updates of direct loss, pupil loss, gradient cosine, direct gradient norm, pupil gradient norm, then count of negative cosines. These are practice diagnostics.
