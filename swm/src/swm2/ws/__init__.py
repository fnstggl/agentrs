"""swm2.ws — a CPU-only wake-sleep continual learner for ARC-style grid tasks (no LLM, no API calls).

Modules
    grid        grids, objects, segmentation (cached), background
    dsl         typed, generic ARC-style primitives (trusted, in-process, size-guarded)
    program     expression trees, typed PCFG, evaluator, bottom-up cost-ordered enumerator with
                observational-equivalence pruning and an evaluation budget
    library     library learning by compression of solved programs (anti-unification, MDL scoring, versions,
                rollback, behavioural dedupe with recorded counterexamples)
    features    generic task descriptors (no ids, labels or generator metadata)
    recognition numpy MLP: task features -> per-production usage probabilities -> task-conditioned PCFG
    ranker      Occam / learned generalisation ranker over demo-consistent programs
    dreams      programs sampled from the current grammar, executed on real experience inputs
    learner     WakeSleepLearner: wake (search + record) / consolidate (compression) / sleep (dreams + retraining)
    data        task loading that strips generator metadata and test outputs from what the learner sees
"""
