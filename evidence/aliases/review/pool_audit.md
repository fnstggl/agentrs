# Independent check of pooled decisions

The reader uses the public transcripts, locked choices and fixed query catalog. It never requests a measurement or loads score records. Setup identifiers serve only to join the two archives. The solver receives words and replies, without an identifier or field labels. There are no imports from the production estimator, host or compiler. The separate native helper evaluates models in parallel bit positions within a single CPU thread.

## Likelihood and action

The reader enumerates partitions by the least remaining flag, then each unordered pair of partners and each of the three possible negative flags. For each paid experiment it independently computes a truth table over Copy activations using object identities and subscriber pointers. It applies that table to all 1,247,400 rules to count mistakes. For a rule with e ordinary mistakes in n observations the two orientation masses are proportional to 15^(n−e) and 15^e. The per-sign multipliers in rule units are 2N for the ordinary and reversed snapshot controls considered jointly, N for Clear and one per changed rule. This assigns equal prior probability to the five named laws.

The reader regenerates the same public random tape and samples each error bucket in stable order. It takes 3,072 signed posterior draws and a separate 1,280 candidate draws plus four profile representatives. Candidates are evaluated as unsigned models after deduplication. A strict majority of terminal mistakes fits reversal on the paid rows. A tie keeps the ordinary display. The independent interpreter runs every candidate and sampled world on 1,024 synthetic histories under the estimator's public simulation convention. The clean success count sums the number of matching signed posterior bits per history. Ties favor fewer paid mistakes and then the earliest row.

The top 32 structural candidates, or all if fewer, also yield the 15 proper subsets of their four clauses. These alternatives get the same orientation and scoring treatment. A partial candidate replaces the full choice only with strictly more estimated successes. All 240 choices matched the archives across the three buyers and two budgets. This includes the selected models, reported profile minima, signed posterior masses, full and reduced rewards, head fits, and the early online choices in the pooled tapes. The summed internal estimate rose by 648,714 over 240 × 3,072 × 1,024 binary comparisons. There were 56 strictly improving partial selections, 102 full-versus-partial utility ties and 209 orientation ties among the scored candidates.

The count of 873,271,968 program-line evaluations agrees with the recorded work formula. The 66,313 full candidates and 46,910 partial candidates are totals over individual slates. Distinct padded rows can become identical after removing deleted slots. Also, Subscribe and Share without clauses both reduce to Snapshot. Within the partial slates, 45,742 different functions remained in total after these equivalences. Distinct nonempty partials are distinguishable by triggered source tests, or by a destination edit for different mechanisms. The field partial_slots_colliding counts slates losing at least two padded rows under canonicalization. The accounting counts actual row evaluations. It does not establish functional diversity or historical running time.

## Probe selection

All 89 supplied signatures agree with the independent object evaluator on every combination of their formal arguments. The reader verifies all 1,280 prefix masses, including the openings, and all 1,200 non-opening menu digests, form identities, prefix commitments and chosen words. Of these, 557 use more than one Copy.

The expensive acquisition calculation is a subset replay. Use every post-opening decision on the first five serialized pooled tapes and the actions immediately before purchases 16 and 32 on the remaining 35. For each sampled decision the reader draws 512 conditional models for 24,292 offers, simulates 64 auxiliary histories, computes joint counts by dense matrix multiplication and ranks by the published noise-adjusted information and covariance criterion. It keeps the top 128 plus one per form, merges duplicates in index order and scores the finalists with 2,048 draws and 192 new histories. The recomputed preference, selected probability, covariance gain and work agree for all 220 sampled purchases, of which 94 were multi-Copy. The other 980 choices have transcript, menu membership and likelihood checks only. These checks do not prove optimality of the representation, candidate sample, action design or decision objective. They leave actual deployment grading and the other buyers' acquisition policies to their separate readers.

## Reproduction

Run from the evidence root. The separate C++17 library is built locally. Use the same NumPy generator conventions for exact numerical replay.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    mkdir -p work/.cache/aliases
    export ALIAS_AUDIT_LIB="$PWD/work/.cache/aliases/libaudit.so"
    g++ -std=c++17 -O3 -march=native -shared -fPIC aliases/review/pool_audit.cpp -o "$ALIAS_AUDIT_LIB"
    python -B -m unittest aliases.review.test_pool_audit
    python -B -m aliases.review.pool_audit | cmp - aliases/review/pool_decisions.json
    python -B -m aliases.review.pool_probe_check | cmp - aliases/review/pool_probes.json
