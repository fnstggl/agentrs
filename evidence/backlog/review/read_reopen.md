# Independent deployment check for the mixture and delayed branches

Run from the evidence root with the project NumPy environment.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
dir=$(mktemp -d)
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared backlog/review/read_binding.cpp -o "$dir/replay.so"
python -B -m unittest backlog.review.test_read_reopen
python -B -m backlog.review.read_mix | cmp - backlog/review/read_mix.json
python -B -m backlog.review.read_reopen "$dir/replay.so" | cmp - backlog/review/read_reopen.json
```

Both readers reuse earlier independent archive, coefficient and deployment code plus the common D01 interpreters. They compare each released instruction stream with a new encoding from the selected specification, check the paid sign by integer products and test forecast causality with suffix flips. They recompute all observed errors, floors, exact masks and eligibility from the stored time and memory records. Their limits include historical timing, isolation and the actual execution chronology. Learned scores are supplied inputs. The checks cover the top index, distribution normalization, score commitments where available and branch decisions. Training and the forward computation of those scores are separate.

## Five schedules

The 400 prefixes give 7,200 routing profiles. For each, signed design rows give the likelihood after each of 50 possible single-coordinate substitutions. The corrected score is the sum of 13 marginal log likelihoods minus 12 times the unmodified log likelihood. This integrates independent gains exactly when each order addresses a single type. For mixed orders it reconstructs the stated approximation. The conditional probabilities also determine each rounded gain. The check follows the declared chronological arithmetic on 611 near-half entries. Candidate seeds are inputs from the previously checked banks.

All 4,800 releases and 7,200 grades agree. No cap miss was recorded. On the 120 direct cells, live bypasses to a direct program on 90 at 16 and 109 at 32. Guard bypasses all 120 at each deadline. Neither bypasses on the 80 dynamic cells. On these, fresh live and direct evidence ranking have equal total quality .94314. Restricting that evidence comparison to the two supplied laws gives .95764. These cells reuse eight groups.

## Delayed evidence

The delayed reader rebuilds every response and pre-response commitment in the three archives. One shared 16-order onset and two 16-order continuations cost 672 moves per installation, or 448 per path. The 40 triples use 26,880 moves. The dynamic twins agree through onset and on the entire neutral branch. All eight pairs differ somewhere by order 24 on the informative branch. Their coupling uses shared uniforms.

The reader reconstructs the exact proposal inputs, the 18-route bank and auxiliary feature digests, rounded gains, routing and admission for all 440 mixture decisions, caching identical evidence within an installation. It links each scorer to the matching history's earlier digest. It also checks 40 pooled releases including their factored posterior, gain marginals, calibration and counters. Posterior sampling and optimization internals remain outside this check. All 560 grades passed. In the receipt, `initial` is the onset with its 16-order sign. All other decisions use the actual 32-order head data of their branch. The 24-order stop suppresses only proposal updates. Reversing the last eight replies or replaying the first sixteen twice changes only proposal input. The neutral branch has its own observations and sign.

On the 16 dynamic installations, initial, frozen, replay and neutral quality are .84674. All frozen gains vanish. A coincidentally correct denial route on one of them is behaviorally silent. Quality is .88082 at stop, .92554 reopened, .94140 paired and .94354 pooled. The reopened program corrects six of the 15 initially mistaken denial routes, repairs 127 of 208 signed nonzero-type gains and extends the exactly correct prefix on 2,544 of 4,096 goal words.

Against the 24-order stop, the update changes all 16 gain vectors and eight denial routes. It improves quality on 15 and worsens one. It repairs two of ten mistaken routes and loses one correct route. Of 4,095 words with an error, 1,860 have the first wrong position corrected. Only 1,801 correct prefixes actually lengthen. There are 401 shorter prefixes. Counting every goal position gives 19,019 repairs and 6,596 newly incorrect positions. These paired observations measure sensitivity on the existing eight groups. They do not isolate learning from additional information or demonstrate a general benefit of reopening.
