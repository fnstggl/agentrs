# Aggregate queries. Development pilots only

We are testing if a learner can reconstruct a record filter without observing person-level decisions. All data are synthetic. Each request reports only the number of rows selected from 31 distinct binary records, not the individual labels. 4096 records in the universe. The pilot counts exact behavior on this entire finite domain, including observed records.

An in-memory Python SQLite run on seeds 330 through 333 returned the five columns in observed.log (seed, kind, candidate count at 8 and 16, exact candidates at 16). This is a transcription without timing. The tool disconnected after the pilot. A subsequent Python extension was interrupted before verification. No output credited to that extension. The self-contained alternative in portable.js was run in a JavaScript isolate, reproducing all 20 numerical rows in reproduced.log via direct Boolean evaluation, a separate sample generator and packed complementary joins. It is not a second SQLite run. To repeat under Node use node portable.js. The Node entry point has not been tested locally.

The query grammar allows any split column and any two local functions of up to three other columns. Every lower-level truth table must depend on all of its declared inputs. At 16 all four fallback and all four override cases solved exactly. On all four overlap cases no graph survived. Keep and relabel had twelve equivalent representations. These are solvability pilots only.

## Reusing computations

In the JS extension train on eight earlier problems 800 to 807, each with 16 queries. Preserve a computation only when there is a single fitting syntax. For an inferred three-input function, try all ways of partitioning its first two arguments by their predictions on both settings of the last. If there are two equivalence classes, keep the classification rule and the mapping from class and third argument to output. The solver can insert an inferred binary rule on one input of an inferred pair. The choice to look for such a factorization is engineered.

The separate algebra test tries all 218 essential ternary tables. 114 are compressible in this form. In the pilot the learned pairs were (14,14), (8,8), (8,14). These integer encodings mean OR followed by OR, AND followed by AND and AND followed by OR. They produce 33 distinct four-input functions. The resulting model matched all four overlap targets exactly but none of the four dual targets. The missing computation needs OR followed by AND. Both operations are already present. Inspect composed.json for all practice and recipient results. No purchase policy or fresh-fit advantage inferred. The next comparison must include a fixed operator set and a cold reconstruction with the same memory.

These pilots do not change G2 or the development ledger.
