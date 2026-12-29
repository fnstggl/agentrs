# Can a policy learned on sensors decide what to measure in SQLite?

**It beats random probing. A variance heuristic matches it.** The [frozen test](sqlite_plan.md) passes its basic transfer criterion on both panels and fails its stronger criterion on both. The weight transfer is narrow. The hypotheses, observation model and meaning of three groups were supplied. Every index combination evaluated here was already in the reference library.

## What ran

[SQLite 3.55.0](sqlite_lab.py) executed 39,424 read-only aggregate queries against 352 synthetic in-memory databases with 1,024 rows each. For each of 56 requests both forced index plans returned identical answers. Work is one plus the number of VM progress callbacks per 16 instructions. This is a proxy for effort. No elapsed query time or speedup is inferred.

The library holds 96 reference databases (10,752 executions). Each of 32 profiles combines an index pair, skew direction and column dependence. On each new database, the [policy](sqlite_policy.cjs) can measure one of 48 request-plan combinations at a time. [Replay](sqlite_panel.cjs) reveals only the selected cost. Thirty-two other requests test whether the policy routes them well. We hid each target profile. Both test panels have 128 databases. The second shifts skew and correlations. All use the same query catalogue.

The controller uses the [sensor weights](learn_weights.json) on 13 features of disagreement among predicted outcomes. Six input-only features are zeroed. Every answer reweights the profiles by a heavy-tailed likelihood of transformed cost. Routing takes the lower posterior mean work. The controller learned neither SQL nor index design. It selected observations.

## Results

Mean excess work as a percentage of the best possible routing per database, excluding probes. Lower is better. Columns are probe counts.

| Panel and policy | 0 | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|---:|
| Fresh, transferred | 74.29 | 12.62 | 1.01 | 0.45 | 0.46 |
| Fresh, variance | 74.29 | 12.62 | 1.27 | 0.48 | 0.44 |
| Fresh, random | 74.29 | 22.38 | 9.07 | 3.11 | 0.68 |
| Shift, transferred | 80.16 | 18.88 | 5.21 | 2.68 | 2.49 |
| Shift, variance | 80.16 | 18.88 | 5.79 | 2.67 | 2.46 |
| Shift, random | 80.16 | 42.81 | 22.99 | 7.96 | 3.36 |

At four probes the transferred rule saves 2.66 percentage points [1.68, 3.66] and 5.28 [3.74, 6.93] against random. Against variance the differences are 0.031 [−0.026, 0.087] and −0.008 [−0.275, 0.268]. These 95% paired bootstrap intervals condition on the fixed reference library and resample databases within profile. A 24-history version scores 0.44% and 2.82%. A controller that plans on its own forecast while the router receives the true measurements scores 1.04% and 4.82%. The trained input-only rule scores 0.73% and 4.22%. Approximate lookahead scores 0.56% and 3.22% at four, then beats the transferred rule on shifted databases at eight.

**The best measurement count depends on what is charged.** Including actual probe work for this batch of 32 decisions, two probes cost 13.97% and 19.26% above ideal, four cost 20.55% and 24.71%, eight cost 57.40% and 65.47%. A simple impact heuristic at two yields 13.34% and 16.96%. These figures exclude the reference library, sensor practice and planning. The [full results](sqlite_results.json) include observed selector and replay milliseconds, which share diagnostic computations across methods. No all-in advantage is established.

## Reproduce

From evidence/ with Python and Node, use the recorded work table for exact inputs or regenerate with the indicated SQLite version. Fresh runs can differ in timing. The four archives preserve the original policy outputs.

```sh
# Optional regeneration of the work table
python3 sqlite_lab.py > regenerated.json
# Replay from recorded inputs
node sqlite_panel.cjs sqlite_actual.json > sqlite_data.jsonl
node sqlite_read.cjs
# Alternatively read the original traces, including timing
cat sqlite_run_0[0-3].jsonl > sqlite_data.jsonl
node sqlite_read.cjs
```

A decisive harder test must remove entire combinations from reference memory. A lookup policy that infers the correct catalogue entry explains these results.
