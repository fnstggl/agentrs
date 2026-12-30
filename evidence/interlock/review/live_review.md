# Independent internal check of the 060883ad development study

Run from evidence/ on the pinned study files, Python 3.12 and NumPy 2.5.4.
Set OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and MKL_NUM_THREADS to 1.
With pipefail, run `python interlock/review/live_check.py | cmp - interlock/review/live_result.json`
then `python interlock/review/test_live_check.py`. Floating commitments are
specific to the numerical runtime. Full check cost about 66 CPU seconds
and the 23 planted corruptions another two. Use the pilot reader alongside
this one. Neither imports the study or learner.

I reconstructed the eight practice histories, including 384 episodes,
all restricted targets, proposal counts and three learned coefficient
vectors per history. All 64 rows matched. I reselected the 1,536 live
actions and all 3,072 alternate buyer actions. Every recorded live event
and checkpoint commitment agreed. I regenerated each control choice,
reassembled canonical graph bytes against every VM hash, then independently
solved the readouts and compared every packed prediction, grade and graph
step count on both caps and on fresh recipients. Bytes themselves are
reconstructed from syntax. The identity check compares both recorded
hashes to one reconstruction. Hashes cannot demonstrate process isolation,
actual execution order or absence of unlogged access.

| Changed class, 2,048 decisions each | Live 16 and 32 | Pooled 16 and 32 | Preferred centroid 16 and 32 | Revised 32 | Rebuild 32 | Fresh preferred centroid 32 |
|---|---:|---:|---:|---:|---:|---:|
| Latch | 1,067 | 1,067 | 1,544 | 1,595 | 1,595 | 1,799 |
| Reset | 1,611 | 1,611 | 1,795 | 1,797 | 1,797 | 1,923 |

The pooled competitor produced identical deployments in **all 64 cases** at
both budgets. Rebuilding with all 32 responses recovered the revised graph
every time. The separate restart penalty is necessarily zero for each exact
survivor because commissioning already fixes both head outputs. This
duplicates pooled ranking. The live tie against pooled is an empirical
result independent of replay. The preferred centroid beat live in every latch group.
362 of 512 late changed purchases already had unanimous predictions. Keep
the eight group units and the two mechanism classes separate.

Only 4 of 32 changed donors retained the correct operation triple. Five
changed donors retained no register, making cut and wrong-update tests
ineffective there. They remain in the denominator. Restoration matched.
On latch, intact donation scored 992 versus 1,067 without a fragment and
1,025 with rotated update. On reset those totals were 1,607, 1,351 and
1,582. Misleading donors reduced each unchanged/relabelled stratum from
2,048 to 1,669. Keep and relabel share a law up to output polarity.

Candidate-word counts in live_result.json cover practice, live, both
other buyers combined and all transfer searches separately. Each buyer
received 2,048 traces costing 20,480 units. Transfers used 512 more traces
costing 5,120. I checked the arm counters individually. Summing those
would double-count reused results. They exclude substantial compute such
as ranking and serialization. I did not verify elapsed time, peak memory,
service timing, later repairs, external provenance or either confirmation
panel. The reviewed evidence is synthetic. This is a development veto and
carries no gate approval.
