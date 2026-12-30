# Reproduction and provenance

Run from evidence/ in Bash with the Python 3.12 environment and NumPy 2.5.4.
No access to private prompts, caches, participant or sealed data is needed.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m work.attempt
python -m work.route
python roadmap.py next "$PWD/work/ACTIVE.jsonl"
python -m interlock.report | cmp - interlock/report.json
python -m inventory.summary | cmp - inventory/summary.json
python -m unittest work.test_route interlock.test_gate inventory.test_recovery
```

A hold is a scientific decision with a successful process exit. Independent
internal reproductions check much more than the summaries. These readers
recompute training, choices, program bytes, tests and transfer outcomes.

```bash
set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python inventory/review/reader.py | cmp - inventory/review/result.json
python inventory/review/development.py | cmp - inventory/review/development.json
python inventory/review/extended.py | cmp - inventory/review/extended.json
python -m inventory.review.reuse_check | cmp - inventory/review/reuse_result.json
python -m inventory.review.safety_check | cmp - inventory/review/safety_result.json
python -m inventory.review.optimal_check | cmp - inventory/review/optimal_result.json
python -m unittest inventory.review.test_reader inventory.review.test_development inventory.review.test_extended inventory.review.test_reuse_check inventory.review.test_optimal_check
```

To regenerate fresh timings in an isolated copy, keep the published raw
files as inputs for later steps to preserve the original measurement chain.
Use an empty inventory/.cache at the start. Generated files go to the cache
or stdout. Compare generated records except time and RSS with the recorded
ones. Never replace a completed checkpoint with different data.

```bash
groups=(20 21 22 23 24 25 26 27)
python -m inventory.screen > /tmp/new-inventory-screen.jsonl
python -m inventory.practice "${groups[@]}"
python -m inventory.study "${groups[@]}"
python -m inventory.reuse "${groups[@]}"
python -m inventory.learn_value "${groups[@]}"
python -m inventory.extend "${groups[@]}"
python -m inventory.safety "${groups[@]}"
python -m inventory.optimal > /tmp/new-inventory-optimal.jsonl
python -m inventory.profiles > /tmp/new-inventory-profiles.jsonl
```

The aggregation order is group-major with return, spend, keep and flip
within each group. Temporary practice records at 100, 1,000 and 10,000
and the small utility coefficients are retained for exact reconstruction.
The independently checked raw results include all failures. Only elapsed
time and host peak memory are expected to vary for these software versions.

The detached execution sources below were integrated as new fast-forward
commits after independent additions elsewhere in the same branch. Files
were compared byte for byte in inventory, lab, work and interlock.
Historical records were untouched.

| Step | Execution | Published |
|---|---|---|
| Screen |22c33783|f05e2083|
| Paid omission practice |281ef1f1|70bdad0b|
| Development |0e2988ca|7fac2723|
| Rebinding |2b338af1|5a897e27|
| Future utility practice |3bb28a06|e0fe11d3|
| Edits |00134139|2ec49677|
| Topology control |359f3b93|821c330c|
| Conventional optimum |2a05be4b|b91ca95f|
| Curves |646914cb|328d8b53|
