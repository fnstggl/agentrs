# Posterior comparison projection

Use the evidence root, the same survey dependencies, and one thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/work/.cache/survey-deps:$PWD"
python -B -m unittest survey.review.test_read_project
python -B -m survey.review.read_project | cmp - survey/review/read_project.json
```

The five original histories of orders have 400 paired fits, 800 releases
and 1,200 endpoint records. All are eligible under the archived caps.
The two outputs of one fit share the same resource record. Counting
each fit once gives 55.201924311 CPU seconds before graph emission.
The checker verifies prefixes against the paid archives, correspondence
with the earlier Phase metadata and graph, active-site signs and
occupancy, eligible controls, graph construction, encoded bytes and
charges, fresh signs, executions, hashes and grades. It uses the earlier
independent survey and comparison readers.

For each of 160 structural fits the movement calculation averages over
times and regimes and folds displacements by symmetry. Weight omitted
at zero displacement cannot cause a mismatch. For each weighted
nonzero pair the agreement probability is one half plus one half
of the expected product of the two posterior signs times their two
predicted signs. The earlier Phase objective omits pairs in a common
measured component. Those pairs always agree. Hence Phase quality is
one plus half the difference between its logged objective and the total
motion mass of the remaining pairs. This formula agrees within 2e−12.
A synthetic Markov recursion checks the weights independently. Counts
of site choices, threshold values, incident comparisons, changes and
sample products agree, subject to the reported sweep counts.

On Rival at 16 the joint projection gives 21,621 Lag and 21,350 Run
hits. The marginal projection gives 21,606 and 21,315. At cold 32,
the counts are 24,310 and 24,426 for joint versus 24,320 and 24,427
for marginal. These are observed results on eight paired groups.

The native posterior samples, fitted unmeasured integers and internal
objectives are inputs. The checker tests order and consistency of the
reported internal objectives and independently evaluates actual outputs.
It does not certify the continuous approximation, perform the coordinate
search again, or establish historical timing and process isolation.
