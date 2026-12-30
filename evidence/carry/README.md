# Stop discarding the population after each purchase

[Worker source](https://github.com/fnstggl/agentrs/blob/21281b7f650373d12eed67350805006ea69b20c2/swm/experiments/swm3/v3/twins.py#L201-L254) · [Opt-in patch](increment.patch) · [Results](results.json) · [Run receipts](receipts.tar.xz.b64) · [Earlier trace audit](../pairing_practice.json)

The worker already keys first draws by pair in Reader.half and Lanes. Reader.once still starts each update by drawing new places and operation codes, then scores them against all purchased answers. Reading the same rows again through the cache is different from continuing a search. We tested a continuation in an isolated CPU port. Neither worker branch, frozen output, launcher nor campaign was changed.

## Algorithm and test

Set persist on a new Live instance, do an explicit believe at the root and after each purchase, and let Live.only slice the current population when neighbors stop. For each population carry the bindings, inner and outer operation codes, stored identities and marginal log evidence. For old paid rows A, newly purchased rows B and graph h the intermediate log target up to a constant is

    log prior(h) + log p(A|h) + t log p(B|h), 0 <= t <= 1.

Only the likelihood of B raised to the increase in t can enter the incremental weights. Mutation uses the full expression because proposals change the explanation of earlier rows too. Retain the old log evidence and add the new log normalizers. Reject cold caches and mixed restart modes. Full refresh is still the default. This is approximate sequential Monte Carlo. Early resampling can destroy rare alternatives.

The opt-in experiment uses an explicit eight-example snapshot, all initial population tensors and evidence terms compared before purchase within each pair, plus hashes across runs. The worker uses the prefix for deployment. The proposal likelihood here addresses only paid changed-side rows. We ran the real numerical wave path on CPU from the worker's six openly released practice pairs, two histories, no training, 8 chains per population, 128 initial proposals, 40 moves, 64 candidates per export. The warm path starts with the 32 retained draws per population. All fixed horizons use the actual stopping loop with forced continuation. A separate mixed-stop test closes lanes at 8,16,24,32. Purchases are predetermined. This is a reader test only. It does not certify the live worker, the learned maker, a trained blind comparison, the sealed campaign or new capability.

The check program reconstructs 264 fits and predictions from graph fields plus the common public inputs using a new invocation of the solver, with bitwise comparison. Removing continuation reproduces the ordinary cold path. Restoring continuation reproduces every state digest, decision, graph and prediction. Replacing only the last eight proposal replies by the twin's keeps all pre-purchase states and decisions the same and changes 10/12 final graphs. Fits consume the original labels. The crossed final belief also affects ranking. This intervention does not isolate proposals alone. All reported scores are exploratory.

|Mean changed-side log loss, lower is better|Usual ranking|Changed-side ranking|
|---|---:|---:|
|Continuation at 16|.9801|.9860|
|Batch restart at 16|.9578|.9625|
|Same continuation graph refitted on 32|.8813|.8835|
|Same batch graph refitted on 32|.8885|.8814|
|Continuation reselecting at 32|.8724|.9169|
|Batch restart reselecting at 32|.8963|.8603|
|Rebuild after every lot at 32|.8483|.8077|
|Continuation with crossed final lot at 32|.8820|.9136|

Changing which questions count changed 6/12 continued graphs at 32 and worsened their loss. It helped the ordinary and batch readers. The effect depends on the population. The batch restart uses the worker's work target. Whole searches overshoot. Mean work at 32 before export was 307264 for continuation, 351029 for rebuilding each time, 360608 for batch. The meter counts operation evaluations, excluding some costs. The continuation path also consumed more CPU seconds than rebuilding in this run. No equal-compute win. Keep rebuilding as a control. Do not adopt pure persistence as default.

## Reproduction

Use an untouched checkout at the exact worker SHA above as WORKER. Use the evidence checkout for the following commands. Only the two open toy histories represented by six pairs in practice_twins are in scope. The checker accepts exactly one publicly offered toy grading file, checked by Git blob ID. It cannot read the registered test. No torch checkpoint is loaded. The CPU port checks each source blob before extracting numerical sections, replaces CUDA device literals and resolves imports for the reachable functions only. It does not run the campaign, dispatcher or report reader. The source patch is a candidate for separate future development. Do not resume an old job with it.

```sh
# Python 3.12, torch 2.16.0+cpu, numpy 2.3.5, patch
cd evidence
d=$(mktemp -d)
mkdir "$d/out" "$d/repeat"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python carry/port.py "$WORKER" "$d/modules"
export PYTHONPATH="$d/modules:${PYTHONPATH:-}"
p="$WORKER/swm/results/swm3/v3/practice_twins"
python -m lab.pairing_trace "$p"
for n in 16 32; do
  for arm in warm batch; do python carry/run.py "$p" "$d/out" "$n" "$arm"; done
done
for arm in cold cross ragged; do python carry/run.py "$p" "$d/out" 32 "$arm"; done
for arm in erase warm; do python carry/run.py "$p" "$d/repeat" 32 "$arm"; done
python carry/check.py "$p" "$d"
```

The receipts archive contains all nine run metadata files, including outcomes of decisions, forecast vectors, population and graph digests, work, selected indices and release masks. Regenerate numerical arrays locally with run.py. Times vary. Initial harness errors were a missing wave library and a one-digit horizon parsed as two digits. Both were corrected before grading. The practice export audit also caught a precision mismatch and a mutation in each batch rather than a single mutation overall. See pairing_decision.md.
