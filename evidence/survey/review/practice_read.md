# Independent readback of the paid spatial updater

The released practice receipts and the cached arrays gave identical counts and commitments. The independent implementation regenerated the 800 already purchased blocks. The eight histories contain 80,000 installations, 2,560,000 orders, 30,720,000 scalar replies and 38,400,000 paid actions. Both training conditions used the same histories. The control does not double the acquisition bill.

## Sensor, prefixes and training

The reader walks each direction explicitly and constructs the transverse half-lines from positions along the first circuit. At the four disclosed widths it uses dense separable periodic Gaussian matrices on the committed noise draw. Every order and reply array matched its digest. For block zero in each history the public single-installation meter also matched all 25,600 orders. The sensor reconstruction is separate from the learner. Only signed readings, paths, cuts and independent orientation choices enter the target reconstruction.

Parity around each circuit must close. Accumulated parity and the chosen root orientation give the sites along the circuit and thence along each transverse path. Repeated visits agree. First-visit positions yield the prefix and continuation. For a cut after n active orders, 12n minus the number of paired transverse origins is the number of known sites. The two opposite half-lines from each such origin share an endpoint.

All 12,967,734 continuation sites were disjoint from their own visible inputs. The control rolls the entire 100-installation block of future maps and masks one position before sampling the 20-example updates. Of those rolled sites, 4,275,205 (32.97%) overlap visible positions in their recipients. Thus the control alters the joint geometry of masks and observations along with correspondence. The recorded pre-update scores in both conditions use correctly paired future observations.

All 16 training archives agreed with the local training records, final optimizer states had the expected structure, and all 64 parameter checkpoints matched. Frozen pre-update scores and logit digests reproduced at each available pre-update snapshot (0, 100 and 1,000 examples). For history zero an independent functional convolutional implementation with explicit clipping and Adam arithmetic matched all 1,000 live updates including losses, gradient norms, all pre-update scores, parameter digests and both terminal Adam moments. An in-memory save and reload after 100 examples gave the same checkpoints as uninterrupted training through 1,000. The shifted control also matched through 1,000. The original early optimizer state was superseded. These checks validate deterministic recovery from the data and initialization. They cannot establish the actual interruption time.

## Separate practice diagnostic

The fixed group 520 block zero adds 100 installations, 3,200 orders, 38,400 replies and 48,000 actions. None entered the training totals. Its 17,424 later sites are reused across the 40 frozen comparisons. Every archived grade and logit digest matched. The double-precision gradient checks, small four-record fit and seven equal-update comparisons reproduced from the released receipts. These diagnostics share a single extra panel.

A post hoc check uses the exact receptive field. Each iteration expands spatial dependence by at most one site along each axis. At distance greater than three in the periodic maximum norm from every observed site, both orientation inputs are identical throughout the receptive field. Their output difference vanishes for every choice of parameters. This forces ties on at least 1,560,710 training continuations and 2,395 held continuations at three iterations. All 40 held snapshots returned zero there. For the strict positive-margin criterion the held hit fraction cannot exceed 0.862546. At one iteration at least 8,916 held sites tie. A tie contributes log(2) to cross-entropy. These strict hit bounds apply to the antisymmetrized site diagnostic alone. They do not bound an exported rule with a tie convention or a different input schedule.

## Reproduction

Use one CPU thread from the evidence directory with the pinned dependencies. The following commands use the public receipts.

```sh
export PYTHONPATH=work/.cache/survey-deps:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m survey.review.practice_read public | cmp - survey/review/practice_read.json
python -m survey.review.train_read public-restart | cmp - survey/review/restart.json
python -m survey.review.train_read public-full | cmp - survey/review/full_restart.json
python -m survey.review.adequacy_read public | cmp - survey/review/adequacy_read.json
python -m survey.review.footprint | cmp - survey/review/footprint.json
python -m unittest survey.review.test_practice_read
```

With the original local cache under `work/.cache/survey/learn`, also run

```sh
python -m survey.review.practice_read | cmp - survey/review/practice_read.json
python -m survey.review.train_read records | cmp - survey/review/train_read.json
python -m survey.review.train_read full | cmp - survey/review/full_restart.json
python -m survey.review.adequacy_read series | cmp - survey/review/series_read.json
```

The full replay uses PyTorch's CPU kernels and autograd, plus the same PCG64 and tensor random primitives as the original experiment. Exact float hashes can vary by backend. Only group zero has an update-level replay. The other histories have snapshot and chronology checks. Reported timings and memory are checked for valid ranges and correspondence to the original records. The step timer includes first-time data preparation where applicable, so adding all preparation times would double count work. These checks do not attest wall-clock chronology, certify deployment performance or approve a scientific gate.
