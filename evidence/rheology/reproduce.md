# Rebuilding the pressure-memory evidence

Run from evidence/ with Python 3.12.14, NumPy 2.5.4, CPU PyTorch
2.15 and one numerical thread. Use a fresh local cache for regeneration.
The measurements shipped here are immutable. Primary rows use xz
compressed JSON lines in base64. Model weights stay out of the repository.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
set -eo pipefail
python -m rheology.report | sha256sum
python -m unittest rheology.test_memory rheology.test_inverse
python rheology/review/reader.py | cmp - rheology/review/result.json
python rheology/review/physics.py | cmp - rheology/review/physics.json
python -m rheology.review.integer | cmp - rheology/review/integer.json
python rheology/review/deployed.py | cmp - rheology/review/deployed.json
python rheology/review/binary_deploy.py | cmp - rheology/review/binary_deploy.json
python rheology/review/transport_review.py | cmp - rheology/review/transport.json
python rheology/review/transport_ablation.py | cmp - rheology/review/transport_ablation.json
python -m rheology.review.twins | cmp - rheology/review/twins.json
```

Report SHA-256 on this build is
`414c5563812fa8a0ff54e4dfd4b6208e883faa804d016ff9a24e1fc93aad233e`.
For a full check train the three paths. Training saves checkpoints on
every complete block and checks source and model hashes on reuse.
Local time and memory readings will differ from the archived run.

```bash
groups=(20 21 22 23 24 25 26 27)
for mode in live flat shuffle; do
  python -m rheology.teach "$mode" 10000 "${groups[@]}"
done
python rheology/review/teach_review.py validation | cmp - rheology/review/validation.json
python rheology/review/teach_review.py replay | cmp - rheology/review/replay.json
python rheology/review/neural_review.py | cmp - rheology/review/neural.json
python rheology/review/conditional_review.py | cmp - rheology/review/conditional_review.json
python -m rheology.review.late_check | cmp - rheology/review/late_result.json
python rheology/review/worlds.py | cmp - rheology/review/worlds.json
python rheology/review/service_review.py | cmp - rheology/review/service_review.json
python -m unittest rheology.review.test_{reader,integer,deployed,teach_review,late,transport_review,service_review,worlds}
```

Independent reviews cover [pilot](review/review.md), [integer solver](review/integer.md),
[practice](review/teach_review.md), [deployment](review/deployment.md),
[posterior sampling](review/worlds.md), [late](review/late_review.md),
[transport](review/transport_review.md) and [service](review/service_review.md).

For a new timing run, use a separate scratch copy. Preserve original
archives for comparison. Direct new output archives to an empty
scratch directory by invoking the runners from an isolated copy with
the respective destination absent. Generate pilot JSON lines with
`python -m rheology.pilot 0 1 2 3`. Use the original pilot archive
for `python -m rheology.challenge`. With the training groups above
run `python -m rheology.study all "${groups[@]}"`, then
`python -m rheology.addition` and `python -m rheology.compress "${groups[@]}"`.
For late, transport and posterior run their modules with the same group
arguments. Study, compress, late, transport and posterior accept
`archive` in place of their positional arguments after all groups
complete. Transport uses the published primary and conditional inputs.
The profile and service modules need no arguments. A fresh timing
archive will have a different byte digest. Do not substitute it for the
original in the historical readers.

## Execution commits and published equivalents

Concurrent work added separate directories during development.
Cherry-picking onto that head preserved the source and measurement
trees, checked with git diff. For historical receipt provenance use
these correspondences.

| Execution | Published | Scope |
|---|---|---|
|394031e5|76d53ef4|Pilot|
|35f3313d|893bbad4|Practice|
|27bf5368|8d96ea7b|Integer pilot|
|82e5a29b|35789469|Main study registration|
|ee652759|29115a8a|Binary partition challenger|
|d0bc4834|86764676|Conditional support|
|af2ace2d|7ae55458|Late releases|
|da38e664|2f84edcc|Transfer|
|8c588e96|8d56da23|Posterior ordering|
|c1ca1944|0380e646|Checkpoint|
