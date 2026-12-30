# Protocol editor reproduction

Run from `evidence/` on one CPU thread per process with Python 3.12.14,
NumPy 2.5.4 and CPU PyTorch 2.15. Preserve the published artifacts.
Each base64 file decodes to an xz stream of JSON lines. Hash manifests
include the original process telemetry. New runs can have different
timings and peak memory. Perform comparisons to published bytes in the
intact checkout and generate new archives in a separate disposable
copy. No remote resources, private material or original weights needed.

## Recompute published measurements

```sh
set -e -o pipefail
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c morphism/panel.sha256
sha256sum -c morphism/probes.sha256
sha256sum -c morphism/service.sha256
for report in summary report late timing
do
    python -m morphism."$report" | cmp - morphism/"$report".json
done
python -m morphism.test_probe
python -m morphism.test_port
python -m work.attempt
python -m work.route
python roadmap.py next "$PWD/work/ACTIVE.jsonl"
```

The [historical challenge](review/review.md),
[editor differential](review/editor_review.md),
[panel deployment](review/panel_check.md),
[extensions](review/completion_review.md),
[question budget](review/ambiguity.md),
[probe deployment](review/probe_deploy.md) and
[service audit](review/service_deploy.md) have separate commands.
The [training](review/training_review.md),
[original selection](review/search_review.md),
[purchase](review/probe_review.md) and
[recipient](review/port_review.md) checks use local practice arrays
or trained checkpoints. Regenerate them with the following command.
Load only locally trained checkpoints.

```sh
python -m morphism.teach 10000 0 1 2 3 4 5 6 7
```

The final summary and timing code uses the original archives directly.
For an interrupted new run, repeat the corresponding group command
in its own copy. Completed units are read back. Do not inject changed
code into an in-progress cache. The practice model and optimizer
resume at each saved training count. The service checkpoints are per
device, the purchase checkpoints per device and buyer, and the
completion and transfer checkpoints per group.

## Regenerate

For a fresh run use an empty local cache and an output area without
the published archives. Preserve the `dialogue_*.jsonl` inputs. Use
a fresh copy of the tracked source. The following shell snippet
prepares that copy from a checkout with the study committed.

```sh
root=$(mktemp -d)
git archive HEAD -- . | tar -x -C "$root"
cd "$root"
mkdir -p originals
mv morphism/*.xz.b64 originals/
for job in screen rival
do
    python -m morphism."$job" 0 1 2 3 4 5 6 7
    python -m morphism."$job" archive
done
python -m morphism.teach 10000 0 1 2 3 4 5 6 7
python - <<'PY'
import base64, lzma
from morphism.teach import ROOT, TMP
files=sorted(TMP.glob('editor-*.json'))
assert len(files)==96
lines=b''.join(f.read_bytes()+b'\n' for f in files)
(ROOT/'teaching.xz.b64').write_bytes(base64.b64encode(lzma.compress(lines))+b'\n')
PY
python -m morphism.panel 0 1 2 3 4 5 6 7
python -m morphism.panel archive
python -m morphism.diagnose
python -m morphism.necessity
for job in complete probes transfer
do
    python -m morphism."$job" 0 1 2 3 4 5 6 7
    python -m morphism."$job" archive
done
python -m morphism.service 0 1 2 3 4 5 6 7
```

The commands above are ordered by dependency. Data digests incorporating
CPU or wall time change on regeneration. The original run also tested
staged training, installation of a fresh optimizer state from disk, and
identical predictions after restart. See the coverage notes for each
reader. No verifier approved a gate.
