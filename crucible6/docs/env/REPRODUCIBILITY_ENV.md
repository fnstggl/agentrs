# Crucible reproducible environment (rebuilt 2026-12-06)

This file records the rebuild of the Crucible Python environment, the pinned model weights and the public calibration
datasets after the original machine was lost. Everything was done with CPU only (`CUDA_VISIBLE_DEVICES=""`), under
`taskset -c 24-111`, with `OMP_NUM_THREADS`/`MKL_NUM_THREADS` set to 8. Nothing was committed or pushed. No git config
was changed. /venv/main, /workspace/cam-reuse, /workspace/agentrs and the recovery worktree were not modified.

**Use it:** `. /workspace/crucible6-work/env.sh`. It exports variables in the current shell only; see the file.
Then, for example:
`cd /workspace/agentrs-wt-c5recovered/crucible && PYTHONPATH=src crun python -m pytest -q tests/<file>`.

| item | where | status |
|---|---|---|
| venv (Python 3.12.16) | `/workspace/venvs/crucible` | 131 packages, `uv pip check` clean |
| standalone CPython 3.12.16 | `/workspace/venvs/.python` | uv-managed (python-build-standalone), same version as /venv/main |
| Playwright Chromium (build v1117, Chromium 125.0.6422.26) | `/workspace/venvs/ms-playwright` | headless launch verified |
| PostgreSQL 16.15 binaries | `/usr/lib/postgresql/16/bin` | initdb/pg_ctl/psql verified in a temp dir; no cluster, no service |
| ffmpeg 6.1.1 (with libflite), ffprobe, sox | `/usr/bin` | already installed, flite filter present |
| 8 pinned HF models | `HF_HOME=/workspace/.hf_home` | all at pinned commits, every weights file SHA-256 verified |
| 4 calibration datasets | `/workspace/data/crucible` | all files pass `crucible.calibration.datasets.verify` and `validate_schema` |
| GH Archive window | `/workspace/data/crucible/gharchive_2024-10-07_96h` | **partial: 3 of 96 hours** (download budget), all 3 verified |
| semantic benchmark data | n/a | **unavailable**: it was not a public download (see below) |

Source of truth for versions: the recovery worktree `/workspace/agentrs-wt-c5recovered` (branch
`feat/crucible-5-recovered`, at commit `cb258e35c` when read). Files read: `crucible/requirements.lock.txt`,
`crucible/pyproject.toml`, `crucible/src/crucible/semantic/encoders/models.py`,
`crucible/src/crucible/semantic/data/routing.json`, `crucible/src/crucible/calibration/{datasets,criteo,gharchive,retail}.py`,
`crucible/docs/v5/calibration/DATASETS.md`, `crucible/docs/v5/calibration/datasets/*.json`, `crucible/docs/v5/ARTIFACTS.json`.

Note: there is no `calibration/acquire.py`. Acquisition is `crucible.calibration.acquire(name)`, which is
`datasets.acquire`. It dispatches to the acquirer modules `criteo`, `gharchive` and `retail`.

---

## 1. Python environment

### Commands run

```bash
# uv 0.13.9. The machine's defaults (UV_NO_CACHE=1, UV_LINK_MODE=copy, UV_PYTHON_INSTALL_DIR=/.uv/...) were overridden
# so everything stays under /workspace/venvs.
export UV_NO_CACHE=0 UV_CACHE_DIR=/workspace/venvs/.uv-cache UV_LINK_MODE=hardlink \
       CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 UV_CONCURRENT_INSTALLS=8
taskset -c 24-111 uv python install 3.12.16 --install-dir /workspace/venvs/.python --no-bin
taskset -c 24-111 uv venv /workspace/venvs/crucible \
    --python /workspace/venvs/.python/cpython-3.12.16-linux-x86_64-gnu/bin/python3.12 --prompt crucible
taskset -c 24-111 uv pip install --python /workspace/venvs/crucible/bin/python \
    -r /workspace/crucible6-work/requirements-crucible.in \
    --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu \
    --index-strategy unsafe-best-match
PLAYWRIGHT_BROWSERS_PATH=/workspace/venvs/ms-playwright taskset -c 24-111 \
    /workspace/venvs/crucible/bin/playwright install chromium        # --with-deps was not needed
uv pip freeze --python /workspace/venvs/crucible/bin/python > /workspace/crucible6-work/requirements-crucible-venv.txt
```

To rebuild the same env exactly, install from the freeze:
`uv pip install -r requirements-crucible-venv.txt --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match`.
The two indexes are needed because of `torch==2.14.1+cpu`.

The crucible package itself is **not installed** (no editable install, so no egg-info in the shared worktree). Run with
`PYTHONPATH=src` from `crucible/`; `tests/conftest.py` also inserts `src/`.

### Input requirements (`requirements-crucible.in`) and deviations from the lock

* Every pin in `crucible/requirements.lock.txt` is kept exactly, except **torch: the lock has `2.14.1+cu126`; this env
  has `2.14.1+cpu`**. It is the same version, CPU build, because GPUs are not to be used. /venv/main has
  torch 2.11.0+cu128, which differs from the lock.
* Extras `dev`, `v5-calibration`, `v5-semantic-encoders` were installed from their requirement lists. The package was
  not installed via the extras. Pins come from the pyproject comment for E2 (scikit-learn 1.9.1, scipy 1.18.1, joblib
  1.6.0, threadpoolctl 3.8.0). `pandas` is unpinned in crucible: **3.1.1** was taken from the repo-root
  `requirements.lock.txt`, which shares numpy/pytest/matplotlib/gymnasium pins with the crucible lock. Pillow,
  huggingface_hub and safetensors are unpinned upstream and were left to the resolver: 13.0.0, 2.6.0 and 0.8.0.
* Added: pytest-xdist 3.8.0, jax[cpu] 0.12.1 (latest stable on 2026-12-06), flax 0.12.12, optax 0.2.9.
* Inconsistency in the repo (not fixed): the lock pins `playwright==1.44.0`, but the `browser` extra in
  pyproject.toml says `playwright>=1.48`. This env follows the lock (1.44.0). Its Chromium build v1117 still
  downloads and launches. Upgrading means re-running `playwright install chromium` for the new version.

### Key versions

python 3.12.16 · numpy 2.5.4 · torch 2.14.1+cpu · jax/jaxlib 0.12.1 (CpuDevice) · flax 0.12.12 · optax 0.2.9 ·
transformers 5.23.0 · tokenizers 0.23.3 · huggingface_hub 2.6.0 · safetensors 0.8.0 · scipy 1.18.1 ·
scikit-learn 1.9.1 · pandas 3.1.1 · playwright 1.44.0 · gymnasium 1.4.0 · pettingzoo 1.27.0 · hypothesis 6.170.17 ·
pytest 9.2.0 · pytest-xdist 3.8.0 · pytest-timeout 2.4.0 · psycopg 3.3.9 · fastapi 0.165.0 · matplotlib 3.11.2

### `uv pip freeze` (also in `requirements-crucible-venv.txt`)

```
absl-py==2.5.1
aiofiles==25.1.0
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
attrs==26.1.0
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
contourpy==1.4.0
cryptography==51.0.1
cycler==0.12.1
decorator==5.3.2
etils==1.15.0
execnet==2.1.2
farama-notifications==0.0.6
fastapi==0.165.0
filelock==4.3.3
flax==0.12.12
fonttools==4.69.1
frozenlist==1.8.0
fsspec==2026.9.0
gcsfs==2026.10.1
google-api-core==2.45.0
google-auth==2.63.3
google-auth-oauthlib==1.5.0
google-cloud-core==2.8.0
google-cloud-storage==3.17.3
google-cloud-storage-control==1.17.0
google-crc32c==1.9.1
google-resumable-media==2.11.0
googleapis-common-protos==1.76.0
greenlet==3.0.3
grpc-google-iam-v1==0.14.6
grpcio==1.86.0
grpcio-status==1.86.0
gymnasium==1.4.0
h11==0.16.0
hf-xet==1.8.0
httpcore==1.0.9
httpcore2==2.18.0
httpx==0.28.1
httpx2==2.18.0
huggingface-hub==2.6.0
humanize==4.17.0
hypothesis==6.170.17
idna==3.21
iniconfig==2.3.1
jax==0.12.1
jaxlib==0.12.1
jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
markdown-it-py==4.3.0
markupsafe==3.0.4
matplotlib==3.11.2
mdurl==0.1.2
ml-dtypes==0.7.0
mpmath==1.3.0
msgpack==1.2.4
multidict==7.2.1
narwhals==2.30.0
networkx==3.7
numpy==2.5.4
oauthlib==4.0.1
opentelemetry-api==1.46.1
opt-einsum==3.4.0
optax==0.2.9
orbax-checkpoint==0.12.13
packaging==26.4
pandas==3.1.1
pettingzoo==1.27.0
pillow==13.0.0
playwright==1.44.0
pluggy==1.7.0
prometheus-client==0.26.0
propcache==0.5.4
proto-plus==1.29.0
protobuf==7.36.2
psutil==7.2.2
psycopg==3.3.9
psycopg-binary==3.3.9
pyasn1==0.6.5
pyasn1-modules==0.4.2
pycparser==3.12
pydantic==2.14.4
pydantic-core==2.50.5
pyee==11.1.0
pygments==2.21.0
pyparsing==3.3.3
pytest==9.2.0
pytest-timeout==2.4.0
pytest-xdist==3.8.0
python-dateutil==4.0.0
python-multipart==0.0.34
pyyaml==6.0.3
regex==2026.12.2
requests==2.34.2
requests-oauthlib==2.0.0
rich==15.0.0
safetensors==0.8.0
scikit-learn==1.9.1
scipy==1.18.1
setuptools==84.2.1
shellingham==1.5.4
simplejson==4.3.0
sortedcontainers==2.4.0
starlette==1.10.0
sympy==1.14.0
tensorstore==0.1.87
threadpoolctl==3.8.0
tokenizers==0.23.3
torch==2.14.1+cpu
tqdm==4.70.1
transformers==5.23.0
treescope==0.1.11
truststore==0.10.5
typer==0.29.3
typing-extensions==4.16.0
typing-inspection==0.4.5
tzdata==2026.6
urllib3==2.8.0
uvicorn==0.54.0
uvloop==0.23.0
yarl==1.25.1
zipp==4.1.2
```

## 2. System packages

Installed with `apt-get install --no-install-recommends` under `taskset -c 24-111`. `/usr/sbin/policy-rc.d` already
returns 101, so no service was started:

```bash
DEBIAN_FRONTEND=noninteractive apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends postgresql-common
mkdir -p /etc/postgresql-common/createcluster.d
printf 'create_main_cluster = false\n' > /etc/postgresql-common/createcluster.d/00-no-main-cluster.conf   # binaries only
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends postgresql-16
```

Packages added: postgresql-16 16.15-0ubuntu0.24.04.1, postgresql-client-16 16.15-0ubuntu0.24.04.1, libpq5
16.15-0ubuntu0.24.04.1, postgresql-common 257build1.1, postgresql-client-common 257build1.1, libllvm17t64
1:17.0.6-9ubuntu1, libxslt1.1 1.1.39-0exp1ubuntu0.24.04.3, libjson-perl 4.10000-1, ssl-cert 1.1.2ubuntu1.
postgresql-common also created the `postgres` OS user (uid 103). `tests/pg_fixture.py` runs initdb as that user and
expects `CRUCIBLE_PG_BIN=/usr/lib/postgresql/16/bin`. No cluster exists under /var/lib/postgresql, and no server runs.
The systemd unit symlink that the package created does nothing in this container.

Already present, nothing installed: ffmpeg/ffprobe 7:6.1.1-3ubuntu5 (the flite filter is available via libflite1
2.2-6build3) and sox 14.4.2.

## 3. Model weights (HF_HOME=/workspace/.hf_home, 7.3 GB)

Script: `scripts/fetch_models.py <crucible/src> models-manifest.json`, run with `env -u HF_TOKEN`,
`HF_HUB_DISABLE_IMPLICIT_TOKEN=1` and `token=False`. **No token was used.** No model was gated.

* Encoder revisions and file lists come from `semantic/encoders/models.py` `SPECS`, identical to its `fetch()`.
* Language-model revisions come from `semantic/data/routing.json` (`report.results[*].model.revision`). For these,
  only top-level `*.json`, `*.safetensors`, `*.txt` and `LICENSE`/`README` files were fetched. onnx exports,
  `runs/` and `training_args.bin` were skipped.

Each model was downloaded at its commit hash only, so no `refs/main` exists. `crucible.semantic.service.local_revision()`
therefore resolves to the single pinned snapshot; this was checked for all 4 LMs. Every LFS file was re-hashed and
compared with the Hub's LFS SHA-256. Offline load was checked: SmolLM2-135M generated text on CPU, and
`encoders.models.load("text")` loaded 22,713,216 params on CPU. Per-file details are in `models-manifest.json`.

| role | repo | revision | size | LFS files | verification |
|---|---|---|---|---|---|
| encoder:text | sentence-transformers/all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | 91.6 MB | model.safetensors | ok (1/1 LFS SHA-256 match) |
| encoder:image | openai/clip-vit-base-patch32 | `37000f5cdccec47a3f6f83142bff131370757470` | 608.8 MB | model.safetensors | ok (1/1 LFS SHA-256 match) |
| encoder:audio | MIT/ast-finetuned-audioset-10-10-0.4593 | `f826b80d28226b62986cc218e5cec390b1096902` | 346.4 MB | model.safetensors | ok (1/1 LFS SHA-256 match) |
| encoder:speech | openai/whisper-tiny | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | 155.4 MB | model.safetensors | ok (1/1 LFS SHA-256 match) |
| language_model | HuggingFaceTB/SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | 272.5 MB | model.safetensors | ok (1/1 LFS SHA-256 match) |
| language_model | HuggingFaceTB/SmolLM2-360M-Instruct | `a10cc1512eabd3dde888204e902eca88bddb4951` | 727.1 MB | model.safetensors | ok (1/1 LFS SHA-256 match) |
| language_model | Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | 1519.2 MB | model.safetensors, tokenizer.json | ok (2/2 LFS SHA-256 match) |
| language_model | Qwen/Qwen3-1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | 4079.4 MB | model-00001-of-00002.safetensors, model-00002-of-00002.safetensors, tokenizer.json | ok (3/3 LFS SHA-256 match) |

Not fetched:
* `Qwen/Qwen3-4B` appears only as an example backend string in `actors/llm_minds.py` and has no pinned revision.
* `agents/llm.py` loads LMs without a revision. It uses the same cache, and Qwen3-1.7B is its default.
* The lost machine's HF cache was 136 GB according to ARTIFACTS.json. Only the pinned models above are referenced by
  the code.

## 4. Calibration datasets (CRUCIBLE_DATA=/workspace/data/crucible, 1.5 GB)

Script: `scripts/acquire_datasets.py <crucible/src> datasets-report.json 3`. It calls the project's own
`crucible.calibration.datasets.acquire(name)`, which downloads, refuses any file whose SHA-256 differs, extracts and
validates the schema. It then re-runs `verify(name)` and `validate_schema(name)`. Full results: `datasets-report.json`.

| dataset | source (pinned) | on disk | checksum status |
|---|---|---|---|
| kuairand_pure | Zenodo record 10439422, KuaiRand-Pure.tar.gz (47,432,272 B) | 240 MB | archive SHA-256 ok. All 7 recorded extracted files ok, including LICENSE, the 3 logs and the features. Schema and row counts ok |
| mind_small | HF mirror `huyva/MIND-small` @ `d771a25043d6352e49e76ca1fe3075c9ac6862bb` | 200 MB | all 4 TSVs (train/dev behaviors and news) SHA-256 ok. Rows 156,965 / 73,152 / 51,282 / 42,416 ok. Licence caveat as in DATASETS.md (B-1 / D-28) |
| criteo_uplift_v2.1 | HF `criteo/criteo-uplift` @ `2424920019e49d52d72c13ac1143ec5d53af276b` (311,422,618 B csv.gz) | 991 MB | csv.gz SHA-256 ok. All 5 converted arrays (features, treatment, conversion, visit, exposure .npy) SHA-256 ok, so the conversion is bit-identical. Validation ok |
| online_retail_ii | UCI archive 502 `online+retail+ii.zip` (45,622,418 B) | 49 MB | zip SHA-256 ok. Extracted table content digest ok: it is salt-independent and equals the manifest's `4e164746…`. Schema ok (1,067,371 rows). **New pseudonym key** (see below) |
| gharchive_2024-10-07_96h | data.gharchive.org hourly dumps 2024-10-07-0 … 2024-10-10-23 | 6 MB (3 hours) | **partial**: hours 0, 1, 2 acquired. For each, the raw SHA-256 equals the manifest, the salt-independent extract digest equals the manifest, and the event count equals the manifest (175,507 / 192,853 / 171,032). **93 hours not acquired** |

### Pseudonym keys (NEW, not the originals)

Re-deriving `online_retail_ii` and the GH Archive hours created **new** 32-byte salts (mode 0600) in
`CRUCIBLE_KEYS=/root/.crucible_keys`, outside the repository and the data root:
`online_retail_ii-bc159d3d9e4c.pseudonym_key` and `gharchive_2024-10-07_96h-7d4784314b7b.pseudonym_key`.

The original keys existed only on the lost machine. As a result:
* The pseudonym **values** (customer / actor / repository ids) differ from the original extraction.
* Equality structure, every column and the salt-independent content digests are identical, and verification passes.
* Any artifact that stored raw pseudonym values from the old key cannot be joined to the new tables.
* The keys have no durable copy. /workspace is not a persistent volume. Back them up privately if they need to
  survive. They must never be committed.

### GH Archive: why partial, and how to finish

The full window streams **9.8 GB** of raw dumps; each hour is downloaded, verified, reduced and deleted. The
compact tables are only about 160–400 MB on disk. The rest of this rebuild already downloaded about 9 GB: 7.3 GB of
weights, about 0.85 GB of datasets including 3 GH hours, plus wheels and Chromium. Streaming the remaining 9.6 GB
would exceed the ~15 GB download budget set for this task, so only 3 hours were done, to prove that the pipeline
reproduces the manifest exactly.

Extraction is single-threaded and took about 85 s per hour here. `acquire_hour` is idempotent and reuses verified
hours, so finishing it is one resumable command:

```bash
. /workspace/crucible6-work/env.sh && cd /workspace/agentrs-wt-c5recovered/crucible
CRUCIBLE_ACQUIRE_WORKERS=8 PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 crun python -c \
  "from crucible.calibration import acquire; print(acquire('gharchive_2024-10-07_96h'))"
```

This uses the same new key and writes `acquisition.json` when all 96 hours are done. Until then, `verify()` reports
the dataset as missing, because the per-hour records live in `acquisition.json`.

## 5. Unavailable (and why)

* **Semantic capability benchmark data** (`$CRUCIBLE_DATA/semantic`, 84 MB on the lost machine, `local_only` in
  ARTIFACTS.json). Not regenerated: nothing in `crucible.calibration.acquire` produces it, and it is not a public
  download. It was computed locally:
  * `semantic/capbench/sets_*.json` are evaluation sets generated deterministically by
    `crucible.semantic.capbench.run.load_sets` from code. They are rebuilt automatically on first use.
  * `semantic/capbench/sp32b.json` is the SP-3.2b benchmark report. Rebuilding it means re-running
    `python -m crucible.semantic.capbench` over the 4 LMs, which was GPU work and was not attempted. The committed
    routing decision `semantic/data/routing.json` remains the source `routing.route()` uses.
  * `semantic/space/<version>/mind_prior.npz` is built by `crucible.semantic.space.prior.build` from MIND-small plus an
    LM. MIND-small is now available, but this was not run.
* **Original pseudonym keys** for online_retail_ii and GH Archive: lost. New keys were generated (section 4).
* **GH Archive hours 3–95**: not acquired (download budget). See the command above.
* Out of scope, mentioned because ARTIFACTS.json lists it as `local_only`: the sealed evaluation store `/root/.crucible`
  (salt, registry, ow-final tasks) is not public and was not recreated.

## 6. Smoke tests

```bash
cd /workspace/agentrs-wt-c5recovered/crucible
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  taskset -c 24-111 /workspace/venvs/crucible/bin/python -c "import crucible, transformers, jax; print(jax.devices())"
# -> [CpuDevice(id=0)]
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 ... taskset -c 24-111 python -m pytest -q -p no:cacheprovider --collect-only tests | tail -3
# -> 3108 tests collected in 43.30s   (no collection errors; full log: scripts/pytest-collect-only.log)
```

`PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` were used so that nothing was written into the shared worktree.
Without `JAX_PLATFORMS=cpu`, jax prints a harmless "CUDA-enabled jaxlib is not installed" notice. Only collection was
run, not the tests themselves.

## 7. Disk used

| path | size |
|---|---|
| /workspace/venvs/crucible | 1.8 GB |
| /workspace/venvs/.python (CPython 3.12.16) | 97 MB |
| /workspace/venvs/ms-playwright | 523 MB |
| /workspace/venvs/.uv-cache (can be deleted; the venv files are hardlinked) | 47 MB |
| /workspace/.hf_home | 7.3 GB |
| /workspace/data/crucible | 1.5 GB |
| /usr/lib/postgresql/16 + libs | ~0.15 GB |
| **total** | **~11.4 GB** |

Free space on / went from 48 GB to 31 GB during the rebuild. Other processes on the machine account for the
difference beyond the ~11.4 GB above.

## 8. Files in /workspace/crucible6-work

`env.sh` · `REPRODUCIBILITY_ENV.md` (this file) · `requirements-crucible.in` (inputs) ·
`requirements-crucible-venv.txt` (freeze) · `models-manifest.json` (per-file sizes and hashes) ·
`datasets-report.json` (verify/schema results) · `scripts/fetch_models.py` · `scripts/acquire_datasets.py` ·
`scripts/pytest-collect-only.log`
