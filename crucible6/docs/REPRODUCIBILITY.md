# Crucible 6.0 reproducibility

## Environment (provisioned 2026-12-06; full record: docs/env/REPRODUCIBILITY_ENV.md)
* Dedicated venv `/workspace/venvs/crucible` (standalone CPython 3.12.16; never /venv/main or CAM venvs):
  `. crucible6/docs/env/env.sh` sets PATH/VIRTUAL_ENV/HF_HOME/thread caps for the current shell; pinned packages in
  `docs/env/requirements-crucible-venv.txt` (131 packages; torch 2.14.1+cpu, jax 0.12.1 CPU, flax 0.12.12,
  transformers 5.23.0, numpy 2.5.4). Provisioning scripts: `docs/env/provision-scripts/`.
* Models (Crucible 5 semantic layer, not used by Crucible 6 Track A): 8 pinned HF models, hashes in
  `docs/env/models-manifest.json`. Datasets (Crucible 5 calibration): `docs/env/datasets-report.json` - kuairand,
  MIND-small, Criteo uplift, online_retail_ii verified; GH Archive window partial (3 of 96 h; ~9.6 GB remaining,
  deferred for disk); the semantic benchmark data is unrecoverable (generated on the lost machine). Pseudonym keys
  are NEW (`/root/.crucible_keys`, not in git, not persistent): pseudonym values differ from the lost originals.
* CPU only: `CUDA_VISIBLE_DEVICES=""`, every job under `taskset -c 24-111`, thread caps (OMP/MKL/XLA) per job.
* JAX CPU; x64 enabled inside `crucible6.jaxb` only.

## Running
```bash
cd crucible6 && PYTHONPATH=src python -m pytest -q tests
```

## Experiments
Every experiment is registered in `EXPERIMENT_REGISTRY.json` before it runs; raw outputs go to durable storage with
checksums and a committed manifest (never only /tmp). Large checkpoints are not pushed to GitHub.

## Durable evidence archives
Raw outputs too large for git are published as GitHub pre-release assets with checksums (container storage is not
persistent):

| Archive | Release | sha256 | Contents |
|---|---|---|---|
| `c6-m1-acceptance-raw-b30608a42.tar.zst` (12.2 MB) | `c6-m1-evidence-20261206` (target c6/n d76f7407f) | `9890590f3dbe0d3923f1fd4fbe98bc4123cf0bb0a05a86367385dc3320447fc7` | raw outputs of E1, E2, E6, E10, E12 (PROCEDURES.md v1) with per-run SHA256SUMS |
| `l1c-raw-20261206.tar.zst` (60.2 MB) | `c6-l1c-evidence-20261206` (target feat f517d80e8) | `dc1e8925c6d965d582e6bf7c599d857b52e14768904e0918b6df57966e4b8aa7` | L1-C training runs (run-A seeds 0,2,4; run-B seeds 1,3: checkpoints, curves, logs, SHA256SUMS) and sealed-set scoring output; no salt, no sealed seeds |
| `c6-m3-curriculum-feas-raw-20261207.tar.zst` (149.6 MB) | `c6-m3-curriculum-evidence-20261207` (target c6/el5 efa39bdd6) | `263fcbe0618546da837d6a8486ef53375a0bec740444f221c4bf56e76dab103b` | M3 curriculum feasibility pilot (L0 -> L1i, no-channel, seeds 0/1): checkpoints, curves, logs, SHA256SUMS, validation evaluations; download re-verified by the lead (sha256, 67 entries) |
| `c6-m3-l1ir-feas-raw-20261207.tar.zst` (134.2 MB) | `c6-m3-l1ir-feas-evidence-20261207` (target c6/el5 f35c0c82a) | `e5d83eea5cd3b0f210ec30f37f8002d49d40bf0ccceec5200d4c78e2c6cae545` | M3 G4 L1i-r no-channel feasibility pilot (seeds 0/1; D6-52/D6-53): checkpoints, curves, logs, SHA256SUMS, validation evaluations; download re-verified by the lead (sha256, 40 entries) |
| `c6-m3-step0-raw-20261207.tar.zst` (54.9 MB) | `c6-m3-step0-evidence-20261207` (target c6/el5 14e1d1ac7) | `d555262f8f63eed0e61582b61810ed3298fea8cba9fc8b84cc6f67b3fb7b8238` | M3 Step 0 data-parallel trainer check (F2 L0 256-world pool, no-channel seed 1, 4 devices; D6-53/D6-54): checkpoints, curve, logs, SHA256SUMS; download re-verified by the lead (sha256, 18 entries) |
| `c6-m3-l1ir-countbonus-raw-20261207.tar.zst` (136.0 MB) | `c6-m3-l1ir-countbonus-evidence-20261207` (target c6/el5 2843180ce) | `432890030fe9a1fe8cdeaeaa92cf357b5ec1ca1bfa3bbe1fa5d2ad34a4944ef7` | M3 Step 1 L1i-r no-channel arm with the frozen episodic SimHash count bonus (seeds 0/1, 2,500 updates, 4-device DP; D6-55/D6-56): checkpoints, curves, logs, SHA256SUMS, validation evaluations, lifetime/intake check, Track D split; download re-verified by the lead (sha256, 43 entries) |
| `c6-m3-bc-diagnostic-raw-20261207.tar.zst` (5.6 MB) | `c6-m3-bc-diagnostic-evidence-20261207` (target c6/el5 16a41fcc7) | `2f90554e6525c23d4efb4274b2f63471e85a78964887fe0cdfde5fc81c9aaf01` | M3 (B)(i) behaviour-cloning capacity diagnostic, DIAGNOSTIC NOT TRACK A EVIDENCE (D6-60/D6-63): clone weights, curves, logs, evaluations, teacher/check JSONs, data manifests, SHA256SUMS; teacher arrays excluded (regenerable, sha256 in manifests); download re-verified by the lead (sha256, 53 entries) |
| `c6-n-E9v4-dev-raw-20261207.tar.zst` (28.9 MB) | `c6-n-e9v4-dev-evidence-20261207` (target c6/n9 b78659299) | `ba0dcad87224ce533def729b4fc98c44bf7abc23945ba4d744d7bdeb571cb8b0` | WS-N development data, not evidence (D6-55): E9/v4 development pilots 1-5 and option C (full pipeline, block 9,300,000; SHA256SUMS 0ae52ed5...), E9/v4 quick runs, E9/v3 and E9/v1-v2 development pilots, the M9 natural diagnostic (c6sci2, c6sci2-final), DEV-LPC harness data (blocks 9,979,000 and 9,400,000) with analysis scripts, C6-SCI-3 simulation outputs; download re-verified (sha256, 2029 entries). Run logs, results, designs and analysis summaries also in git: `evidence/raw/c6-n-E9v4-dev-summary-20261207.tar.zst` (sha256 `6cdcadf63fa6668c3ac0c566ad56163e65894709591fc3e664ffc6e54c3ba4b7`) |
| `c6-l1v-dev-raw-20261207.tar.zst` (25.4 MB) | `c6-l1v-dev-evidence-20261207` (target c6/el6 57b952113) | `0a3a367741fda9315f7017871632e6183a9a5225a7cafec46158dd94588b9d40` | DEVELOPMENT DATA, not evidence (D6-68): L1-V proposal pilots (l1v-pilots: viability / survival continuations) and Phase A (l1v-phaseA: priced_intake x entropy 0.01 / 0.02 / 0.05 x L1-C seeds 0 / 2, the observation-only forager evaluation); stage-2 weights, curves, evaluations, logs, per-run SHA256SUMS (each pilot.log gained its final `done` line after SHA256SUMS; `head -n -1` matches); download re-verified by EL (sha256, 72 entries) |
| `c6-l4-dev-raw-20261207.tar.zst` (19.0 MB) | `c6-l4-dev-evidence-20261207` (target c6/el7 5a395816b) | `80c59e7349d96c94d6ba4491e6392885a68cda9b1c2f7a8b95e9a98fb027cbad` | DEVELOPMENT DATA, not evidence: L4 development pilots (gate frozen at c6/el7 1a1cfc7ce, outcome PASS): level-0 L1-C sources s0/s2 -> level-1 target, PT-FT / SCRATCH / PERM-FT at 5.24M, zero-shot at levels 1-3; target weights, curves, evaluations, logs, per-run and top-level SHA256SUMS (written last); download re-verified by EL (sha256, 61 entries) |
| `c6-e12v2-raw-20261207.tar.zst` (4,020,523,493 bytes) as 3 parts: `.part00` (1,900,000,000 bytes, sha256 `6e260570ea47e1795ab6fc2147d082c3d7f9da0f253acc702da8e899deaf7920`), `.part01` (1,900,000,000 bytes, sha256 `c2f069309a2006a66d39bbb30917d1b82b9b4315821dc89063161fd37326ece9`), `.part02` (220,523,493 bytes, sha256 `b96722a6ba4947445b78d1ad91f1a138afea24e5234133e5c2e309a211671f2e`); reassemble with `cat part00 part01 part02` | `c6-e12v2-evidence-20261207` (target feat f62485b04, the E12/v2 registration commit) | `856b1ff40058525a820adc55eca403a4a4f198f0b22c8ac89d6110df2b11ee9b` (reassembled archive) | E12/v2 evidence run (D6-65): the whole raw directory `acceptance/E12/20261207T165952Z-f62485b04` (12 units: reference, interrupted and C6 directories, controls, logs, plan.json, runs/c6/controls JSONL, result.json, SHA256SUMS sha256 `e6864733acfd9dc33c0a3f1ba49520b73efcf274ad1af202e5acff3b256e88fb`, 1,092 files); record `evidence/E12v2.json`; 1,184 tar entries; download re-verified by EL (every part and the reassembled sha256, entry count) |
