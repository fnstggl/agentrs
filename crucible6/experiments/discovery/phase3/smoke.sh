#!/bin/bash
# Phase 3 SMOKE run of the whole order of operations (draft 6.7) at smoke scale, against a STAND-IN sealed root under
# the smoke directory (never the real sealed root). Experiment id c6-phase3-smoke, seeds 950/951 (primary) and
# 960/961 (confirmation, through a smoke-only forced plan), grid 1e3 / 3e3, 4 world slots, 4-world blocks, types
# intake and thermal, CAM-baseline 6.0 unchanged. Run from crucible6/ under the lane's taskset:
#     taskset -c <lane> bash experiments/discovery/phase3/smoke.sh <smoke dir>
set -euo pipefail
ROOT=${1:?smoke directory}
SR="$ROOT/sealed-standin"
REPO="$ROOT/manifest-repo"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_DYNAMIC=FALSE PYTHONPATH=src
PY=${PY:-/workspace/venvs/crucible/bin/python}
D="$PY experiments/discovery/phase3/phase3_driver.py --smoke --root $ROOT --sealed-root $SR"
S="$PY experiments/discovery/phase3/p3_seal.py --smoke --sealed-root $SR --experiment-id c6-phase3-smoke --runs-root $ROOT"
SCAN="--scan-root /workspace/crucible6-runs"
step() { echo "[$(date -u +%H:%M:%SZ)] == $*"; }
mkdir -p "$ROOT"
step "1 init-salts";                $S init-salts
step "2 build-train-pool";          $S build-train-pool --n 10 $SCAN
step "3 familiar + start-moved";    $D pools
for arm in ppo ppo_icm wm_dreamer cam; do for s in 950 951; do
  step "4 train $arm $s";           $D train --arm $arm --seed $s --role primary
done; done
step "5 checkpoint manifest, committed"
mkdir -p "$REPO"; git -C "$REPO" init -q 2>/dev/null || true
git -C "$REPO" config user.email smoke@example.invalid; git -C "$REPO" config user.name smoke
$D sums --role primary --out "$REPO/checkpoints-primary.json" > /dev/null
git -C "$REPO" add checkpoints-primary.json checkpoints-primary.SHA256SUMS; git -C "$REPO" commit -qm "primary checkpoint manifest"
step "6 mint eval";                 $S mint --role eval --manifest "$REPO/checkpoints-primary.json" --repo "$REPO" --n 4 --types intake,thermal $SCAN
step "6b training is now refused"
OUT=$($D train --arm ppo --seed 950 --role primary --resume 2>&1 || true)
if grep -q "eval mint receipt exists" <<<"$OUT"; then echo "refused (as required)"; else echo "NOT REFUSED"; exit 1; fi
step "7 verify eval";               $S verify --role eval > "$ROOT/verify-eval.json"
for arm in ppo ppo_icm wm_dreamer cam; do
  step "8 evaluate $arm";           $D evaluate --arm $arm --role primary > /dev/null
done
for arm in random frozen ppo ppo_icm wm_dreamer cam; do
  step "9 score $arm";              $D score --arm $arm --role primary > /dev/null
done
step "10 contrast";                 $D contrast > /dev/null
step "11 confirm-plan (natural)";   $D confirm-plan > /dev/null
step "11b confirm-plan (forced, smoke only; with a control, D6-111 R7)"; $D confirm-plan --force ppo:intake:1000,random:intake:0 > /dev/null
for s in 960 961; do
  step "12 train ppo $s (confirm)"; $D train --arm ppo --seed $s --role confirm
done
$D sums --role confirm --out "$REPO/checkpoints-confirm.json" > /dev/null
git -C "$REPO" add checkpoints-confirm.json checkpoints-confirm.SHA256SUMS; git -C "$REPO" commit -qm "confirm checkpoint manifest"
step "13 mint confirm";             $S mint --role confirm --manifest "$REPO/checkpoints-confirm.json" --repo "$REPO" --n 4 --types intake,thermal $SCAN
step "14 score ppo (confirm)";      $D score --arm ppo --role confirm > /dev/null
step "14b score random (confirm, g0, no training)"; $D score --arm random --role confirm > /dev/null
step "15 status";                   $D status
step "done"
