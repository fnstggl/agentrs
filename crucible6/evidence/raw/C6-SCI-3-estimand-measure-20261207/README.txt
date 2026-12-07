DEVELOPMENT DATA - not evidence (WS-N, 2026-12-07; C6-SCI-3 successor proposal, D6-61 / D6-62).

measure.py   the small real-bank measurement behind the N19.6 estimand proposal: one M4-thermal law (development seed
             9,150,000; layouts 9,151,000 + j at T 128 and 9,152,000 + j at T 512; no agents), the reviewer's 7
             claim shapes plus one rare shape (no cases), per layout the valid cases n and hits k over t0 in
             [0, T - h], split at t0 = 32; then a crude resampled-bank check of a layout-unit case-level ratio test.
             The crude check is NOT validation (truth from the same small pool; overlapping banks).
measure.json per-layout [n(t0<32), k(t0<32), n(t0>=32), k(t0>=32)] per claim, keyed by T.

Run (from crucible6/, about 2 CPU-minutes):
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH=src taskset -c 48-55 \
      /workspace/venvs/crucible/bin/python evidence/raw/C6-SCI-3-estimand-measure-20261207/measure.py out.json
Main finding: the case-level rate depends strongly on the regime window (e.g. TRUE -> heat(t+1) <= 1: 0.313 at
T 128, 0.146 at T 512, 0.547 for t0 < 32), hence N19.6's declared regime W = (T, B).
