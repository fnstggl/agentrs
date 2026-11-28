#!/bin/bash
# final CB test run (CPU): CB's own tests + targeted regression of what agent.py / policy.py / candidates.py touch
cd /workspace/camlive
OMP_NUM_THREADS=4 nice -n 10 .venv/bin/python -m pytest \
  cam_live/tests/predict/test_cb_prior.py cam_live/tests/integration/test_cb_loop.py \
  cam_live/tests/integration/test_int2_planning.py cam_live/tests/integration/test_operator_requests.py \
  cam_live/tests/predict/test_policy.py cam_live/tests/predict/test_candidates.py cam_live/tests/predict/test_proposer.py \
  cam_live/tests/predict/test_selection_agent.py cam_live/tests/predict/test_selection_value.py \
  cam_live/tests/predict/test_decision.py cam_live/tests/predict/test_imp_agent.py \
  cam_live/tests/integration/test_st_hotfix.py cam_live/tests/integration/test_st_strategy.py \
  cam_live/tests/integration/test_st_determinism.py cam_live/tests/integration/test_st_iv.py \
  cam_live/tests/integration/test_int2_prompts.py cam_live/tests/integration/test_agent_runtime.py \
  cam_live/tests/integration/test_agent_recovery.py cam_live/tests/integration/test_int3a_prompt.py \
  cam_live/tests/integration/test_int3a_bootstrap_inputs.py cam_live/tests/integration/test_int2_selection.py \
  cam_live/tests/integration/test_int2_wiring.py \
  -q --rootdir=cam_live -p no:cacheprovider --junitxml=cam_live/docs/evidence/test_results/CB_fix.xml
