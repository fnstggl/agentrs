#!/bin/bash
# affected tests, run only while none of this workstream's processes holds the GPU lock
L=$(readlink -f /workspace/agentrs/runs/cam_unified/gpu_heavy.lock); INO=$(stat -c %i $L)
mine() { h=$(grep ":$INO " /proc/locks | grep -v -- "->" | awk '{print $5}'); [ -n "$h" ] && ps -o args= -p $h | grep -qE "thinking_arm|competence run|bb_offline"; }
while mine; do sleep 5; done
cd /workspace/camlive/cam_live
OMP_NUM_THREADS=4 nice -n 10 /workspace/camlive/.venv/bin/python -m pytest tests/integration/test_bb_pairing.py tests/integration/test_cb_loop.py tests/predict/test_cb_prior.py tests/eval/test_openended.py tests/integration/test_int3b_validation.py tests/integration/test_int2_grounding.py tests/harness/skills/test_sg_skills.py tests/integration/test_int2_planning.py tests/integration/test_st_hotfix.py tests/integration/test_int2_prompts.py -q -p no:cacheprovider --junitxml=docs/evidence/test_results/BB_fix.xml 2>&1 | tail -15
