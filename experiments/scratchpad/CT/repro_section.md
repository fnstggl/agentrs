## 7. Reproduce

```
# (a), (b): CPU, debug scale (the hook test needs CT-1 applied, else it is skipped with the CR's name)
.venv/bin/python -m pytest cam_live/tests/predict/test_ct_history_cpc.py -q --rootdir=cam_live
# (c): full size, each run takes the shared GPU lock itself; stores are read-only copies
S=<copies of runs/cam_live/live/discord-100-planning-20261128T{104208Z,144554Z}/learner/experience.sqlite>
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --source $S104 --arms base,ct --out h1.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --chain --source $S104,$S144 --arms ct --save-weights W --out h2.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --chain --stop-after-heldout --source $S104,$S144 --arms ct_cut3 --out h3.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_replay.py --real --load-weights W/ct.pt --source <unseen stores> --out eval.json
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_summarize.py h1.json h2.json ...     # tables + older-only split
# staging run (CT on, CT-1 applied in a copy of the tree)
PYTHONPATH=<copy>/cam_live/src .venv/bin/python -m cam_live.eval.competence run --arm Bp --plan PLAN:staging \
    --plan-decisions 20 --root R --out R/Bp_ct.json --set history_cpc.enabled=true
.venv/bin/python -I cam_live/docs/evidence/CT/scripts/ct_staging.py R/.../learner/experience.sqlite --out stg.json
```

