#!/bin/bash
# experiments/swm3/clb/setup_vm.sh -- runs INSIDE the Colima VM (scripts/vm/run.sh -- bash experiments/swm3/clb/setup_vm.sh).
# Continual Learning Bench (github.com/pgasawa/continual-learning-bench, Apache-2.0) at the vetted commit, on the
# VM's own disk ($HOME/swm/clb), with its own Python 3.13 environment. Nothing of it lives in the mounted repository.
# Files this script ADDS to that copy (no file of the benchmark is changed):
#   src/systems/swm_cl/__init__.py, plain_cl/__init__.py  register our adapter (swm2.clb.system): "swm_cl" (stores +
#                                                          learner) and "plain_cl" (the same executor, no memory)
#   src/tasks/database_exploration/variants/dev_holdout.json, schedules/dev_holdout.json
#   data/database_exploration/questions_dev.json           questions 21..30 of questions.json: NOT in the default
#                                                          schedule (which takes the first 20 + the 20 post-drift ones)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COMMIT=5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26
BASE="$HOME/swm/clb"; REPO="$BASE/repo"; VENV="$BASE/venv"
mkdir -p "$BASE"
if [ ! -d "$REPO/.git" ]; then
    git clone --quiet --depth 1 https://github.com/pgasawa/continual-learning-bench "$REPO"
fi
cd "$REPO"
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { git fetch --quiet --depth 1 origin "$COMMIT" && git checkout --quiet "$COMMIT"; }
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "setup_vm: not at the vetted commit" >&2; exit 3; }
rm -rf "$REPO/final_results"                       # 250 MB of published traces; not needed, the VM disk is small
export UV_PROJECT_ENVIRONMENT="$VENV" HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
unset HF_TOKEN || true
[ -x "$VENV/bin/python" ] || uv sync --quiet --no-dev --python 3.13
mkdir -p src/systems/swm_cl
cp "$HERE/shim_system.py" src/systems/swm_cl/__init__.py
mkdir -p src/systems/swm_cl_nb
cp "$HERE/shim_system_nb.py" src/systems/swm_cl_nb/__init__.py
mkdir -p src/systems/plain_cl
cp "$HERE/shim_plain.py" src/systems/plain_cl/__init__.py
uv pip install --quiet --python "$VENV/bin/python" "anthropic==0.83.0"    # the version of the track's own venv
cp "$HERE/dev_holdout.variant.json" src/tasks/database_exploration/variants/dev_holdout.json
cp "$HERE/dev_holdout.schedule.json" src/tasks/database_exploration/schedules/dev_holdout.json
"$VENV/bin/python" -I - <<'PY'
import json
q = json.load(open("data/database_exploration/questions.json"))
assert len(q) == 30
json.dump(q[20:30], open("data/database_exploration/questions_dev.json", "w"), indent=1)
PY
# sales_prediction: the task's small host-side dependencies (its Docker image is pulled separately: `docker pull`),
# and a development schedule derived from the default one ON THE VM (2 stages x 2 instances, id "dev_gen": no frozen
# (3 per stage since round 4) corpus exists for that id, so the task GENERATES a world from --task.seed instead of loading the benchmark's).
uv pip install --quiet --python "$VENV/bin/python" "mini-swe-agent==2.2.4" numpy pyyaml jinja2
"$VENV/bin/python" -I - <<'PY'
import json
d = json.load(open("src/tasks/sales_prediction/schedules/default.json"))
d.update(id="dev_gen", display_name="Development (generated world, 6 instances)", tags=["dev"])
d["stages"] = d["stages"][:2]
for s in d["stages"]:
    s["schedule"]["num_instances"] = 3
d["run_defaults"].update(runs=1, max_workers=1)
try:   # the frozen default corpus was built with options the current generator no longer takes: keep the known ones
    import dataclasses
    from src.tasks.sales_prediction.dgp import HierarchicalPanelConfig as H
    known = {f.name for f in dataclasses.fields(H)}
    cfg = d["run_defaults"].get("hierarchical_panel_config") or {}
    d["run_defaults"]["hierarchical_panel_config"] = {k: v for k, v in cfg.items() if k in known}
except Exception as e:
    print("dev_gen: generator options not filtered:", e)
json.dump(d, open("src/tasks/sales_prediction/schedules/dev_gen.json", "w"), indent=1)
PY
# blind_spectrum_monitoring: a smoke-test schedule derived from the default one ON THE VM: no frozen corpus (the
# scans are drawn from other seeds), 2 scans per stage. The channel layout of the variants is the benchmark's own.
"$VENV/bin/python" -I - <<'PY'
import json
d = json.load(open("src/tasks/blind_spectrum_monitoring/schedules/default.json"))
d.update(id="dev_gen", display_name="Smoke test (seed-driven scans, 6 instances)", tags=["dev"])
for i, s in enumerate(d["stages"]):
    s["schedule"].pop("corpus_id", None)
    s["schedule"].update(num_instances=2, seed=9100 + i)
d["run_defaults"].update(runs=1, max_workers=1)
json.dump(d, open("src/tasks/blind_spectrum_monitoring/schedules/dev_gen.json", "w"), indent=1)
PY
if [ ! -f data/database_exploration/products.db ] || [ ! -f data/database_exploration/products_drifted.db ]; then
    "$VENV/bin/python" -m src.cli setup database_exploration
fi
ls -la data/database_exploration/
df -h "$HOME" | tail -1
echo "setup_vm: ok"
