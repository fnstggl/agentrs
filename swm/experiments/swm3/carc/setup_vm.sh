#!/bin/bash
# experiments/swm3/carc/setup_vm.sh -- runs INSIDE the Colima VM (scripts/vm/run.sh -- bash experiments/swm3/carc/setup_vm.sh).
# Continual-ARC (github.com/unifyai/continual-arc, Apache-2.0, arXiv 2611.14505) at the vetted commit, on the VM's own
# disk ($HOME/swm/carc), with its own Python 3.13 environment. Blobless + sparse: the 2.6 GB of published run records
# (runs/), data/instances, experiments/ and the paper's figures are never downloaded. No file of the benchmark is
# changed; nothing of it lives in the mounted repository. The benchmark package itself has no dependencies.
set -euo pipefail
COMMIT=1abf1eb29e4d14b0dd09963b1c9161d3018d1ee6
BASE="$HOME/swm/carc"; REPO="$BASE/repo"; VENV="$BASE/venv"
mkdir -p "$BASE"
if [ ! -d "$REPO/.git" ]; then
    git clone --quiet --filter=blob:none --no-checkout https://github.com/unifyai/continual-arc "$REPO"
    git -C "$REPO" sparse-checkout init --no-cone
    git -C "$REPO" sparse-checkout set '/*' '!/runs/' '!/data/instances/' '!/experiments/' '!/paper/' '!/training/' '!/assets/'
fi
cd "$REPO"
[ -f pyproject.toml ] && [ "$(git rev-parse HEAD 2>/dev/null)" = "$COMMIT" ] || git checkout --quiet "$COMMIT"
[ "$(git rev-parse HEAD)" = "$COMMIT" ] || { echo "setup_vm: not at the vetted commit" >&2; exit 3; }
[ -x "$VENV/bin/python" ] || uv venv --quiet --python 3.13 "$VENV"
uv pip install --quiet --python "$VENV/bin/python" --no-deps -e "$REPO"
uv pip install --quiet --python "$VENV/bin/python" anthropic==0.83.0   # the proposer client (swm2.llm_anthropic)
export CONTINUAL_ARC_DATA="$BASE/data"
"$VENV/bin/continual-arc" data fetch --datasets arc2
du -sh "$REPO" "$BASE/data" "$VENV"; df -h "$HOME" | tail -1
echo "setup_vm: ok"
