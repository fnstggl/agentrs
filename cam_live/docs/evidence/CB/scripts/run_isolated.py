"""Run ``python -m cam_live.eval.competence`` from a given code snapshot under ``python -I`` (isolated: no
PYTHONPATH, no user site, no script directory on sys.path) - for the Nanbeige experiment venv, where only the
snapshot's own code and the reviewed model code of the pinned local model snapshot run.
usage: python -I run_isolated.py SNAPSHOT_SRC competence-args..."""
import sys
sys.path.insert(0, sys.argv[1])
from cam_live.eval import competence  # noqa: E402
sys.exit(competence.main(sys.argv[2:]))
