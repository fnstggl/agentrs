"""CAM Numerical: numerical experiential learning workstream (branch feat/cam-numerical).

Reuses CAM Reuse's experience contract, environments and Ornith embedding cache in place (cam_reuse/src and
cam_live/{src,scripts} are put on sys.path, never copied) and assembles its learners from pinned upstream
implementations installed into isolated environments under $CAM_NUM_HOME/venvs. See cam_numerical/CAM_NUMERICAL.md."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # <repo>/cam_numerical
REPO = ROOT.parent
for _p in (REPO / "cam_reuse" / "src", REPO / "cam_live" / "src", REPO / "cam_live" / "scripts"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

# All state of this workstream (venvs, upstream clones, data, experiments) lives here, never in CAM Reuse's home.
HOME = Path(os.environ.get("CAM_NUM_HOME", "/workspace/cam-num"))
