"""CAM Reuse: a repository-first continual-learning architecture for CAM (branch feat/cam-reuse).

Shares CAM Live's infrastructure (``cam_live`` package, its environments, contracts and backbone code) and assembles
its learners from pinned upstream implementations (``cam_reuse/third_party``). See ``cam_reuse/CAM_REUSE.md``."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # <repo>/cam_reuse
REPO = ROOT.parent                                  # <repo>
CAM_LIVE_SRC = REPO / "cam_live" / "src"
CAM_LIVE_SCRIPTS = REPO / "cam_live" / "scripts"
THIRD_PARTY = ROOT / "third_party"

for _p in (CAM_LIVE_SRC, CAM_LIVE_SCRIPTS):        # shared infrastructure, imported in place (never copied)
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

# Where this architecture keeps its own state (never CAM Live's): override with CAM_REUSE_HOME.
HOME = Path(os.environ.get("CAM_REUSE_HOME", "/workspace/cam-reuse"))
