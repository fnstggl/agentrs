"""cam_live.runtime.defaults — what the stack uses when nothing else is given: the configuration file and the Python
interpreter (OD, directive 2026-11-29d: Ornith-1.5-9B is the default backbone).

* Configuration: ``configs/cam_live.yaml`` (``CamLiveConfig.load()``, ``runtime/cli.py:_cfg``); the doctor and the
  preflight fall back to it as well (:func:`default_config`). The Qwen3-4B default before 2026-11-29d is
  ``configs/qwen3_4b.yaml``.
* Interpreter: the supervisor starts every service with the interpreter it runs under (``sys.executable``), so the
  launcher's choice is the whole stack's. A ``qwen3_5`` backbone (Ornith-1.5-9B) needs the flash-linear-attention
  kernels (module ``fla``), on this machine only in ``<repo>/.venv_ornith``; every other backbone runs in
  ``<repo>/.venv`` (docs/REPRODUCE.md 2.1). ``tools/launch_live.sh`` takes its default from :func:`python_for` unless
  ``CAM_LIVE_PYTHON`` is set; the doctor's ``backbone_kernels`` check (:func:`kernel_check`, also run by the
  preflight) reports whether the running interpreter has them, so launcher, doctor and preflight agree.

    python -m cam_live.runtime.defaults [--config FILE]     # the interpreter tools/launch_live.sh uses for FILE

Imports nothing heavy (no torch): the launcher runs it before it knows which interpreter to use.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from typing import Any, List, Optional, Sequence, Tuple

from ..config import PROJECT_ROOT, REPO_ROOT, CamLiveConfig

DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "cam_live.yaml")

#: the venv (relative to the repository root) each backbone loader runs in, and the modules it needs there
LOADER_VENV = {"causal_lm": ".venv", "qwen3_5": ".venv_ornith"}
LOADER_MODULES = {"qwen3_5": ("fla",)}
FALLBACK_VENV = ".venv"


def default_config() -> CamLiveConfig:
    """The default configuration file, else the built-in defaults (as ``runtime/cli.py:_cfg`` without ``--config``)."""
    return CamLiveConfig.load(DEFAULT_CONFIG) if os.path.exists(DEFAULT_CONFIG) else CamLiveConfig()


def backbone_loader(cfg: Any) -> str:
    """``"tiny"`` for the random CPU test model (``nn.backbone.build_backbone`` checks the name first), else the
    configured ``backbone.loader``."""
    bb = cfg.backbone
    if bb.name == "tiny":
        return "tiny"
    return getattr(bb, "loader", "causal_lm") or "causal_lm"


def venv_for(cfg: Any) -> str:
    return LOADER_VENV.get(backbone_loader(cfg), FALLBACK_VENV)


def python_for(cfg: Any, repo: str = REPO_ROOT) -> str:
    """The interpreter the stack runs under for ``cfg`` on this machine's layout."""
    return os.path.join(repo, venv_for(cfg), "bin", "python")


def have_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def missing_modules(cfg: Any) -> List[str]:
    return [m for m in LOADER_MODULES.get(backbone_loader(cfg), ()) if not have_module(m)]


def kernel_check(cfg: Any) -> Tuple[bool, str]:
    """(ok, detail): does the running interpreter have the modules the configured backbone's loader needs?"""
    loader = backbone_loader(cfg)
    need = LOADER_MODULES.get(loader, ())
    if not need:
        return True, f"backbone loader {loader}: no extra kernels needed (interpreter {sys.executable})"
    missing = missing_modules(cfg)
    if missing:
        return False, (f"{cfg.backbone.name} (loader {loader}) needs the module(s) {', '.join(missing)} "
                       f"(flash-linear-attention kernels), which this interpreter ({sys.executable}) does not have: "
                       f"run under {python_for(cfg)} (tools/launch_live.sh's default for this configuration; "
                       "CAM_LIVE_PYTHON overrides it)")
    return True, f"{', '.join(need)} present for loader {loader} (interpreter {sys.executable})"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cam_live.runtime.defaults",
                                 description="print the interpreter the stack runs under for a configuration")
    ap.add_argument("--config", default="", help="configuration file (default: configs/cam_live.yaml)")
    a = ap.parse_args(argv)
    cfg = CamLiveConfig.load(a.config) if a.config else default_config()
    print(python_for(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
