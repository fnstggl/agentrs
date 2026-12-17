"""Shared set-up of the swm3/transfer experiments (Linux container; no Colima VM).

Imports the ORIGINAL Continual-ARC driver (experiments/swm3/carc/run.py, unchanged) as a module and replaces only its
``make_llm`` by a guarded one: every Anthropic call holds a reservation of the session's single hard spend cap
(swm2.carc.budget.SessionBudget) and must be answered by the requested model. The learner code is not touched.

Environment (set here before anything reads it):
  CONTINUAL_ARC_DATA  pinned benchmark data (/home/user/carc/data)
  CARC_WORK           run directories with task content (/home/user/carc/runs) -- never in the repository
  SWM_COST_LEDGER     the session ledger (/home/user/carc/session/ledger.jsonl)
  ANTHROPIC_API_KEY   taken from ANT_API_KEY / CLAUDE_ANTHRO_API_KEY when unset; never printed
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
SESSION = Path(os.environ.get("TRANSFER_SESSION", "/home/user/carc/session"))
os.environ.setdefault("CONTINUAL_ARC_DATA", "/home/user/carc/data")
os.environ.setdefault("CARC_WORK", "/home/user/carc/runs")
os.environ["SWM_COST_LEDGER"] = str(SESSION / "ledger.jsonl")
if not os.environ.get("ANTHROPIC_API_KEY"):
    k = os.environ.get("ANT_API_KEY") or os.environ.get("CLAUDE_ANTHRO_API_KEY")
    if k:
        os.environ["ANTHROPIC_API_KEY"] = k
sys.path.insert(0, str(TRACK / "src"))

from swm2.carc.budget import GuardedChat, SessionBudget  # noqa: E402

BUDGET = SessionBudget(SESSION)


def load_run():
    """The original driver as a module, with the guarded ``make_llm``."""
    spec = importlib.util.spec_from_file_location("carc_run", TRACK / "experiments" / "swm3" / "carc" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    orig = mod.make_llm

    def make_llm(a):
        llm = orig(a)
        if a.model.startswith("claude-"):
            assert llm._fallbacks is False, "server-side fallback must be off"
            log = None
            if os.environ.get("TRANSFER_CALL_LOG") == "1":
                work = Path(os.environ["CARC_WORK"]) / a.name.removesuffix("_strong")
                work.mkdir(parents=True, exist_ok=True)
                log = work / "calls.jsonl"
            return GuardedChat(llm, BUDGET, log)
        raise SystemExit("transfer experiments use Anthropic models only")
    mod.make_llm = make_llm
    mod.RESULTS = TRACK / "results" / "swm3" / "transfer" / "runs"     # count-only summaries of this track
    return mod


def sha(obj) -> str:
    data = obj if isinstance(obj, bytes) else json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


CODE_FILES = ["src/swm2/carc/ensemble.py", "src/swm2/carc/stores.py", "src/swm2/carc/learner.py",
              "src/swm2/carc/sandbox.py", "src/swm2/llm_anthropic.py", "src/swm/llm.py",
              "src/swm2/carc/budget.py", "experiments/swm3/carc/run.py"]


def code_hashes(extra: list[str] | None = None) -> dict[str, str]:
    out = {}
    for f in CODE_FILES + (extra or []):
        p = TRACK / f
        out[f] = hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else "missing"
    try:
        import subprocess
        out["git_head"] = subprocess.run(["git", "-C", str(TRACK), "rev-parse", "HEAD"], capture_output=True,
                                         text=True).stdout.strip()
        out["git_dirty"] = bool(subprocess.run(["git", "-C", str(TRACK), "status", "--porcelain", "--", "src",
                                                "experiments"], capture_output=True, text=True).stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    import continual_arc
    out["continual_arc"] = getattr(continual_arc, "__version__", "?")
    return out
