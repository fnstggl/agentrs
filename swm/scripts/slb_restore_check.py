"""Dry-run a --resume --restore-memory relaunch on a scratch copy of a run, with no LLM calls.

The copy is run through the real run_slb.py / run_slb_chain.py with the learner's LLM disabled and the Runner stopped
at the first episode it would actually execute; the output shows whether the learner's state was restored (and the
restored context verified) before any new work. The copy is deleted afterwards.

  PYTHONPATH=src <servelearn python> scripts/slb_restore_check.py results/slb/slb_b2_swmv2_s0 ...
"""
from __future__ import annotations

import json
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReachedNewWork(BaseException):
    pass


def check(run_dir: Path) -> str:
    from servelearnbench import runner as slb_runner
    from swm import llm as swm_llm

    man = json.loads((run_dir / "manifest.json").read_text())
    rid = man["run_id"]
    tmp_id = f"_restorecheck_{rid}"
    tmp = run_dir.parent / tmp_id
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(run_dir, tmp, ignore=shutil.ignore_patterns("memory_pre_restart_*"))
    argv = list(man["argv"])
    argv[argv.index("--run-id") + 1] = tmp_id
    argv = [x for x in argv if x not in ("--resume", "--restore-memory")] + ["--resume", "--restore-memory"]

    orig_parallel = slb_runner.Runner._parallel

    def parallel(self, items):
        if items:
            raise ReachedNewWork(f"{len(items)} episodes")
        return orig_parallel(self, items)

    def no_llm(*a, **k):
        raise RuntimeError("restore check: learner LLM disabled")

    slb_runner.Runner._parallel = parallel
    swm_llm.LLMClient.chat = no_llm
    old_argv = sys.argv
    sys.argv = [str(ROOT / argv[0].split("swm/", 1)[-1])] + argv[1:]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
        verdict = "finished without new work"
    except ReachedNewWork as e:
        verdict = f"OK: reached new work ({e})"
    except BaseException as e:  # noqa: BLE001
        verdict = f"FAILED: {type(e).__name__}: {e}"
    finally:
        sys.argv = old_argv
        slb_runner.Runner._parallel = orig_parallel
        shutil.rmtree(tmp, ignore_errors=True)
    return verdict


if __name__ == "__main__":
    for p in sys.argv[1:]:
        d = Path(p) if Path(p).is_absolute() else ROOT / p
        print(f"=== {d.name}: {check(d)}", flush=True)
