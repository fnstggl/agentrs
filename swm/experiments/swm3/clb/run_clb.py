"""experiments/swm3/clb/run_clb.py --name NAME --out DIR --cap USD -- <arguments of `clbench run`>

Runs INSIDE the Colima VM with the benchmark's own Python environment, cwd = the benchmark checkout. It calls the
benchmark's unmodified CLI (``src.cli``) and adds only bookkeeping around it:
  * every ``litellm.completion`` call (the benchmark's reference systems) is logged with its token usage and its
    cost at our price table (``swm.llm.price_for``: the same prices our own client charges) to
    ``<out>/litellm_usage.jsonl``; when the sum reaches ``--cap`` the next call raises and the run stops;
  * ``ICLSystem.parallel_safe`` is set to False so that baseline and rollout run sequentially in THIS process (one
    process on the shared 4 GB VM, and the logging above sees every call). No logic of the system changes;
  * afterwards the result files of this run group are copied from the checkout to ``<out>/``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=float, required=True, help="USD cap for litellm calls of this run")
    ap.add_argument("rest", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    rest = a.rest[1:] if a.rest[:1] == ["--"] else a.rest
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(os.environ.get("CLB_REPO", Path.home() / "swm" / "clb" / "repo"))
    os.chdir(repo)
    os.environ.setdefault("TMPDIR", str(repo.parent / "tmp"))
    Path(os.environ["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    # The VM is shared with live runs and has no swap: if free memory runs low, THIS run stops (its containers are
    # removed) instead of letting the kernel pick a victim. Task containers are capped by docker_capped.sh.
    floor_mb = float(os.environ.get("CLB_MIN_AVAILABLE_MB", "0") or 0)
    if floor_mb > 0:
        import subprocess
        import threading
        import time

        def watch() -> None:
            low = 0
            while True:
                time.sleep(2)
                try:
                    avail = next(int(ln.split()[1]) for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")) / 1024
                except Exception:  # noqa: BLE001
                    continue
                low = low + 1 if avail < floor_mb else 0
                if low >= 3:
                    print(f"run_clb: MemAvailable {avail:.0f} MB < {floor_mb:.0f} MB: stopping this run", flush=True)
                    ids = subprocess.run(["docker", "ps", "-q", "--filter", "name=minisweagent-"], capture_output=True,
                                         text=True).stdout.split()
                    if ids:
                        subprocess.run(["docker", "rm", "-f", *ids], capture_output=True)
                    os._exit(75)
        threading.Thread(target=watch, daemon=True).start()

    import litellm
    from swm.llm import price_for
    litellm.telemetry = False
    usage_path = out / "litellm_usage.jsonl"
    spent = [0.0]
    if usage_path.exists():
        spent[0] = sum(json.loads(ln).get("cost_usd", 0.0) for ln in usage_path.read_text().splitlines() if ln.strip())
    orig = litellm.completion

    def completion(*args, **kw):
        if spent[0] >= a.cap:
            raise RuntimeError(f"run_clb: litellm cap ${a.cap:.2f} reached (${spent[0]:.4f})")
        r = orig(*args, **kw)
        u = getattr(r, "usage", None)
        g = lambda o, k: (o.get(k) if isinstance(o, dict) else getattr(o, k, None)) if o is not None else None  # noqa: E731
        prompt, compl = int(g(u, "prompt_tokens") or 0), int(g(u, "completion_tokens") or 0)
        cached = g(u, "prompt_cache_hit_tokens")
        if cached is None:
            cached = g(g(u, "prompt_tokens_details"), "cached_tokens")
        cached = int(cached or 0)
        reasoning = int(g(g(u, "completion_tokens_details"), "reasoning_tokens") or 0)
        model = str(kw.get("model", ""))
        p = price_for("deepseek", model.split("/", 1)[-1])
        cost = ((prompt - cached) * p.in_miss + cached * p.in_hit + compl * p.out) / 1e6
        spent[0] += cost
        with usage_path.open("a") as f:
            f.write(json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "run": a.name,
                                "model": model, "prompt_tokens": prompt, "cached_tokens": cached,
                                "completion_tokens": compl, "reasoning_tokens": reasoning,
                                "cost_usd": round(cost, 8)}) + "\n")
        return r

    litellm.completion = completion
    if os.environ.get("ARCH_DRIFTED_DB"):   # development only (experiments/swm3/arch/setup_drift.sh): our own migrated copy
        import src.tasks.database_exploration.task as _dbt
        _dbt.DEFAULT_DRIFTED_DB_PATH = Path(os.environ["ARCH_DRIFTED_DB"])
    if os.environ.get("ARCH_RUN_INDEX"):    # one run in permutation K of the schedule, for tasks whose CLI has no run-index
        import src.runs.benchmark as _bm     # argument: the runner's own permute path, with K instead of the loop index
        _k = int(os.environ["ARCH_RUN_INDEX"])
        _bm.derive_run_task_params = lambda tp, mode, i: {**tp, "run_index": _k, "rollout_index": _k}
    from src.systems.icl.system import ICLSystem
    ICLSystem.parallel_safe = False

    group = a.name
    sys.argv = ["clbench", "run", *rest, "--run-group-id", group, "--no-live-dashboard", "--runs", "1",
                "--max-workers", "1", "--verbose-runs"]
    from src.cli import main as cli_main
    code = 0
    try:
        cli_main()
    except SystemExit as e:
        code = int(e.code or 0) if not isinstance(e.code, str) else 1
    finally:
        for p in glob.glob(str(repo / "results" / "**" / f"*{group}*"), recursive=True):
            rel = Path(p).relative_to(repo / "results")
            dst = out / "clbench" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if Path(p).is_dir():
                shutil.copytree(p, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(p, dst)
        print(f"run_clb: litellm spend of this run ${spent[0]:.4f}; results copied to {out}")
    sys.exit(code)


if __name__ == "__main__":
    main()
