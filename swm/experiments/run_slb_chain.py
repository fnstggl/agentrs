"""Retention / forgetting on ServeLearnBench: ONE persistent memory learns scenario A's full stream, then scenario
B's full stream, then is re-tested (frozen) on A's LAST window test set. Each phase uses the official Runner, agent and
verifier unchanged. Forgetting = A's last-window score right after A (phase 1) minus A's same-window score after B
(phase 3): the same test tasks under the same hidden policy.

  PYTHONPATH=swm/src /home/user/swm_ext/venvs/servelearn/bin/python swm/experiments/run_slb_chain.py \
      --chain banking_l1 retail_l1 --method swm --exec-model glm-flash --learn glm-flash \
      --run-id slb_chain_b1r1_swm_glm_s0 --cap 1.6
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from servelearnbench import llm as slb_llm
from servelearnbench import runner as slb_runner
from servelearnbench.methods import Method
from servelearnbench.scenarios import get_bundle, n_windows
from servelearnbench.scoring import read_rows, setting_scores

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_slb import Meter, SpendCap  # noqa: E402

from swm.llm import MODEL_ALIASES, PROVIDERS, LLMClient, ledger_spend  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class Frozen(Method):
    """Wraps a learner: same context(), no learning, test sets only."""
    learns = False

    def __init__(self, inner: Method) -> None:
        self.inner = inner
        self.name = f"{inner.name}_frozen"

    def setup(self, bundle) -> None:
        self.inner.setup(bundle)  # switches the job (domain) the memory renders for

    def context(self, task, phase, window) -> str:
        return self.inner.context(task, phase, window)

    def row_extra(self, task, phase, window) -> dict:
        return self.inner.row_extra(task, phase, window)

    def config(self) -> dict:
        return {"method": self.name, "inner": self.inner.config()}


def build(method: str, learn: LLMClient, store: Path):
    from swm.adapters.servelearn import NotesMethod, SWMMethod
    if method == "swm":
        return SWMMethod(learn, store)
    if method == "notes_consolidated":
        return NotesMethod(learn, store, consolidate_every=4)
    if method == "notes_consolidated_scoped":
        return NotesMethod(learn, store, consolidate_every=4, scoped=True)
    raise SystemExit(f"unknown method {method}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--chain", nargs="+", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--exec-model", default="ds-flash")
    p.add_argument("--exec-effort", default="high")
    p.add_argument("--learn", default="ds-flash")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--cap", type=float, required=True)
    p.add_argument("--resume", action="store_true",
                   help="continue phases whose rows file exists (official Runner resume: learner state is rebuilt by "
                        "replaying update() over the recorded served episodes)")
    p.add_argument("--restore-memory", action="store_true",
                   help="with --resume: restore the learner's logged state instead of re-learning the completed "
                        "blocks (verified against the logged context text; see _RestoreMixin)")
    p.add_argument("--interference-windows", type=int, default=0,
                   help="if > 0, scenarios after the first run only their first N windows (shorter interference)")
    a = p.parse_args()

    out = ROOT / "results" / "slb_chain" / a.run_id
    out.mkdir(parents=True, exist_ok=True)
    # --cap is what THIS process may spend (as for the Meter); the client checks the run's whole ledger history
    learn_cap = a.cap + (ledger_spend(run_id=a.run_id) if a.resume else 0.0)
    learn = LLMClient(a.learn, run_id=a.run_id, run_cap_usd=learn_cap, thinking=True, effort="high")
    method = build(a.method, learn, out / "memory")
    if a.restore_memory:
        if not a.resume:
            raise SystemExit("--restore-memory needs --resume")
        if not hasattr(method, "enable_restore"):
            raise SystemExit(f"--restore-memory: {type(method).__name__} has no restore")
        print(f"[{a.run_id}] restore enabled: {method.enable_restore()} logged blocks", flush=True)
    prov_name, exec_model = MODEL_ALIASES.get(a.exec_model, ("deepseek", a.exec_model))
    meter = Meter(a.run_id, prov_name, exec_model, a.cap, ledger_spend(prov_name), lambda: method.usage.cost_usd)
    orig = slb_llm._record_usage

    def wrapped(u, judge):
        orig(u, judge)
        meter.record(u)
    slb_llm._record_usage = wrapped
    prov = PROVIDERS[prov_name]
    cfg = slb_llm.ModelConfig(model=exec_model, base_url=prov["base_url"], api_key=os.environ.get(prov["key_env"]),
                              reasoning_effort=None if a.exec_effort == "none" else a.exec_effort)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = ""
    iw = list(range(a.interference_windows)) if a.interference_windows > 0 else None
    phases = [(f"p{i + 1}_{sc}", sc, method, None if i == 0 else iw) for i, sc in enumerate(a.chain)]
    first = a.chain[0]
    last_w = n_windows(get_bundle(first)) - 1
    phases.append((f"p{len(a.chain) + 1}_retest_{first}_w{last_w}", first, Frozen(method), [last_w]))
    (out / "manifest.json").write_text(json.dumps({
        "run_id": a.run_id, "argv": sys.argv, "chain": a.chain, "method": a.method, "exec_model": a.exec_model,
        "learn_model": a.learn, "cap_usd": a.cap, "git_commit": commit, "retest_window": last_w,
        "interference_windows": a.interference_windows or "all",
        "started": dt.datetime.now(dt.timezone.utc).isoformat(), "official_runner": True}, indent=1))
    summary: dict = {"phases": {}}
    t0 = time.time()
    status = "ok"
    try:
        for tag, sc, m, windows in phases:
            path = str(out / f"{tag}.jsonl")
            slb_runner.Runner(sc, m, cfg, path, workers=a.workers, windows=windows,
                              resume=a.resume and os.path.exists(path),
                              log=lambda s, _t=tag: print(f"[{a.run_id}:{_t}] {s}", flush=True)).run()
            _, rows = read_rows(path)
            per_w = {}
            for w in sorted({r["window"] for r in rows if r["phase"] == "test"}):
                per_w[w] = setting_scores([r for r in rows if r["phase"] == "test" and r["window"] == w])
            summary["phases"][tag] = {"scenario": sc, "overall": setting_scores(rows), "per_window": per_w}
            (out / "summary.json").write_text(json.dumps(summary, indent=1))
    except SpendCap as e:
        status = f"stopped: {e}"
    finally:
        meter.flush()
        summary.update({"status": status, "elapsed_s": round(time.time() - t0, 1), "exec": meter.tot,
                        "learn": method.usage.as_dict(), "total_usd": meter.tot["cost_usd"] + method.usage.cost_usd})
        ph = summary["phases"]
        k1 = f"p1_{first}"
        kr = phases[-1][0]
        if k1 in ph and kr in ph:
            before = ph[k1]["per_window"].get(last_w) or ph[k1]["per_window"].get(str(last_w))
            after = ph[kr]["per_window"].get(last_w) or ph[kr]["per_window"].get(str(last_w))
            summary["retention"] = {"window": last_w, "before": before, "after": after}
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: summary.get(k) for k in ("status", "retention", "total_usd")}, indent=1))


if __name__ == "__main__":
    main()
