"""Run one method on one ServeLearnBench scenario with the OFFICIAL runner, agent and verifier, under a hard
spend cap. Executor (acting agent) cost is metered by wrapping ``servelearnbench.llm._record_usage``; learner
cost goes through ``swm.llm.LLMClient``. Both land in ``results/cost_ledger.jsonl`` under the same run_id.

Usage (ServeLearnBench venv, Python 3.12):
  PYTHONPATH=swm/src /home/user/swm_ext/venvs/servelearn/bin/python swm/experiments/run_slb.py \
      --scenario banking_l1 --method swm --learn ds-flash --run-id slb_b1_swm_flash --cap 1.5

Pilot truncation (--serving-per-window / --test-per-window) keeps the official order, timestamps and block
schedule but runs only a prefix of each window's serving tasks and a fixed, seeded subset of its test tasks;
those runs are labelled ``truncated`` in the manifest and are never reported as official scores.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
from pathlib import Path

from servelearnbench import llm as slb_llm
from servelearnbench import runner as slb_runner
from servelearnbench.methods import METHODS
from servelearnbench.scoring import read_rows, setting_scores

from swm.llm import DEFAULT_LEDGER, MODEL_ALIASES, PROVIDER_CAPS, PROVIDERS, LLMClient, ledger_spend, price_for

ROOT = Path(__file__).resolve().parents[1]


class SpendCap(BaseException):
    """BaseException so the runner's per-episode retry loop (``except Exception``) cannot swallow it."""


class Meter:
    """Thread-safe executor meter: prices each API usage at the tariff in force when it arrives."""

    def __init__(self, run_id: str, provider: str, model: str, cap: float, provider_base: float,
                 learn_usage_fn, provider_margin: float = 1.0) -> None:
        self.run_id, self.provider, self.model, self.cap = run_id, provider, model, cap
        self.provider_margin = provider_margin  # stop when the shared ledger is within this of the provider cap
        self.provider_base = provider_base
        self.learn_usage_fn = learn_usage_fn
        self.lock = threading.Lock()
        self.tot = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                    "cost_usd": 0.0, "calls": 0}
        self.pending = dict(self.tot)
        self.stopped: str | None = None
        self.global_over = False  # set when the shared ledger (all parallel runs) nears the provider cap

    def record(self, u) -> None:
        if u is None:
            return
        det = getattr(u, "prompt_tokens_details", None)
        hit = (getattr(det, "cached_tokens", 0) or 0) if det else 0
        hit = hit or (getattr(u, "prompt_cache_hit_tokens", 0) or 0)
        pt = getattr(u, "prompt_tokens", 0) or 0
        out = getattr(u, "completion_tokens", 0) or 0
        odet = getattr(u, "completion_tokens_details", None)
        rs = (getattr(odet, "reasoning_tokens", 0) or 0) if odet else 0
        p = price_for(self.provider, self.model)
        cost = ((pt - hit) * p.in_miss + hit * p.in_hit + out * p.out) / 1e6
        with self.lock:
            for d in (self.tot, self.pending):
                d["prompt_tokens"] += pt
                d["cached_tokens"] += hit
                d["completion_tokens"] += out
                d["reasoning_tokens"] += rs
                d["cost_usd"] += cost
                d["calls"] += 1
            if self.pending["calls"] >= 40:
                self._flush_locked()
            spent = self.tot["cost_usd"] + self.learn_usage_fn()
        if spent > self.cap:
            self.stopped = f"run cap reached: ${spent:.4f} > ${self.cap}"
            raise SpendCap(self.stopped)
        if self.global_over:
            self.stopped = f"provider {self.provider} ledger total within $1 of its cap (all runs)"
            raise SpendCap(self.stopped)
        if self.provider_base + spent > PROVIDER_CAPS[self.provider]:
            self.stopped = "provider cap reached"
            raise SpendCap(self.stopped)

    def _flush_locked(self) -> None:
        if not self.pending["calls"]:
            return
        rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id,
               "provider": self.provider, "model": self.model, "purpose": "act", **self.pending,
               "latency_s": 0.0, "meta": {"aggregated": True, "source": "servelearnbench"}}
        with DEFAULT_LEDGER.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        self.pending = {k: 0 if isinstance(v, int) else 0.0 for k, v in self.pending.items()}
        # global guard: parallel runs each flush every 40 calls, so leave $1 of slack under the provider cap
        if ledger_spend(self.provider) > PROVIDER_CAPS[self.provider] - self.provider_margin:
            self.global_over = True

    def flush(self) -> None:
        with self.lock:
            self._flush_locked()


class TruncRunner(slb_runner.Runner):
    """Official Runner limited to a prefix of each window's serving tasks and a seeded test subset."""

    def __init__(self, *a, serving_per_window: int | None, test_per_window: int | None, seed: int = 0, **kw):
        super().__init__(*a, **kw)
        self.spw, self.tpw, self.seed = serving_per_window, test_per_window, seed
        if self.spw is not None:
            keep, seen = [], {}
            for t in self.bundle["serving"]:
                w = t.z["window"]
                seen[w] = seen.get(w, 0) + 1
                if seen[w] <= self.spw:
                    keep.append(t)
            # stamp_serving uses list position, so stamp the FULL stream first and keep the official stamps
            from servelearnbench import protocol
            full = list(self.bundle["serving"])
            protocol.stamp_serving(full)
            pos = {t.task_id: t.z["stream_pos"] for t in full}
            self.bundle["serving"] = keep
            self._pos = pos
            orig = protocol.stamp_serving

            def stamp(tasks, _orig=orig, _pos=pos):
                _orig(tasks)
                for t in tasks:
                    t.z["stream_pos"] = _pos[t.task_id]
            protocol.stamp_serving = stamp
            orig_st = protocol.stamp_test

            def stamp_test(tasks, serving, w, _orig=orig_st, _full=full):
                return _orig(tasks, _full, w)  # official window-end position, not the truncated count
            protocol.stamp_test = stamp_test
        if self.tpw is not None:
            orig_ts = self.bundle["test_set"]

            def test_set(w, _orig=orig_ts):
                ts = list(_orig(w))
                rng = random.Random(f"{self.seed}-{w}")
                return sorted(rng.sample(ts, min(self.tpw, len(ts))), key=lambda t: t.task_id)
            self.bundle["test_set"] = test_set


def _git_commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def build_method(a, out_dir: Path, run_id: str):
    if a.method in METHODS:
        return METHODS[a.method](), None
    if a.method.startswith("transplant"):
        from swm.adapters.servelearn import TransplantMethod
        if not a.source_run:
            raise SystemExit("--source-run required for transplant")
        src = ROOT / "results" / "slb" / a.source_run / "memory" / "learning_log.jsonl"
        return TransplantMethod(src, label=f"transplant:{a.source_run}"), None
    from swm.adapters.servelearn import NotesMethod, SWMMethod
    # --cap is what THIS process may spend (the Meter counts this process only); the client checks the run's whole
    # ledger history, so on --resume its cap is shifted by what the run already booked
    learn_cap = a.cap + (ledger_spend(run_id=run_id) if a.resume else 0.0)
    learn = LLMClient(a.learn, run_id=run_id, run_cap_usd=learn_cap, thinking=(a.learn_thinking == "enabled"),
                      effort=a.learn_effort)
    store = out_dir / "memory"
    swm_kw = {"learn_max_tokens": a.learn_max_tokens or 12000, "learn_retries": a.learn_retries}
    notes_kw = {"learn_max_tokens": a.learn_max_tokens or 6000, "learn_retries": a.learn_retries}
    if a.method == "swm":
        return SWMMethod(learn, store, **swm_kw), learn
    if a.method == "swm_v2":  # change claims verified against the cited episode's parsed actions (post-hoc variant)
        return SWMMethod(learn, store, verify_changes=True, label="swm_v2", **swm_kw), learn
    if a.method == "swm_rules":  # rules + experiments, no map
        return SWMMethod(learn, store, use_map=False, label="swm_rules", **swm_kw), learn
    if a.method == "swm_noexp":  # rules + map, no exploration agenda
        return SWMMethod(learn, store, use_experiments=False, label="swm_noexp", **swm_kw), learn
    if a.method == "swm_map":  # map only (LLM-free)
        return SWMMethod(learn, store, use_rules=False, label="swm_map", **swm_kw), learn
    if a.method == "notes":
        return NotesMethod(learn, store, **notes_kw), learn
    if a.method == "notes_consolidated":
        return NotesMethod(learn, store, consolidate_every=4, **notes_kw), learn
    if a.method == "notes_consolidated_scoped":
        return NotesMethod(learn, store, consolidate_every=4, scoped=True, **notes_kw), learn
    raise SystemExit(f"unknown method {a.method}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="banking_l1")
    p.add_argument("--method", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--exec-model", default="ds-flash", help="executor alias (swm.llm.MODEL_ALIASES)")
    p.add_argument("--exec-effort", default="high")
    p.add_argument("--learn", default="ds-flash", help="learner model alias (swm.llm.MODEL_ALIASES)")
    p.add_argument("--learn-thinking", default="enabled")
    p.add_argument("--learn-effort", default="high")
    p.add_argument("--learn-max-tokens", type=int, default=None,
                   help="learner budget (reasoning + answer) per call, for every learning method; unset keeps the "
                        "budgets of the runs before 09:10 UTC (swm 12000, notes 6000), which differ between methods")
    p.add_argument("--learn-retries", type=int, default=0,
                   help="extra attempts for a learner call that fails or returns no usable answer, for every learning "
                        "method; 0 (default) is the behaviour of every run registered before 13:30 UTC")
    p.add_argument("--windows", default="")
    p.add_argument("--serving-per-window", type=int, default=None)
    p.add_argument("--test-per-window", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cap", type=float, required=True, help="hard USD cap for this run (executor + learner)")
    p.add_argument("--provider-margin", type=float, default=1.0,
                   help="stop when all runs' ledger spend for the provider is within this many USD of its cap")
    p.add_argument("--restore-memory", action="store_true",
                   help="with --resume: restore the learner's logged state instead of re-learning the completed "
                        "blocks (verified against the logged context text; see _RestoreMixin)")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--source-run", default="", help="for --method transplant: run whose memory to replay")
    a = p.parse_args()

    out_dir = ROOT / "results" / "slb" / a.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    method, learn = build_method(a, out_dir, a.run_id)
    if a.restore_memory:
        if not a.resume:
            raise SystemExit("--restore-memory needs --resume")
        if not hasattr(method, "enable_restore"):
            raise SystemExit(f"--restore-memory: {type(method).__name__} has no restore")
        print(f"[{a.run_id}] restore enabled: {method.enable_restore()} logged blocks", flush=True)
    learn_fn = (lambda: method.usage.cost_usd) if learn is not None else (lambda: 0.0)
    exec_provider, exec_model = MODEL_ALIASES.get(a.exec_model, ("deepseek", a.exec_model))
    base = ledger_spend(exec_provider)
    meter = Meter(a.run_id, exec_provider, exec_model, a.cap, base, learn_fn, provider_margin=a.provider_margin)
    orig = slb_llm._record_usage

    def wrapped(u, judge):
        orig(u, judge)
        meter.record(u)
    slb_llm._record_usage = wrapped

    prov = PROVIDERS[exec_provider]
    cfg = slb_llm.ModelConfig(model=exec_model, base_url=prov["base_url"], api_key=os.environ.get(prov["key_env"]),
                              reasoning_effort=None if a.exec_effort == "none" else a.exec_effort)
    windows = [int(w) for w in a.windows.split(",")] if a.windows else None
    truncated = a.serving_per_window is not None or a.test_per_window is not None
    manifest = {"run_id": a.run_id, "argv": sys.argv, "scenario": a.scenario, "method": a.method,
                "exec_model": a.exec_model, "exec_provider": exec_provider, "exec_model_id": exec_model,
                "exec_effort": a.exec_effort,
                "learn_model": a.learn if learn else None,
                "learn_max_tokens": getattr(method, "learn_max_tokens", None),  # effective learner budget per call
                "learn_retries": getattr(method, "learn_retries", None),
                "windows": windows, "truncated": truncated,
                "serving_per_window": a.serving_per_window, "test_per_window": a.test_per_window,
                "seed": a.seed, "cap_usd": a.cap, "started": dt.datetime.now(dt.timezone.utc).isoformat(),
                "upstream": "Infini-AI-Lab/ServeLearnBench@57aa919", "official_runner": True,
                "git_commit": _git_commit()}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    rows_path = str(out_dir / "rows.jsonl")
    kw = dict(workers=a.workers, resume=a.resume, windows=windows,
              log=lambda s: print(f"[{a.run_id}] {s}", flush=True))
    t0 = time.time()
    status = "ok"
    try:
        if truncated:
            TruncRunner(a.scenario, method, cfg, rows_path, serving_per_window=a.serving_per_window,
                        test_per_window=a.test_per_window, seed=a.seed, **kw).run()
        else:
            slb_runner.Runner(a.scenario, method, cfg, rows_path, **kw).run()
    except SpendCap as e:
        status = f"stopped: {e}"
        print(f"[{a.run_id}] {status}", flush=True)
    finally:
        meter.flush()
        _, rows = read_rows(rows_path)
        by_w: dict[int, list] = {}
        for r in rows:
            if r.get("phase") == "test":
                by_w.setdefault(r["window"], []).append(r)
        summ = {"status": status, "elapsed_s": round(time.time() - t0, 1),
                "overall": setting_scores(rows),
                "per_window": {w: setting_scores(rs) for w, rs in sorted(by_w.items())},
                "n_serving": sum(1 for r in rows if r.get("phase") == "serving"),
                "serving_mean_reward": (sum(r["reward"] for r in rows if r.get("phase") == "serving") /
                                        max(1, sum(1 for r in rows if r.get("phase") == "serving"))),
                "exec": meter.tot, "learn": method.usage.as_dict() if learn else None,
                "total_usd": meter.tot["cost_usd"] + learn_fn(), "truncated": truncated}
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=1))
        print(json.dumps({k: summ[k] for k in ("status", "overall", "per_window", "total_usd")}, indent=1))


if __name__ == "__main__":
    main()
