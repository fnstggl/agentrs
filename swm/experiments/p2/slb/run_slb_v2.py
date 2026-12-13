"""Run SWM v2 (condition ``swm2``) on one ServeLearnBench development scenario with the OFFICIAL runner, agent and
verifier, under a hard spend cap -- the v2 counterpart of ``swm/experiments/run_slb.py`` (imported, not edited:
its ``Meter``, ``SpendCap``, ``TruncRunner`` and the manifest / summary layout are reused).

Usage (ServeLearnBench venv, Python 3.12; ``PYTHONPATH`` = a frozen snapshot of ``swm/src`` for paid runs):
  PYTHONPATH=/home/user/swm_ext/p2_snapshots/<sha>-slb/src /home/user/swm_ext/venvs/servelearn/bin/python \
      swm/experiments/p2/slb/run_slb_v2.py --scenario banking_l1 --run-id p2dev_slb_v2_pilot --windows 0 --cap 1.00

Output: ``swm/results/p2_slb/<run_id>/`` = ``manifest.json``, the official ``rows.jsonl``, ``memory/`` (the SWM v2
root ``swm2/`` with the git knowledge repository, checkpoint and journal; ``learning_log.jsonl``; ``blocks/bNNN.json``;
``knowledge.git.bundle``) and ``summary.json`` (v1 fields plus learner usage by role, briefing sizes, peak-hour share
and, with two or more windows, the criterion-F measurement). Rows are directly comparable with v1's
``results/slb/slb_b1eq_*`` / ``slb_b2eq_*`` runs through ``swm/experiments/p2/slb/slb_stats_v2.py``.

Guards: only the development scenarios banking_l1, banking_l2 and retail_l1 run (held-out SLB scenarios are
refused); paid run ids must start with ``p2``; ``--fake-executor`` / ``--fake-learner`` run the same path for $0
(mechanics tests only; such runs are marked ``fake`` and are never statistics).
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

TRACK = Path(__file__).resolve().parents[3]  # .../swm
if str(TRACK / "src") not in sys.path and not os.environ.get("PYTHONPATH"):
    sys.path.insert(0, str(TRACK / "src"))
# swm.llm puts the shared cost ledger next to the imported package; under a frozen snapshot that is the snapshot's
# directory, so pin it to this track's ledger before swm is imported (an explicit SWM_COST_LEDGER wins)
LEDGER = Path(os.environ.setdefault("SWM_COST_LEDGER", str(TRACK / "results" / "cost_ledger.jsonl")))

from servelearnbench import llm as slb_llm  # noqa: E402
from servelearnbench import runner as slb_runner  # noqa: E402
from servelearnbench.scoring import read_rows, setting_scores  # noqa: E402

import swm  # noqa: E402
from swm.llm import DEFAULT_LEDGER, MODEL_ALIASES, PROVIDERS, LLMClient, ledger_spend  # noqa: E402

DEV_SCENARIOS = ("banking_l1", "banking_l2", "retail_l1")


def load_v1_runner() -> Any:
    spec = importlib.util.spec_from_file_location("run_slb_v1", TRACK / "experiments" / "run_slb.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


V1 = load_v1_runner()


# ------------------------------------------------------------------------------------------------ fakes ($0)
class FakeExecutor:
    """Generic scripted executor for mechanics runs: look the case up once if a single-id ``get_*`` tool fits an id in
    the request, then ``finish`` (with an empty answer where one is required). No domain knowledge."""

    _ID = re.compile(r"\b[A-Z]{2,5}-\d{2,}\b")

    def complete(self, messages: list, *, tools: list | None = None, **kw: Any) -> SimpleNamespace:
        n_assist = sum(1 for m in messages if m.get("role") == "assistant")
        user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        names = {t["function"]["name"]: t["function"] for t in tools or []}

        def call(name: str, args: dict) -> SimpleNamespace:
            return SimpleNamespace(content="", reasoning=None, finish_reason="tool_calls",
                                   tool_calls=[{"id": f"c{n_assist}", "name": name, "arguments": json.dumps(args)}])
        if n_assist == 0:
            ids = self._ID.findall(user)
            for name, fn in sorted(names.items()):
                req = (fn.get("parameters") or {}).get("required") or []
                if name.startswith("get_") and len(req) == 1 and ids:
                    return call(name, {req[0]: ids[0]})
        fin = names.get("finish", {})
        req = (fin.get("parameters") or {}).get("required") or []
        return call("finish", {"answer": ""} if "answer" in req else {})


def fake_learner() -> Any:
    from swm2.core.fakes import ScriptedL2

    class FakeL2(ScriptedL2):
        alias = "fake-scripted-l2"
    return FakeL2()


# ------------------------------------------------------------------------------------------------ helpers
def git_commit() -> str:
    return V1._git_commit()


def snapshot_info() -> dict[str, Any]:
    src = Path(swm.__file__).resolve().parents[1]
    info = {"src": str(src), "live_tree": src == (TRACK / "src").resolve()}
    m = src / "SNAPSHOT.json"
    if m.exists():
        info.update(json.loads(m.read_text()))
    return info


def peak_share(run_id: str) -> dict[str, Any]:
    from swm.llm import _deepseek_is_peak
    n = n_peak = 0
    usd = usd_peak = 0.0
    if not DEFAULT_LEDGER.exists():
        return {}
    for line in DEFAULT_LEDGER.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("run_id") != run_id:
            continue
        ts = dt.datetime.fromisoformat(r["ts"])
        pk = _deepseek_is_peak(ts)
        n += 1
        usd += float(r.get("cost_usd", 0.0))
        if pk:
            n_peak += 1
            usd_peak += float(r.get("cost_usd", 0.0))
    return {"ledger_lines": n, "ledger_lines_peak": n_peak, "usd": round(usd, 6), "usd_peak": round(usd_peak, 6)}


def build_method(a: argparse.Namespace, out_dir: Path, run_id: str):
    from swm2.slb import push
    from swm2.slb.method import SWMv2Method, move_aside
    store = out_dir / "memory"
    if a.resume and not a.restore_memory:
        moved = move_aside(store)  # v1 semantics: a resume without restore re-learns every block from scratch
        if moved:
            print(f"[{run_id}] resume without restore: old memory moved to {moved}", flush=True)
    if a.fake_learner:
        learn = fake_learner()
    else:
        learn_cap = a.cap + (ledger_spend(run_id=run_id) if a.resume else 0.0)
        learn = LLMClient(a.learn, run_id=run_id, run_cap_usd=learn_cap, thinking=(a.learn_thinking == "enabled"),
                          effort=a.learn_effort)
    budget = a.briefing_tokens or push.v1_budget(a.scenario)
    m = SWMv2Method(learn, store, engine=a.engine, learn_max_tokens=a.learn_max_tokens,
                    block_learn_tokens=a.block_learn_tokens, l2_max_turns=a.l2_max_turns,
                    l2_max_tool_calls=a.l2_max_tool_calls, l2_max_writes=a.l2_max_writes,
                    l3_every_blocks=a.l3_every_blocks, briefing_tokens=budget, bundle_every=a.bundle_every,
                    learn_settings={"thinking": a.learn_thinking, "effort": a.learn_effort})
    return m, learn


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scenario", default="banking_l1")
    p.add_argument("--run-id", required=True)
    p.add_argument("--exec-model", default="ds-flash", help="executor alias (swm.llm.MODEL_ALIASES)")
    p.add_argument("--exec-effort", default="high")
    p.add_argument("--learn", default="ds-flash", help="learner model alias")
    p.add_argument("--learn-thinking", default="enabled")
    p.add_argument("--learn-effort", default="high")
    p.add_argument("--learn-max-tokens", type=int, default=32000,
                   help="output budget (reasoning + answer) per learner call; v1's registered runs: 32000")
    p.add_argument("--block-learn-tokens", type=int, default=32000,
                   help="output budget over all learner calls of one block (v1: one call of <= 32000 per block)")
    p.add_argument("--engine", default="E2", choices=["E1", "E2"])
    p.add_argument("--l2-max-turns", type=int, default=8)
    p.add_argument("--l2-max-tool-calls", type=int, default=20)
    p.add_argument("--l2-max-writes", type=int, default=8)
    p.add_argument("--l3-every-blocks", type=int, default=4)
    p.add_argument("--briefing-tokens", type=int, default=0, help="0: v1-equal budget for the scenario")
    p.add_argument("--bundle-every", type=int, default=4)
    p.add_argument("--windows", default="")
    p.add_argument("--serving-per-window", type=int, default=None)
    p.add_argument("--test-per-window", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cap", type=float, required=True, help="hard USD cap for this process (executor + learner)")
    p.add_argument("--provider-margin", type=float, default=1.0)
    p.add_argument("--restore-memory", action="store_true",
                   help="with --resume: restore the learned state from the checkpoint instead of re-learning")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--pilot", action="store_true", help="mark the run as a pilot (never used as statistics)")
    p.add_argument("--refuse-peak", action="store_true", help="do not start during DeepSeek peak hours")
    p.add_argument("--out-root", default=str(TRACK / "results" / "p2_slb"))
    p.add_argument("--fake-executor", action="store_true", help="$0 scripted executor (mechanics tests only)")
    p.add_argument("--fake-learner", action="store_true", help="$0 scripted learner (mechanics tests only)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    a = parse_args(argv)
    if a.scenario not in DEV_SCENARIOS:
        raise SystemExit(f"refused: {a.scenario} is not a development scenario {DEV_SCENARIOS} (held-out SLB "
                         "scenarios are not run by this script)")
    fake = a.fake_executor or a.fake_learner
    if not fake and not a.run_id.startswith("p2"):
        raise SystemExit("refused: paid Phase II run ids start with 'p2' (p2dev_ for development)")
    if not fake and (DEFAULT_LEDGER != LEDGER or not DEFAULT_LEDGER.is_file()):
        raise SystemExit(f"refused: the cost ledger {DEFAULT_LEDGER} is not the track's ledger file {LEDGER} or is "
                         "missing (paid calls would go unbooked)")
    from swm.llm import _deepseek_is_peak
    peak_now = _deepseek_is_peak()
    if a.refuse_peak and peak_now and not fake:
        raise SystemExit("refused: DeepSeek peak hours (01-04, 06-10 UTC Mon-Fri) and --refuse-peak is set")
    out_dir = Path(a.out_root) / a.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    method, learn = build_method(a, out_dir, a.run_id)
    if a.restore_memory:
        if not a.resume:
            raise SystemExit("--restore-memory needs --resume")
        print(f"[{a.run_id}] restore enabled: {method.enable_restore()} logged blocks", flush=True)
    learn_fn = lambda: method.usage.cost_usd  # noqa: E731 -- this process's learner spend
    exec_provider, exec_model = MODEL_ALIASES.get(a.exec_model, ("deepseek", a.exec_model))
    base = ledger_spend(exec_provider)
    meter = V1.Meter(a.run_id, exec_provider, exec_model, a.cap, base, learn_fn, provider_margin=a.provider_margin)
    orig = slb_llm._record_usage

    def wrapped(u, judge):
        orig(u, judge)
        meter.record(u)
    slb_llm._record_usage = wrapped
    prov = PROVIDERS[exec_provider]
    cfg = slb_llm.ModelConfig(model=exec_model, base_url=prov["base_url"],
                              api_key=os.environ.get(prov["key_env"]) or ("fake" if a.fake_executor else None),
                              reasoning_effort=None if a.exec_effort == "none" else a.exec_effort)
    windows = [int(w) for w in a.windows.split(",")] if a.windows else None
    truncated = a.serving_per_window is not None or a.test_per_window is not None
    manifest = {"run_id": a.run_id, "argv": sys.argv if argv is None else ["run_slb_v2.py", *argv],
                "scenario": a.scenario, "method": "swm2", "condition": "swm2 (SWM v2, push-only block adapter)",
                "exec_model": a.exec_model, "exec_provider": exec_provider, "exec_model_id": exec_model,
                "exec_effort": a.exec_effort, "learn_model": a.learn if not a.fake_learner else "fake",
                "learn_thinking": a.learn_thinking, "learn_effort": a.learn_effort,
                "learn_max_tokens": method.learn_max_tokens, "block_learn_tokens": method.block_learn_tokens,
                "learn_retries": 0, "engine": a.engine, "l2_max_turns": a.l2_max_turns,
                "l2_max_tool_calls": a.l2_max_tool_calls, "l2_max_writes": a.l2_max_writes,
                "l3_every_blocks": a.l3_every_blocks, "briefing_tokens": method.briefing_tokens, "push_only": True,
                "windows": windows, "truncated": truncated, "serving_per_window": a.serving_per_window,
                "test_per_window": a.test_per_window, "seed": a.seed, "cap_usd": a.cap, "pilot": a.pilot,
                "fake": {"executor": a.fake_executor, "learner": a.fake_learner} if fake else False,
                "started": dt.datetime.now(dt.timezone.utc).isoformat(), "peak_at_start": peak_now,
                "upstream": "Infini-AI-Lab/ServeLearnBench@57aa919", "official_runner": True,
                "git_commit": git_commit(), "code": snapshot_info()}
    if a.resume and (out_dir / "manifest.json").exists():
        prev = json.loads((out_dir / "manifest.json").read_text())
        manifest["resumed_from"] = {k: prev.get(k) for k in ("started", "git_commit", "code")}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    rows_path = str(out_dir / "rows.jsonl")
    kw = dict(workers=a.workers, resume=a.resume, windows=windows,
              log=lambda s: print(f"[{a.run_id}] {s}", flush=True))
    if a.fake_executor:
        kw["model"] = FakeExecutor()
    t0 = time.time()
    status = "ok"
    try:
        if truncated:
            V1.TruncRunner(a.scenario, method, cfg, rows_path, serving_per_window=a.serving_per_window,
                           test_per_window=a.test_per_window, seed=a.seed, **kw).run()
        else:
            slb_runner.Runner(a.scenario, method, cfg, rows_path, **kw).run()
    except V1.SpendCap as e:
        status = f"stopped: {e}"
        print(f"[{a.run_id}] {status}", flush=True)
    finally:
        slb_llm._record_usage = orig
        meter.flush()
        summ = summarize(a, out_dir, rows_path, method, meter, learn_fn, status, time.time() - t0, truncated, fake)
        (out_dir / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
        print(json.dumps({k: summ.get(k) for k in ("status", "overall", "per_window", "total_usd", "f_pass")},
                         indent=1, default=str))
    return summ


def summarize(a: argparse.Namespace, out_dir: Path, rows_path: str, method: Any, meter: Any, learn_fn: Any,
              status: str, elapsed: float, truncated: bool, fake: bool) -> dict[str, Any]:
    _, rows = read_rows(rows_path)
    by_w: dict[int, list] = {}
    for r in rows:
        if r.get("phase") == "test":
            by_w.setdefault(r["window"], []).append(r)
    serving = [r for r in rows if r.get("phase") == "serving"]
    logs = []
    lp = out_dir / "memory" / "learning_log.jsonl"
    if lp.exists():
        logs = [json.loads(x) for x in lp.read_text().splitlines() if x.strip()]
    logs = [x for x in logs if isinstance(x.get("block"), int)]
    bundle = None
    if method.swm is not None:
        try:
            bundle = method.export_bundle()
        except Exception as e:  # noqa: BLE001 -- reported, the run's rows stay valid
            bundle = {"ok": False, "error": str(e)[:300]}
    ctx = [r.get("swm2_context_tokens", 0) for r in rows if "swm2_context_tokens" in r]
    summ = {"status": status, "elapsed_s": round(elapsed, 1), "overall": setting_scores(rows),
            "per_window": {w: setting_scores(rs) for w, rs in sorted(by_w.items())},
            "n_serving": len(serving),
            "serving_mean_reward": sum(r["reward"] for r in serving) / max(1, len(serving)),
            "exec": meter.tot, "learn": method.usage.as_dict(), "total_usd": meter.tot["cost_usd"] + learn_fn(),
            "learner_by_role": method.learner_usage(), "truncated": truncated, "fake": fake,
            "blocks": {"n": len(logs),
                       "learn_cost_usd": [round(x.get("learn_cost_usd", 0.0), 6) for x in logs],
                       "l2_stopped": [x.get("l2", {}).get("stopped") for x in logs],
                       "l2_writes": [x.get("l2", {}).get("writes") for x in logs],
                       "output_tokens": [x.get("budget", {}).get("output_tokens_used") for x in logs],
                       "no_update_blocks": sum(1 for x in logs if not x.get("l2", {}).get("writes")),
                       "context_tokens_canonical": [x.get("context_tokens") for x in logs]},
            "briefing_tokens_served": {"budget": method.briefing_tokens, "n": len(ctx),
                                       "max": max(ctx) if ctx else 0,
                                       "mean": round(sum(ctx) / len(ctx), 1) if ctx else 0},
            "peak": peak_share(a.run_id) if not fake else {}, "knowledge_bundle": bundle}
    windows_run = sorted({r["window"] for r in serving})
    if len(windows_run) >= 2 and logs:
        from swm2.slb import fmeasure
        try:
            f = fmeasure.measure(out_dir / "memory", fmeasure.read_rows(rows_path), label=a.run_id)
            (out_dir / "f_measure.json").write_text(json.dumps(f, indent=1, default=str))
            summ["f_pass"] = f["f_pass"]
        except Exception as e:  # noqa: BLE001
            summ["f_pass"] = None
            summ["f_error"] = str(e)[:300]
    return summ


if __name__ == "__main__":
    main()
