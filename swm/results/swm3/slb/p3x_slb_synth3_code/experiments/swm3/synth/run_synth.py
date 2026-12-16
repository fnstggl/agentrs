"""Steps 2 / 4 / 5: run the synthesis loop on suite files (inside the VM: programs execute in swm2.sandbox).

  scripts/vm/run.sh -e ANTHROPIC_API_KEY python experiments/swm3/synth/run_synth.py \
      --suites <glob of suite files> --model claude-haiku-5-5 --seeds 0 1 2 3 4 [--iters 8] [--jobs 6]

One result file per (suite, model, seed) under <out>/; an existing one is not recomputed. Spend is booked to the cost
ledger (provider "anthropic", run id ``synth_<suite>_<model>_s<seed>``, per-run cap) and the whole study stops
proposing when its total (all run ids starting with ``synth_``) reaches --total-cap, or the Opus part --opus-cap.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))
from swm.llm import DEFAULT_LEDGER  # noqa: E402
from swm2.llm_anthropic import AnthropicChat  # noqa: E402
from swm2.synth import execbox, loop  # noqa: E402

SHORT = {"claude-haiku-5-5": "haiku", "claude-opus-5-5": "opus"}
_print = threading.Lock()


def spent(prefix: str = "synth_", model: str | None = None) -> float:
    tot = 0.0
    if DEFAULT_LEDGER.exists():
        for line in DEFAULT_LEDGER.open():
            if '"synth_' not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if str(r.get("run_id", "")).startswith(prefix) and r.get("provider") == "anthropic" and (
                    model is None or r.get("model") == model):
                tot += float(r.get("cost_usd", 0.0))
    return tot


class StreamingChat(AnthropicChat):
    """Same client, but the request is streamed: thinking plus a whole program needs more output tokens than the
    SDK allows on a non-streaming request."""

    def _create(self, kw, extra):
        with self.client.messages.stream(**kw, extra_body=extra or None) as st:
            return st.get_final_message()


class Capped:
    """The chat client with the study-wide caps checked before every call."""

    def __init__(self, chat: AnthropicChat, total_cap: float, opus_cap: float) -> None:
        self.chat_, self.total_cap, self.opus_cap = chat, total_cap, opus_cap

    def chat(self, *a, **kw):
        if spent() >= self.total_cap:
            raise RuntimeError(f"study cap {self.total_cap} USD reached")
        if self.chat_.model == "claude-opus-5-5" and spent(model="claude-opus-5-5") >= self.opus_cap:
            raise RuntimeError(f"Opus cap {self.opus_cap} USD reached")
        return self.chat_.chat(*a, **kw)


def one(path: str, model: str, seed: int, a: argparse.Namespace) -> str:
    obj = json.loads(Path(path).read_text())
    name = Path(path).stem
    dst = Path(a.out) / f"{name}__{SHORT[model]}__s{seed}.json"
    if dst.exists():
        return f"have {dst.name}"
    run_id = f"synth_{name}_{SHORT[model]}_s{seed}{a.tag}"
    chat = StreamingChat(model, run_id=run_id, run_cap_usd=a.run_cap, effort=a.effort or None)
    t0 = time.time()

    def log(s: str) -> None:
        with _print:
            print(f"[{name} {SHORT[model]} s{seed}] {s}", flush=True)
    res = loop.synthesize(Capped(chat, a.total_cap, a.opus_cap), obj, runner=execbox.run_program, seed=seed,
                          max_iters=a.iters, max_tokens=a.max_tokens, log=log)
    res.update({"suite": name, "scenario": obj["scenario"], "stream": obj["stream"], "model": model, "seed": seed,
                "run_id": run_id, "cost_usd": round(chat.total.cost_usd, 4), "calls": chat.total.calls,
                "prompt_tokens": chat.total.prompt_tokens, "completion_tokens": chat.total.completion_tokens,
                "seconds": round(time.time() - t0, 1), "effort": a.effort})
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1))
    return (f"done {dst.name}: {res['stop']} after {len(res['iters'])} iterations, residual "
            f"{len(res.get('residual') or [])}, loc {res.get('loc')}, ${res['cost_usd']}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--suites", nargs="+", required=True)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--effort", default="")
    p.add_argument("--run-cap", type=float, default=0.30)
    p.add_argument("--total-cap", type=float, default=11.5)
    p.add_argument("--opus-cap", type=float, default=5.8)
    p.add_argument("--tag", default="")
    p.add_argument("--max-tokens", type=int, default=40000)
    p.add_argument("--out", default=str(HERE.parents[4] / "_synth" / "programs"))
    a = p.parse_args()
    files = sorted(f for g in a.suites for f in glob.glob(g))
    jobs = [(f, a.model, s) for f in files for s in a.seeds]
    print(f"{len(jobs)} syntheses; spent so far {spent():.3f} USD (opus {spent(model='claude-opus-5-5'):.3f})", flush=True)
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda j: one(*j, a), jobs):
            with _print:
                print(r, flush=True)
    print(f"spent {spent():.3f} USD (opus {spent(model='claude-opus-5-5'):.3f})")


if __name__ == "__main__":
    main()
