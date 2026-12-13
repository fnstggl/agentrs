"""Optional dev check: the world model's LLM proposer on one SLB dev stream, against enumerative proposers alone.

Pre-registered in ``PREREG_llm_proposer.md``. The LLM proposer (``swm2.wm.proposers.LLMProposer``) is called on
at most ``--max-calls`` surprise events (mispredictions of at least ``--min-bits`` bits, in stream order), after
the enumerative proposer has run on the same event. Every proposal goes through the same mechanical admission
gate; programs run only in ``swm2.sandbox``. Reported: proposals, gate passes, programs, and the prequential
metrics of both runs on the same stream.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "src"))

from llm_predictor import BudgetStop, load_stream  # noqa: E402
from swm2.wm.prequential import run_stream, summarize  # noqa: E402
from swm2.wm.proposers import EnumerativeProposer, LLMProposer  # noqa: E402


class GatedLLMProposer(LLMProposer):
    """Calls the LLM only on strong mispredictions, at most ``max_calls`` times."""

    def __init__(self, complete: Any, *, max_calls: int, min_bits: float, **kw: Any) -> None:
        super().__init__(complete, **kw)
        self.max_calls = max_calls
        self.min_bits = min_bits
        self.stopped: str | None = None
        self.proposed = 0
        self.programs = 0

    def propose_hypotheses(self, ev: Any, model: Any) -> list:
        e = ev.event
        if self.stopped or self.calls >= self.max_calls or e is None or e.kind != "mispredicted" \
                or (e.score or 0.0) < self.min_bits:
            return []
        try:
            hs = super().propose_hypotheses(ev, model)
        except BudgetStop as x:
            self.stopped = str(x)
            return []
        self.proposed += len(hs)
        self.programs += sum(1 for h in hs if h.kind == "program")
        return hs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-calls", type=int, default=40)
    ap.add_argument("--min-bits", type=float, default=2.0)
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--run-id", default="p2dev_wm_llmbase")
    ap.add_argument("--cap", type=float, default=0.15)
    ap.add_argument("--run-cap", type=float, default=0.60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from llm_predictor import LLMClientChat

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trs = load_stream(a.stream)
    t0 = time.time()
    base = run_stream(trs, reward_delay="episode")
    sb = summarize(base)
    base["model"].close()
    chat = LLMClientChat(a.model, a.run_id, a.cap, run_cap=a.run_cap, max_tokens=1500)
    llm = GatedLLMProposer(lambda prompt: chat([{"role": "user", "content": prompt}]), max_calls=a.max_calls,
                           min_bits=a.min_bits, k=4)
    res = run_stream(trs, reward_delay="episode", proposers=[EnumerativeProposer(), llm])
    sl = summarize(res)
    wm = res["model"]
    acc = [(p["proposer"], len(p.get("accepted", ())), p.get("proposed", 0), p.get("rejected", []))
           for p in wm.proposal_log if p.get("proposer") == "llm"]
    llm_hyps = [h for h in wm.hyps.values() if h.proposer == "llm"]
    used = sum(1 for r in res["slots"] for h in r["wm"]["hyps"] if h in {x.id for x in llm_hyps})
    report = {
        "stream": a.name, "n_transitions": len(trs), "seconds": round(time.time() - t0, 1),
        "llm": {"calls": llm.calls, "proposed": llm.proposed, "programs_proposed": llm.programs,
                "invalid_at_parse": llm.invalid, "parse_failures": llm.parse_failures, "stopped": llm.stopped,
                "accepted": sum(x[1] for x in acc), "gate_pass_rate": round(sum(x[1] for x in acc) /
                                                                          max(1, sum(x[2] for x in acc)), 4),
                "accepted_live_at_end": sum(1 for h in llm_hyps if h.status in ("live", "supported")),
                "accepted_programs": sum(1 for h in llm_hyps if h.kind == "program"),
                "slots_where_an_llm_hypothesis_was_among_the_top2": used,
                "rejection_reasons": sorted({str(r[1]).split(":")[0][:60] for x in acc for r in x[3]}),
                "spent_usd": round(chat.spent, 6), "tokens": dict(chat.tokens)},
        "programs": wm.summary().get("programs"),
        "enumerative_only": {"overall": sb["overall"]["wm"], "by_group": {g: v["wm"] for g, v in sb["by_group"].items()}},
        "enumerative_plus_llm": {"overall": sl["overall"]["wm"],
                                 "by_group": {g: v["wm"] for g, v in sl["by_group"].items()}},
        "llm_hypotheses": [{"id": h.id, "kind": h.kind, "status": h.status, "text": h.text()[:200],
                            "n": wm.stats[h.id].n, "c": wm.stats[h.id].c} for h in llm_hyps][:40],
    }
    wm.close()
    (out / f"{a.name}.json").write_text(json.dumps(report, indent=1, default=str))
    (out / f"{a.name}.last_prompt.txt").write_text(llm.last_prompt)
    print(json.dumps({k: report[k] for k in ("llm", "enumerative_only", "enumerative_plus_llm")}, default=str)[:3000])


if __name__ == "__main__":
    main()
