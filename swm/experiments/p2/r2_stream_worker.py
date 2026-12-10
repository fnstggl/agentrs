"""Criterion I, round 2: run one SWMv2 stream (AB dev or toy), optionally SIGKILLing itself inside the L2 session of
episode k, after that session's first learner turn (its tool calls committed, no checkpoint yet).

    python r2_stream_worker.py ROOT --env ab --llm live --refs '["marketing.x", ...]' --digests OUT.jsonl \\
        --run-id p2acc_live_IR2_<date> --cap 0.20 --total-cap 12.00 --run-tag R2 [--kill-episode 5]

The same command without ``--kill-episode`` resumes the stream from its last checkpoint. Live calls go through
``swm.llm.LLMClient`` (ds-flash, thinking off) with the run id and cap, under the acceptance harness's guard
(per-run cap, total cap over round-2 run ids, no call in DeepSeek peak hours).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import acceptance as acc  # noqa: E402  (pins the ledger and the source path before swm is imported)

from swm2.core import SWMv2  # noqa: E402


class KillInL2:
    """Learner-LLM wrapper: SIGKILL when the L2 session of episode ``k`` asks for its second turn."""

    def __init__(self, llm, k: int, log: Path | None) -> None:
        self.llm, self.k, self.log = llm, k, log
        self.alias = getattr(llm, "alias", "learner")

    def chat(self, messages, **kw):
        text = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        m = re.search(r"## Episode \S+:ep(\d+)", text)
        if self.k and m and int(m.group(1)) == self.k and len(messages) > 2:
            if self.log is not None:
                with open(self.log, "a") as f:
                    f.write(json.dumps({"event": "kill", "episode": f"ep{self.k:04d}"}) + "\n")
            os.kill(os.getpid(), signal.SIGKILL)
        return self.llm.chat(messages, **kw)

    def __getattr__(self, name):
        return getattr(self.llm, name)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--env", default="ab", choices=["ab", "toy"])
    ap.add_argument("--llm", default="fake", choices=["fake", "live"])
    ap.add_argument("--refs", required=True, help="JSON list of task refs, in stream order")
    ap.add_argument("--digests", required=True)
    ap.add_argument("--kill-episode", type=int, default=0)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--cap", type=float, default=0.05)
    ap.add_argument("--total-cap", type=float, default=12.0)
    ap.add_argument("--run-tag", default="R2")
    ap.add_argument("--write-policy", default="enforce")
    a = ap.parse_args(argv)
    refs = json.loads(a.refs)
    acc.ARGS = argparse.Namespace(live_cap=a.cap, total_cap=a.total_cap, allow_peak=False, reps=1, workers=1,
                                  max_turns=None, max_actions=None, write_policy=a.write_policy, from_root="",
                                  resume=False, probes=2)
    m = re.fullmatch(acc.LIVE_PREFIX + r"I" + re.escape(a.run_tag) + r"_(\d{8})", a.run_id) if a.run_id else None
    acc.RUN_TAG, acc.RUN_DATE = a.run_tag, (m.group(1) if m else "00000000")
    s = acc.Setup(a.env, a.llm, len(refs), 0, refs[0].split(".", 1)[0] if a.env == "ab" else "toy", HERE.parent)
    if a.env == "ab":
        from swm2.envs.ab import ABDev
        dev = ABDev(list(refs))
    else:
        from swm2.envs.toy import ToyShopDev
        dev = ToyShopDev(n_tasks=len(refs) + 2, seed=0)
    kw = acc.make_llms(s, "I")
    if a.run_id and a.llm == "live" and kw["executor_llm"].g.run_id != a.run_id:
        raise SystemExit(f"run id mismatch: {kw['executor_llm'].g.run_id} != {a.run_id}")
    dg = Path(a.digests)
    kw["learner_llm"] = KillInL2(kw["learner_llm"], a.kill_episode, dg)
    kw["l1_llm"] = kw["learner_llm"]
    root = Path(a.root)
    swm = SWMv2.load(root, **kw) if (root / "ckpt" / "state.json").exists() else SWMv2(root, acc.config(s), **kw)
    with open(dg, "a") as f:
        f.write(json.dumps({"event": "start", "resumed": swm.resumed, "pos": swm.state["stream"].get("I", 0),
                            "digests": swm.digests()}) + "\n")
    start = int(swm.state["stream"].get("I", 0))
    for pos in range(start, len(refs)):
        swm.run_stream(dev, refs[: pos + 1], stream="I")
        with open(dg, "a") as f:
            f.write(json.dumps({"event": "saved", "pos": pos + 1, "digests": swm.digests()}) + "\n")
        if acc.stopped("I"):
            with open(dg, "a") as f:
                f.write(json.dumps({"event": "stopped", "why": acc.stopped("I")}) + "\n")
            break
    swm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
