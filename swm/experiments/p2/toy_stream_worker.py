"""Run a toy dev stream through SWMv2 with scripted fakes, optionally killing itself mid-stream (criterion I).

    python toy_stream_worker.py ROOT --n 12 [--kill-episode 7 --kill-point mid_l2|after_save] [--digests OUT.jsonl]

``mid_l2``: SIGKILL inside episode k's L2 session, after its learner commits and before the checkpoint.
``after_save``: SIGKILL right after episode k's checkpoint. Mechanics only, not evidence.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor  # noqa: E402
from swm2.envs.toy import ToyShopDev  # noqa: E402


class KillingL2(ScriptedL2):
    def __init__(self, kill_episode: int | None) -> None:
        super().__init__()
        self.kill_episode = kill_episode

    def chat(self, messages, **kw):
        text = str(next((m.get("content", "") for m in messages if m.get("role") == "user"), ""))
        m = re.search(r"## Episode \S+:ep(\d+)", text)
        if self.kill_episode and m and int(m.group(1)) == self.kill_episode and len(messages) > 2:
            os.kill(os.getpid(), signal.SIGKILL)  # after the first turn's tool calls were committed
        return super().chat(messages, **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--l3-every", type=int, default=5)
    ap.add_argument("--kill-episode", type=int, default=0)
    ap.add_argument("--kill-point", default="mid_l2", choices=["mid_l2", "after_save"])
    ap.add_argument("--digests", default="")
    a = ap.parse_args(argv)
    dev = ToyShopDev(n_tasks=a.n, seed=a.seed)
    root = Path(a.root)
    kw = dict(executor_llm=ScriptedToyExecutor(), learner_llm=KillingL2(a.kill_episode if a.kill_point == "mid_l2"
                                                                         else None), l1_llm=ScriptedL1())
    swm = SWMv2.load(root, **kw) if (root / "ckpt" / "state.json").exists() else \
        SWMv2(root, SWMConfig(engine="E4", l3_every=a.l3_every), **kw)
    if a.digests:
        with open(a.digests, "a") as f:
            f.write(json.dumps({"event": "start", "resumed": swm.resumed, "pos": swm.state["stream"].get("toy", 0),
                                "digests": swm.digests()}) + "\n")
    refs = dev.task_refs()[: a.n]
    start = int(swm.state["stream"].get("toy", 0))
    for pos in range(start, len(refs)):
        swm.run_stream(dev, refs[: pos + 1], stream="toy")
        if a.digests:
            with open(a.digests, "a") as f:
                f.write(json.dumps({"event": "saved", "pos": pos + 1, "digests": swm.digests()}) + "\n")
        if a.kill_point == "after_save" and a.kill_episode and pos + 1 == a.kill_episode:
            os.kill(os.getpid(), signal.SIGKILL)
    swm.close()  # stop the world model's program sandbox worker, if one was started
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
