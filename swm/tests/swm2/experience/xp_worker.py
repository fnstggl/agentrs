"""Toy stream through SWMv2 with scripted fakes; after ``--after`` checkpointed episodes it arms the experience
pipeline's kill switch (SWM_XP_KILL_AT), so the next episode is SIGKILLed at that step boundary."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.core.fakes import ScriptedL1, ScriptedL2, ScriptedToyExecutor  # noqa: E402
from swm2.envs.toy import ToyShopDev  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--n", type=int, default=4)
ap.add_argument("--kill-at", default="")
ap.add_argument("--after", type=int, default=2)
ap.add_argument("--recover-orphans", action="store_true")
a = ap.parse_args()
root = Path(a.root)
dev = ToyShopDev(n_tasks=a.n, seed=0)
cfg = SWMConfig(engine="E4", l3_every=0, experience_recover_orphans=a.recover_orphans)
kw = dict(executor_llm=ScriptedToyExecutor(), learner_llm=ScriptedL2(), l1_llm=ScriptedL1())
swm = SWMv2.load(root, config=cfg, **kw) if (root / "ckpt" / "state.json").exists() else SWMv2(root, cfg, **kw)
refs = dev.task_refs()[: a.n]
for pos in range(int(swm.state["stream"].get("toy", 0)), len(refs)):
    if a.kill_at and pos == a.after:
        os.environ["SWM_XP_KILL_AT"] = a.kill_at
    swm.run_stream(dev, refs[: pos + 1], stream="toy")
print(json.dumps({"n_episodes": swm.state["n_episodes"], "status": swm.experience.status()}))
swm.close()
