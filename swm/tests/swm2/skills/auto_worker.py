"""A stream on the fake AutomationBench world through SWMv2 with automatic skill acquisition (fakes only). After
``--after`` checkpointed episodes it arms the acquisition job's kill switch (SWM_SKILLS_AUTO_KILL_AT), so the next
episode's job is SIGKILLed right after that step's durable write. Run again without ``--kill-at`` to finish."""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import auto_helpers as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--kill-at", default="")
ap.add_argument("--after", type=int, default=1)
a = ap.parse_args()
H.install_instances()
root = Path(a.root)
dev = H.FakeABDev(H.MAIL_REFS[: a.n])
swm = H.ab_system(root, dev, load=(root / "ckpt" / "state.json").exists())
refs = dev.task_refs()
for pos in range(int(swm.state["stream"].get("fab", 0)), len(refs)):
    if a.kill_at and pos == a.after:
        os.environ["SWM_SKILLS_AUTO_KILL_AT"] = a.kill_at
    swm.run_stream(dev, refs[: pos + 1], stream="fab")
lib = swm.skills.library
print(json.dumps({"n_episodes": swm.state["n_episodes"], "auto": swm.skills.auto.status(),
                  "records": sorted((r.record_id, r.status, r.digest, r.contract_digest) for r in lib.records()),
                  "admitted": sorted(r.record_id for r in lib.admitted()), "digest": swm.skills.digest()}))
swm.close()
