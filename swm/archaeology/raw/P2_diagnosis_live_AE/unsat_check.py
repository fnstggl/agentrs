"""Flag AB assertions that no agent action can satisfy: slack_message_exists whose 'channel' is a channel *name*
(the grader compares it with the stored channel id, which the API always resolves). Diagnosis only."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
from swm2.envs.ab import ABDev
from swm.adapters.automationbench import ABEnv
dev = ABDev(refs=[])
cache = {}
out = {}
for p in sorted(glob.glob(os.path.join(HERE, "out", "replay", "*.json"))):
    r = json.load(open(p))
    ref = r["ref"]
    if ref not in cache:
        env = ABEnv(dev.row(ref)["info"])
        cache[ref] = {c.id for c in env.world.slack.channels}
    ids = cache[ref]
    uns = [a for a in r["assertions"] if not a.get("excluded") and a["type"] == "slack_message_exists"
           and a["params"].get("channel") and a["params"]["channel"] not in ids]
    out[f"{r['run']}__{r['episode']}"] = {"ref": ref, "unsat_scored": len(uns), "unsat_failed": sum(1 for a in uns if not a["passed"]),
                                          "scored": sum(1 for a in r["assertions"] if not a.get("excluded"))}
json.dump(out, open(os.path.join(HERE, "unsat_assertions.json"), "w"), indent=1)
refs = sorted({v["ref"] for v in out.values() if v["unsat_scored"]})
print("tasks with an unsatisfiable scored assertion:", len(refs), refs)
for k, v in out.items():
    if v["unsat_scored"]:
        print(k, v)
