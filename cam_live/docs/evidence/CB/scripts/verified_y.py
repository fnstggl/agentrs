"""How much verified-progress evidence did the measured runs produce? Per objective: decisions, decisions whose
verified progress is final, non-zero ones, their values (reward.inner.verified_progress on the stored records)."""
import glob, json, os, sys, collections
from cam_live.credit.replay import SqliteExperienceStore
from cam_live.reward.inner import verified_progress
out = {}
for run in sys.argv[2:]:
    p = os.path.join(run, "agent", "learner", "experience.sqlite")
    if not os.path.exists(p):
        continue
    st = SqliteExperienceStore(p, durable=False)
    by = collections.defaultdict(list)
    for r in st.all():
        if r.decision is None:
            continue
        by[r.objective_id].append(verified_progress(r))
    out[os.path.relpath(run, "/workspace/camlive/runs/cam_live/cb")] = {
        oid: {"decisions": len(v), "final": sum(1 for y in v if y is not None),
              "nonzero": sum(1 for y in v if y not in (None, 0.0)),
              "values": [round(y, 3) for y in v if y not in (None, 0.0)][:10]} for oid, v in by.items()}
    st.close()
json.dump(out, open(sys.argv[1], "w"), indent=1)
for run, v in out.items():
    for oid, x in v.items():
        print(run, oid, x)
