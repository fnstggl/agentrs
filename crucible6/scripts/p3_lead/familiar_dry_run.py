import sys, collections
C6 = sys.argv[1]
sys.path[:0] = [C6 + "/src", C6 + "/experiments/discovery/phase3"]
import phase3_driver as D
from crucible6.discovery.start_moved import start_moved_set
ctx = D.Ctx(smoke=False)
_, ws, _ = D.load_train_set(ctx)
recs = D.load_train_records(ctx)
old = sorted(sum(([i for i, r in enumerate(recs) if r["mtype"] == t][:ctx.familiar_per_type] for t in D.PR.TYPES), []))
idx, skipped = D._familiar(recs, ctx.familiar_per_type, ws)
fam = ws.subset(idx)
sm, _, moves = start_moved_set(fam, [recs[i] for i in idx])
print("familiar", len(idx), "per type", dict(collections.Counter(recs[i]["mtype"] for i in idx)))
print("skipped_unmovable", skipped, "replaced by", sorted(set(idx) - set(old)))
print("start-moved built:", len(sm), "content", sm.content_sha256()[:16], "familiar content", fam.content_sha256()[:16])
