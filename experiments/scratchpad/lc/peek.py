import json, sys
for p in sys.argv[1:]:
    rows=[json.loads(x) for x in open(p)]
    out=[]
    for k in sorted(set(r['obj'] for r in rows)):
        rr=[r for r in rows if r['obj']==k]
        au=[r['eval']['q_auc'] for r in rr if r['eval']['q_auc'] is not None]
        noop=sum(r['fc']=='noop' for r in rr)
        out.append("o%d auc=%.2f mg=%.3f sh=%.1f T=%d noop=%d beta=%.1f" % (k, sum(au)/max(1,len(au)), sum(r['eval']['mass_good'] for r in rr)/len(rr), sum(r['reward'] for r in rr), len(rr), noop, sum(r['beta'] for r in rr)/len(rr)))
    print(p.split('/')[-3:-1]); print("  " + "\n  ".join(out))
