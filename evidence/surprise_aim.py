"""Secondary checks of pre-measurement forecasts. Raw squared deviations, no Gaussian assumption."""
from audit_aim import ARMS, read, verify, np, json

def describe(d):
    verify(d)
    out={}
    for j,name in enumerate(('aligned','curved')):
        out[name]={}
        for k in ARMS:
            rows=[h['tests'][j][k] for h in d]
            e=np.array([[(q['reply']-q['mu'])**2 for q in r['trace']] for r in rows])
            uncertainty=np.array([[q['variance']+.03**2 for q in r['trace']] for r in rows])
            over=e>9*uncertainty
            early=(uncertainty<.002)&(e>.01)
            net=np.array([r['twelve']-r['eight'] for r in rows])
            def harm(s):
                return [int(s.sum()),int((net[s]>0).sum()),float(net[s].mean()) if s.any() else None]
            out[name][k]=dict(mean_error=e.mean(),mean_spread=uncertainty.mean(),discrepancies=int(over.sum()),
                 by_lot=over.sum(0).tolist(),tiny_spread_big_miss=int(early.sum()), by_problem=harm(over.any(1)),
                 rest=harm(~over.any(1)),mean_value=sum(q['projected'] for r in rows for q in r['trace'])/len(rows),
                 max_gap=int(92400+np.argmax(net)))
    return out

if __name__=='__main__':
    print(json.dumps(describe(read()),indent=1,allow_nan=False))
