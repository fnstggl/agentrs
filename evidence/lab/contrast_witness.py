"""Post-hoc identifiability check. No new host calls or buyer decisions."""
from pathlib import Path
from .graph import check
from .contrast import deploy
import sys,json

def check_cases(root):
    report=[]
    for seed in range(89401,89417):
        z=json.loads((Path(root)/f'{seed}.json').read_text())
        t=next(p for p in z['records'] if p['kind']=='delay')
        early=t['jobs']['16']['scores']['live']['g']
        late=t['jobs']['32']['scores']['restart']['g']
        rows=t['rows']['live']
        check(early==[[0]*4,[]] and late==[[0,1,0,0],[]])
        def predict(g):
            p,h=deploy(g,rows[:16])
            return h,[p.run(x+[0])[-1] for x,y in rows]
        h,v=predict(early)
        h2,w=predict(late)
        y=[b for x,b in rows]
        check(h==h2 and w==y and v[:16]==y[:16])
        x=[1,0,0,0,0]
        i=next(j for j,(q,b) in enumerate(rows) if q==x)
        check(i>=16 and v[i]!=w[i])
        # Four pulse measurements on each event fix all prices but provide
        # no successive window of length five to identify the recurrence.
        lengths=[[len(q) for q,b in rows[:16] if q and q[0]==c and not any(q[1:])] for c in (1,2,3)]
        check(lengths==[[1,2,3,4]]*3)
        report.append(dict(seed=seed,early=early,late=late,head=h,word=x,
            reading=i+1,early_prediction=v[i],late_prediction=w[i],observed=y[i],
            early_late_misses=sum(u!=b for u,b in zip(v[16:],y[16:]))))
    return report

if __name__=='__main__':
    print(json.dumps(check_cases(sys.argv[1]),separators=(',',':')))
