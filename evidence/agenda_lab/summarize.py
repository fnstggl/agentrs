import json,sys
from count import fixed
from feasibility import practice
from core import run
from collections import Counter
def main():
    orig={(r['seed'],r['d']):r for r in map(json.loads,open('prep.jsonl'))}
    trial=list(map(json.loads,open('inv.jsonl')))
    assert [(r['seed'],r['d']) for r in trial]==[(i,d) for i in range(7200,7206) for d in (3,5,6)]
    for r in trial:
        p,x,y=practice(r['seed'],r['d'])
        for name,a in r['arms'].items():
            assert a['grade']==(run(fixed(a['g']),x)[32:]==y[32:]).sum()
    for d in [3,5,6,0]:
        group=[r for r in trial if not d or r['d']==d]
        for name,k in zip(group[0]['arms'],['short','continue','restart','full','error']):
            rows=[r['arms'][name] for r in group]
            old=[orig[r['seed'],r['d']]['arms'][k] for r in group]
            print(d,name,'hits',sum(t['grade'] for t in rows),'perfect',sum(t['grade']==128 for t in rows),
                  'covered',sum(t['covered'] for t in rows),'matched',sum(t['matches']>0 for t in rows),
                  'cpu',round(sum(t['work']['total'] for t in rows),3),'old',k,sum(t['grade'] for t in old))
    print('same locks',sum(t['arms']['live']['g']==t['arms']['pooled']['g'] for t in trial))
if __name__=='__main__':main()
