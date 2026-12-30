import json,numpy as np
from collections import Counter
from induced import frozen

R=list(map(json.loads,open('records.jsonl')))[2:]
V=list(map(json.loads,open('replays.jsonl')))
assert len(R)==144 and len(V)==72
P=sorted(frozen())
def total(rows,n,k):
    return np.sum([r['counts'][str(n)][k] for r in rows],axis=0).tolist()

for a in ['planned','split','blind','passive']:
    q=[r for r in R if r['policy']==a]
    print(a,'sums across 36. 2304 short and 4608 long')
    print('live',[total(q,n,'live') for n in (8,16,32)],'restart32',total(q,32,'restart'))
    print('int fields paid',np.sum([r['parts'] for r in q],0),'acq cpu',sum(r['acquisition_cpu'] for r in q))
    if a!='planned':
        print('planned minus',a,Counter(z['counts']['16']['live'][1]-r['counts']['16']['live'][1] for z,r in zip(chosen,q)))
        continue
    chosen=q
    assert all(r['locked']['live']==r['locked']['complete_fixed'] for r in q)
    for key in q[0]['counts']['16']:
        print(key,total(q,16,key),total(q,32,key))
    for n in (16,32):
        print('cut',n,np.sum([v['cut'] for v in V if v['n']==n],0))
    for i in range(3):
        z=[r for r in q if (r['index']%18)//6==i]
        print('metric',i,'live16',total(z,16,'live'),'restart32',total(z,32,'restart'),
              'informed16',total(z,16,'informed'),'del16',total(z,16,'deleted'),
              'no_new',total(z,16,'early'))
        print('programs',Counter(P[r['locked']['live']][:3] for r in z))
    for fee in q[0]['stop']:
        print('price',fee,np.sum([r['stop'][fee] for r in q],0))
    path=sum([r['path'] for r in q],[])
    print('forecasts',len(path),'changes',sum(k!=j for k,_,_,_,j in path),
          'forks',sum(p[2]!=p[3] for k,a,p,y,j in path))
    print('planned acquisition candidate evaluations',sum(144*(2+2*(64-t)) for t in range(8,16)))
    print('unchanged 16->32',sum(r['heads']['16']==r['heads']['32'] for r in q))
    print('same fresh program',sum(r['locked']['live']==r['fresh']['32'] for r in q))
