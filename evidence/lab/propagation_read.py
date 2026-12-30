"""Regrade by convolution, independently of the editor, linear fit and VM."""
import json,sys
from pathlib import Path
from .propagation_host import goals,host,KINDS
from .graph import check
import numpy as np

def predict(a,head,tests):
    # Scalar response by polynomial recurrence on each event, not register updates.
    kernel=[[0]+head[j:j+3] for j in range(0,len(head),3)]
    while len(kernel)<max(map(len,tests)):
        kernel.append([sum(b*w[c] for b,w in zip(a,kernel[-len(a):])) for c in range(4)])
    return [sum(k[c] for k,c in zip(kernel,x[::-1])) for x in tests]

def read(folder):
    groups={k:[] for k in KINDS}
    total=0.
    for s in range(89301,89317):
        z=json.loads((Path(folder)/f'{s}.json').read_text())
        total+=z['cpu']
        tests=goals(s)
        rows=z['records']
        check([r['kind'] for r in rows]==list(KINDS))
        check(rows[0]['data']['live']['trace'][0]==rows[1]['data']['live']['trace'][0])
        check(rows[4]['data']['live']['rows']==rows[6]['data']['live']['rows'])
        for r in rows:
            k=r['kind']
            ask=host(s,k)
            y=list(map(ask,tests))
            check(r['seed']==s)
            stat={}
            for name,q in r['data'].items():
                check(len(q['rows'])==len({tuple(x) for x,v in q['rows']})==32)
                check(all(ask(x)==v for x,v in q['rows']))
                for j,e in enumerate(q['trace']):
                    x=q['rows'][j+8][0]
                    check(x==[e['choice']+1]+[0]*e['size'][e['choice']])
                for n in (16,32):
                    stat[name+'_moves'+str(n)]=sum(len(x) for x,v in q['rows'][:n])
                for w,v in q['bill'].items():
                    stat[name+'_'+w]=v
            for n,arms in r['scores'].items():
                for a,p in arms.items():
                    pred=predict(p['a'],p['head'],tests)
                    check(p['correct']==sum(x==v for x,v in zip(pred,y)))
                    check(p['abs_error']==sum(abs(x-v) for x,v in zip(pred,y)))
                    stat[a+n]=p['correct']/len(tests)
                    stat[a+'_exact'+n]=int(pred==y)
                    if a in ('blind','live'):
                        check(p['a']==r['data'][a]['a'])
                    if a=='live':
                        stat['order']=len(p['a'])
                for f in ('head','a'):
                    check(arms['live'][f]==arms['restore'][f])
                for a in arms:
                    stat['diff_'+a+n]=stat['live'+n]-stat[a+n]
            groups[k].append(stat)
    samples=np.random.default_rng(893).integers(16,size=(20000,16))
    def stats(x):
        x=np.array(x)
        return [round(float(a),7) for a in [x.mean(),*np.quantile(x[samples].mean(1),[.025,.975]),x.min()]]
    return dict(cpu=total,by_case={k:{a:stats([g[a] for g in group]) for a in group[0]} for k,group in groups.items()})

if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
