"""No fitting code or graph VM imported. Evaluate logs by state traversal."""
import sys,json
from pathlib import Path
from collections import Counter
from random import Random
import numpy as np
from .signal_world import host,words

KINDS=('inhibit','unequal','switch','keep','invert')
def check(b):
    if not b: raise ValueError('audit failed')

def last(g,w):
    s=0
    for a in w: s=g[s][a]
    return s

def audit(h,row):
    i,k=row['i'],row['k']
    ask=host(h,i,k)
    a,o,d,test=words(h,i)
    w=a+o+d
    check(len(set(w+test))==len(w+test))
    labels=list(map(ask,test))
    check(list(map(ask,d))==row['late'])
    for p,q in [('idx','y'),('alt','ay'),('blind','by')]:
        check(row[p][:8]==list(range(8)) and len(set(row[p]))==len(row[p])==16)
        check(all(0<=j<56 for j in row[p]))
        check([ask(w[j]) for j in row[p]]==row[q])
    check(row['blind']==list(range(16)) and [e[0] for e in row['trace']]==row['idx'][8:])
    log=row['log']
    g=log['16']['live']['g']
    out={'states':len(g),'distinct':row['unique'],'options':row['options'],'support':row['count'],
         'positive':sum(labels)/len(test),'path_change':int(row['alt']!=row['idx'])}
    pred={}
    for cap,arms in log.items():
        for name,item in arms.items():
            z=item['g']
            if name not in ('cold','library'): check(z==log['16'][name]['g'])
            check(len(z)<=8)
            ps={'shortcut':'alt','blind':'blind'}.get(name,'idx')
            files=[w[j] for j in row[ps]]+d[:int(cap)-16]
            counts=[Counter() for _ in z]
            for t in files: counts[last(z,t)][ask(t)]+=1
            head=[int(x[1]>x[0]) for x in counts]
            check(head==item['head'])
            prediction=[head[last(z,t)] for t in test]
            hit=sum(y==p for y,p in zip(labels,prediction))
            check(hit==item['correct'])
            if name=='live': pred[cap]=prediction
            out[name+cap]=hit/96
            out['vs_'+name+cap]=(arms['live']['correct']-hit)/96
        check(arms['restore']==arms['live'])
        s,u,v=row['edge']
        cut=[r[:] for r in arms['cut']['g']]
        check(cut[s][u]!=v)
        cut[s][u]=v
        check(cut==g)
    check(log['16']['cold']==log['16']['live'])
    out['up']=sum(x<y for x,y in zip(pred['16'],pred['32']))
    out['down']=sum(x>y for x,y in zip(pred['16'],pred['32']))
    out['fixed']=sum(x!=t and y==t for x,y,t in zip(pred['16'],pred['32'],labels))
    out['lost']=out['up']+out['down']-out['fixed']
    out['extra']=out['live32']-out['live16']
    # Even a privileged reader cannot fix two outputs sharing the same state.
    score=[Counter() for _ in g]
    for t,y in zip(test,labels): score[last(g,t)][y]+=1
    out['unavoidable']=sum(min(c[0],c[1]) for c in score)
    out['error32']=96-log['32']['live']['correct']
    return out

def read(path):
    hist=[]
    totals=Counter()
    for h in range(89701,89717):
        r=json.loads((Path(path)/f'{h}.json').read_text())
        check(h==r['h'] and [(j['i'],j['k']) for j in r['jobs']]==[(i,k) for i in (100,101) for k in KINDS])
        hist.append([(t['k'],audit(h,t)) for t in r['jobs']])
        for key in ('parent','child','elapsed'): totals[key]+=r[key]
        totals['practice']+=r['policy']['cpu']
        totals['queries']+=r['policy']['queries']
        totals['compiled']+=sum(t['unique'] for t in r['jobs'])
    draws=np.random.default_rng(897).integers(16,size=(20000,16))
    def summary(keys):
        cases=[[x for k,x in group if k in keys] for group in hist]
        result={}
        for name in cases[0][0]:
            vals=np.array([[x[name] for x in group] for group in cases])
            points=vals.mean(1)
            if name in ('up','down','fixed','lost','error32','unavoidable'):
                result[name]=int(vals.sum())
            else:
                result[name]=[round(float(f),8) for f in (points.mean(),*np.quantile(points[draws].mean(1),[.025,.975]),points.min())]
        return result
    reports={k:summary([k]) for k in KINDS}
    reports['primary']=summary(KINDS[:2])
    credit=all(reports['primary']['vs_'+arm+'32'][1]>0 for arm in ('early','shortcut','forecast'))
    return dict(totals=totals,credit=credit,groups=reports)
if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
