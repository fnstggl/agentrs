"""Reconstruct frozen graphs and aggregate outcomes by independent history."""
import json,sys
from pathlib import Path
import numpy as np
from .value_panel import MODES
from .coordinate_trial import host
from .coordinate_fit import practice
from .graph import check
from .coordinates import synthesize
from .coordinate_panel import pick
PRIMARY=('three','switch','majority')


def audit(s):
    h=s['h']
    U,X,E=map(lambda k:np.array(s[k]),('raw','basis','edges'))
    _,goals,z=host(h,s['words'])
    goals.update(keep=U[:,0],invert=1-U[:,0])
    Y=practice(z,np.random.default_rng([h,203]),96,True)
    check(len(s['records'])==12)
    results=[]
    for t in s['records']:
        p=t['paths']
        truth=goals[t['kind']]
        check(set(p)==set(MODES))
        held=set(range(64))
        out={'kind':t['kind']}
        for name,a in p.items():
            rows=a['rows']
            check(len(rows)==len(set(i for i,b in rows))==32)
            check(rows[:8]==p['live']['rows'][:8])
            check(all(truth[i]==y for i,y in rows))
            held-={i for i,y in rows}
            out['moves_'+name]=sum(len(s['words'][i]) for i,y in rows)
            out['cpu_'+name]=a['cpu']
            if name in ('live','mixture','cut'):
                check([i for i,b in rows[8:16]]==[e['x'] for e in a['trace']])
                for i,event in enumerate(a['trace'],8):
                    if name=='mixture':
                        continue
                    for b in range(2):
                        r,u=pick([U,X],rows[:i]+[[event['x'],b]])
                        check(event['plans'][b]==[r,list(u)])
        frozen={}
        idx=sorted(held)
        out['held']=len(idx)
        check(len(idx)>0)
        for m in ('16','32'):
            arms=t['scores'][m]['arms']
            for name,a in arms.items():
                rows=p[name if name in p else 'live']['rows'][:int(m)]
                B=[U,X][a['basis']]
                use=a['use']
                groups=np.zeros(len(B),int)
                for k in reversed(use):
                    groups=2*groups+B[:,k]
                head=[]
                for ix in range(1<<len(use)):
                    labels=[b for i,b in rows if groups[i]==ix]
                    head.append(int(sum(labels)*2>len(labels)))
                check(a['head']==head)
                acc=np.array(head)[groups]==truth
                check(acc.mean()==a['score'])
                out[name+m]=a['score']
                out['held_'+name+m]=float(acc[idx].mean())
                g=synthesize(E,B,use,head)
                artifact=json.loads(g.dump())
                artifact['nodes'][artifact['out']][2]=[]
                if m=='16':
                    frozen[name]=artifact
                elif name!='restart':
                    check(frozen[name]==artifact)
            check(arms['live']==arms['restore'])
            check(arms['remove']['use']==arms['live']['use'][1:])
            rows=p['live']['rows'][:int(m)]
            K=(1+(Y*2.-1)@(Y*2.-1).T/Y.shape[1])**2
            i,y=np.array(rows).T
            correct=(K[:,i]@np.linalg.solve(K[i][:,i]+.001*np.eye(len(i)),2*y-1)>0)==truth
            check(correct.mean()==t['scores'][m]['kernel'])
            out['kernel'+m]=float(correct.mean())
            out['held_kernel'+m]=float(correct[idx].mean())
        results.append(out)
    return results


def read(path):
    series=[]
    for h in range(88201,88217):
        raw=json.loads((Path(path)/f'{h}.json').read_text())
        check(raw['h']==h)
        series.append(audit(raw))
    draws=np.random.default_rng(882).integers(16,size=(20000,16))
    def stat(a):
        lo,hi=np.quantile(a[draws].mean(1),[.025,.975])
        return [round(float(x),8) for x in (a.mean(),lo,hi,a.min())]
    records={}
    for kind in ('primary',*PRIMARY,'keep','invert','unrelated'):
        rows=[[q for q in history if (q['kind'] in PRIMARY if kind=='primary' else q['kind']==kind)] for history in series]
        check(all(len(r)==(6 if kind=='primary' else 2) for r in rows))
        get=lambda name:np.array([np.mean([q[name] for q in r]) for r in rows])
        stats={key:stat(get(key)) for key in rows[0][0] if key!='kind'}
        for m in ('16','32'):
            for p in ('','held_'):
                for arm in (*MODES[1:],'kernel','restart','remove','restore'):
                    k=p+arm+m
                    stats['gain_'+k]=stat(get(p+'live'+m)-get(k))
        records[kind]=stats
    return records


if __name__=='__main__':
    print(json.dumps(read(sys.argv[1]),separators=(',',':')))
