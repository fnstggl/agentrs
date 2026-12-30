"""Read only after acquisition. Enumerate the known-family oracle as an upper bound."""
from pathlib import Path
import json,sys
from itertools import product
import numpy as np
from .graph import check
from .rack_bound import ceiling
from .worlds.rack import device


def possibilities(h):
    base=np.array(device(h,0,'keep')['graph']).T
    sides=[a for a,c in enumerate(base) if len(set(c))==64]
    check(len(sides)==2)
    tables=[v.reshape(1,-1) for v in base]
    for a in sides:
        alts=[base[a]]
        wires=[]
        for i in range(6):
            x=(base[a]>>i)&1
            for j in range(6):
                y=(np.arange(64)>>j)&1
                if np.array_equal(x,y):
                    continue
                keep=base[a]&~(1<<i)
                wires.append(keep|(y<<i))
                for b in (y,1-y):
                    for bit in (x&b,x|b,x^b):
                        alts.append(keep|(bit<<i))
        tables[a]=np.array(alts+wires)
        check(len(np.unique(tables[a],axis=0))==211)
    def pool(variant):
        if variant=='double':
            u=np.arange(1,181)
            return np.repeat(u,180),np.tile(u,180)
        u=np.arange(181,211) if variant=='wire' else np.arange(1,181)
        z=np.zeros(len(u),int)
        return np.r_[z,u],np.r_[u,z]
    def observe(u,v,word):
        state=np.zeros(len(u),int)
        ids=[0]*4
        ids[sides[0]],ids[sides[1]]=u,v
        for c in word:
            state=tables[c][ids[c],state]
        return state>>5
    def follow(r):
        u,v=pool(r['kind'])
        o={}
        code=np.zeros(len(u),int)
        for i,(w,y) in enumerate(r['words'],1):
            col=observe(u,v,w)
            if i<=8:
                code=code*2+col
                if i==8:
                    cells=np.unique(code,return_counts=True)[1]
                    o.update(bins=len(cells),largest=int(cells.max()),
                             ceiling=float(np.minimum(cells,256).sum()/len(code)))
                    bits=sum(row[1]<<(7-t) for t,row in enumerate(r['words'][:8]))
                    keep=code==bits
                    u,v=u[keep],v[keep]
            else:
                u,v=u[col==y],v[col==y]
            if i in (8,16,32):
                check(len(u)>0)
                o[str(i)]=len(u)
        return o
    return follow


def compare(root):
    trials=[]
    costs={}
    for h in range(85201,85209):
        oracle=possibilities(h)
        arms=[]
        for p in ('old','new'):
            f=Path(root)/p
            with open(f/f'{h}.jsonl') as f1,open(f/f'{h}.check') as f2:
                head,*rs,bill=map(json.loads,f1)
                gs=list(map(json.loads,f2))
            check(len(rs)==len(gs)==36 and head['h']==h)
            arms.append((head,rs,gs))
            costs.setdefault(p,[]).append(dict(index_s=head['index_s'],index_bytes=head['bytes'],
               fit_s=sum(z['fit_s'] for r in rs for k in r['read'].values() for z in k['arms'].values()),
               restart_s=sum(r['read'][k]['restart_s'] for r in rs for k in ['16','32']),
               acquisition_s=sum(r['acquisition_s'] for r in rs if r['live']),
               steps=sum(r['acquisition_steps'] for r in rs if r['live']),
               moves=sum(r['words_steps'] for r in rs if r['live']),**bill))
        check(all(arms[0][0][k]==arms[1][0][k] for k in ('raw','source','train','blind')))
        for i in range(0,36,2):
            old,new=[a[1][i] for a in arms]
            check([len(w) for w,y in old['words'][:8]]==[len(w) for w,y in new['words'][:8]])
            check(old['words'][16:]==new['words'][16:])
            trial=dict(h=h,j=old['j'],kind=old['kind'])
            for p,(head,rs,gs) in zip(('old','new'),arms):
                r,g,b=rs[i],gs[i],gs[i+1]
                check(all(all(rec[k]==v for k,v in trial.items() if k in ('h','j','kind')) for rec in (r,g,b,rs[i+1])))
                check(r['live'] and g['live'] and not b['live'])
                check(r['words'][:8]==rs[i+1]['words'][:8])
                check([w for w,y in r['words'][:8]]==head['plans'][r['j']])
                data={}
                if r['kind'] in ('wire','interaction','double'):
                    data=oracle(r)
                    if p=='old' and r['kind']=='double':
                        check(data['ceiling']==ceiling(h,r['words'][:8])['possible']/32400)
                data['chosen']=int(g['counts']['16']['selected'])
                data['simpler']=int(not g['counts']['16']['top_possible'])
                for k in ('16','32'):
                    for name,(correct,exact) in g[k].items():
                        data[name+k]=correct/128
                        data[name+k+'exact']=exact
                    data['blind'+k]=b[k]['online'][0]/128
                    data['remaining'+k]=g['counts'][k]['count']
                    check(g[k]['online']==g[k]['restore'])
                    check(k=='32' or g[k]['online']==g[k]['restart'])
                data['wrong_head']=int(data['chosen'] and not data['online16exact'])
                if '16' in data:
                    data['identified']=int(data['16']==1)
                    data['lost_after_unique']=int(data['identified'] and not data['chosen'])
                trial[p]=data
            trials.append(trial)
    draws=np.random.default_rng(852).integers(8,size=(20000,8))
    out={}
    for name in sorted(set(t['kind'] for t in trials)):
        group=[t for t in trials if t['kind']==name]
        check(len(group)==24)
        def values(arm,key):
            return np.array([t[arm][key] for t in group]).reshape(8,3).mean(1)
        def stats(a,b):
            lo,hi=np.quantile((a-b)[draws].mean(1),[.025,.975])
            return [round(float(x),7) for x in (a.mean(),b.mean(),(a-b).mean(),lo,hi,a.min())]
        result={k:stats(values('new',k),values('old',k)) for k in group[0]['old']}
        for k in ('16','32'):
            for ref in ('cut','restart','library','blind','frozen','replay8','random'):
                result['online minus '+ref+k]=stats(values('new','online'+k),values('new',ref+k))
        for key in ('online16exact','online16'):
            # Post-hoc paired sensitivity only. Requires symmetry under the null.
            diff=values('new',key)-values('old',key)
            result['sign_flip_'+key]=sum(abs(np.dot(diff,p))>=abs(diff.sum())-1e-12
                for p in product((-1,1),repeat=8))/256
        out[name]=result
    print(json.dumps(dict(summaries=out,cost=costs,rows=trials if '--rows' in sys.argv else []),indent=1))


if __name__=='__main__':
    compare(sys.argv[1])
