"""Check all replies, recompute fresh output weights and grade previously unseen states."""
import json,sys
from pathlib import Path
import numpy as np
from .coordinate_trial import host
from .graph import check,Program
from .coordinates import synthesize
from .coordinate_fit import practice

PRIMARY=('three','switch','majority')
ARMS=('live','blind','raw','ica','scrambled','union_kernel','restart','cut','restore')


def audit(s):
    h=s['h']
    raw,X,A,Y,e=map(lambda k:np.array(s[k]),('raw','basis','ica','history','edges'))
    _,targets,z=host(h,s['words'])
    targets.update(keep=raw[:,0],invert=1-raw[:,0])
    check(np.array_equal(Y,practice(z,np.random.default_rng([h,203]),96,True)))
    check(all(int(t.sum()) not in (0,32,64) for t in Y.T))
    for a in [raw,X,A]:
        check(len(set(map(tuple,a)))==64)
    S=X[np.random.default_rng([h,86]).permutation(len(X))]
    check({(v['kind'],v['j']) for v in s['cases']}=={(k,j) for k in targets for j in range(2)} and len(s['cases'])==18)
    out=[]
    for r in s['cases']:
        y=targets[r['kind']]
        live,blind=r['rows'],r['blind']
        check(live[:8]==blind[:8] and [t[0] for t in r['trace']]==[x for x,v in live[8:16]])
        for rows in (live,blind):
            check(len(set(i for i,v in rows))==len(rows)==32 and all(int(y[i])==v for i,v in rows))
        # Same grading set for all arms, excluding all 32 observations of BOTH buyers.
        unseen=np.array(sorted(set(range(64))-{i for i,v in live+blind}))
        check(len(unseen)>0)
        q=dict(j=r['j'],kind=r['kind'],unseen=len(unseen))
        for key,rows in [('active',live),('precommit',blind)]:
            q[key+'_moves']=sum(len(s['words'][i]) for i,v in rows)
        frozen={}
        for n in (16,32):
            arms=r['cap'][str(n)]['arms']
            check(arms['restore']==arms['live'])
            check(arms['cut']['use']==arms['live']['use'][1:])
            if n==16:
                check(arms['live']==arms['restart'])
            for name,v in arms.items():
                data=(blind if name=='blind' else live)[:n]
                basis=raw if v['basis']==0 else {'ica':A,'scrambled':S}.get(name,X)
                use=v['use']
                groups=np.array([sum(int(row[j])<<i for i,j in enumerate(use)) for row in basis])
                answers=[]
                for leaf in range(1<<len(use)):
                    hits=[b for x,b in data if groups[x]==leaf]
                    answers.append(int(sum(hits)*2>len(hits)))
                check(answers==v['head'])
                g=synthesize(e,basis,use,answers)
                g0=json.loads(g.dump())
                g0['nodes'][g0['out']][2]=[]
                if n==16:
                    frozen[name]=g0
                elif name!='restart':
                    check(g0==frozen[name])
                success=np.array(answers)[groups]==y
                check(float(success.mean())==v['score'])
                q[name+str(n)]=v['score']
                q['held_'+name+str(n)]=float(success[unseen].mean())
            # Recalculate exact frozen quadratic kernel by explicit features.
            V=Y.astype(float)*2-1
            features=np.column_stack([np.ones(len(Y)),V*np.sqrt(2/V.shape[1])])
            a,b=np.array(live[:n]).T
            K=features@features[a].T+(V@V[a].T/V.shape[1])**2
            good=(K@np.linalg.solve(K[a]+np.eye(n)*.001,2*b-1)>0)==y
            check(abs(good.mean()-r['cap'][str(n)]['kernel'])<1e-10)
            q['union_kernel'+str(n)]=float(good.mean())
            q['held_union_kernel'+str(n)]=float(good[unseen].mean())
        out.append(q)
    return out


def report(root):
    histories=[]
    costs=[]
    for h in range(88101,88117):
        s=json.loads((Path(root)/f'{h}.json').read_text())
        check(h==s['h'])
        histories.append(audit(s))
        costs.append({k:s[k] for k in ('h','before','after','train','source','cpu','rss','source_calls','source_moves','old')}|
                     dict(swaps=sum(len(r['swaps']) for r in s['search']),tested=sum(r['offers'] for r in s['search'])))
    draws=np.random.default_rng(881).integers(16,size=(20000,16))
    def stat(v):
        lo,hi=np.quantile(v[draws].mean(1),[.025,.975])
        return [round(float(x),6) for x in (v.mean(),lo,hi,v.min())]
    results={}
    for kind in ['primary',*dict.fromkeys(r['kind'] for r in histories[0])]:
        g=[[r for r in group if (r['kind'] in PRIMARY if kind=='primary' else r['kind']==kind)] for group in histories]
        get=lambda key:np.array([[r[key] for r in group] for group in g]).mean(1)
        row={k:stat(get(k)) for k in ('active_moves','precommit_moves','unseen')}
        for pref in ('','held_'):
            for n in ('16','32'):
                live=get(pref+'live'+n)
                for name in ARMS:
                    key=pref+name+n
                    v=get(key)
                    row[key]=stat(v)
                    if name!='live':
                        row['gain_'+key]=stat(live-v)
        results[kind]=row
    return dict(results=results,costs=costs)


if __name__=='__main__':
    print(json.dumps(report(sys.argv[1]),separators=(',',':')))
