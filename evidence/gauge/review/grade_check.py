"""Independent reconstruction of the conventional gauge panel."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
if __package__:
    from . import monitor_math as a,check_pool as pool
else:
    import monitor_math as a,check_pool as pool

check=a.check
NAMES=('memoryless','best','modal','marginal','joint','start','random')
PATTERNS=[[1]*8,[0]*8,[3]*8,[2]*8,[1,0]*4,[3,2]*4,
          [5,0]*4,[5,1]*4,[5,2]*4,[5,3]*4,[4,1,3,2,5,0,2,3],
          [5,5,0,0,0,1,1,1],[4,0,2,3,3,5,1,2],[0,1,3,5,3,2,0,1],
          [2,4,1,1,3,3,3,3],[3,5,0,0,2,2,2,2]]
OPEN=[[32]*8,[33]*8]


def h(p):
    return -p*np.log(p)-(1-p)*np.log(1-p)


@lru_cache(None)
def interventions():
    z=np.zeros((6,6,4,18,8),dtype=np.int64)
    w=[[t+28 if t>=4 else t for t in p] for p in PATTERNS]+OPEN
    for i in range(6):
        for j,g in enumerate(a.G):
            v=a.design(i if i<5 else 0,[g]*8)
            z[i,:,j,:,:]=a.trace(a.specification(v),w)
    p=(np.array([u for u,v in a.H])[None,:,None,None,None]+
       z*np.array([v for u,v in a.H])[None,:,None,None,None])/1600
    return p,p.reshape(-1,18*8),h(p).sum(-1).reshape(-1,18)


def strategy(t,b,counts):
    rng=np.random.default_rng(379614)
    # Unnormalised conditional likelihoods on sector, calibration, gain.
    conditional=np.ones((8,6,6,4))/4
    conditional[:,5]=[0,0,0,1]
    # A separate, floating reenactment only for bitwise filter commitments,
    # transposed into the order (-.34,+.34) of the archived buyer.
    mass_seal=np.broadcast_to(np.array([.2,.1,.1,.1,.1,.4])[:,None]/6,(6,6)).copy()
    cond_seal=conditional.copy()
    p,values,noise=interventions()
    previous=None
    for i,(w,y,z) in enumerate(zip(t['x'],t['y'],t['orders'],strict=True)):
        check(len(w)==len(y)==8 and all(type(j) is int and 0<=j<=35 for j in w)
              and all(type(j) is int and j in (0,1) for j in y),'legality')
        row=z['detail'].copy()
        check(z['answer']==a.sha(y),'response')
        if b=='uniform':
            q=OPEN[i] if i<2 else rng.integers(36,size=8).tolist()
            check(row==dict(forecast=[.5]*8),'uniform')
        else:
            after=row.pop('after')
            if previous is not None:
                check(row['before']==previous,'policy ancestry')
            previous=after
            check(row['before']==a.sha(mass_seal.tobytes()+cond_seal.tobytes()),'prior bytes')
            weights=conditional.sum(-1)
            mass=weights.prod(0)*np.array([2,1,1,1,1,4])[:,None]
            mass/=mass.sum()
            local=(conditional/weights[...,None])*mass[None,:,:,None]
            local=local.reshape(8,-1)
            mean=(local@values).reshape(8,18,8)
            pool.match(mass.sum(1),row['mass'],'belief')
            if i<2:
                j,k=0,16+i
                q=OPEN[i]
                check(row['gain']==[],'opening')
            else:
                scores=h(mean).sum(-1)-local@noise
                menu=scores[:,:16]
                logged=np.asarray(row['gain'])
                check(np.allclose(logged,menu,atol=1.e-12,rtol=0),'menu')
                if b=='info':
                    j,k=map(int,np.unravel_index(logged.argmax(),logged.shape))
                    check(menu[j,k]>=menu.max()-1.e-12,'ordering')
                    counts['menu_near_ties']+=int(menu.argmax()!=logged.argmax())
                else:
                    j=(i-2)%8
                    k=(11,10,12,13)[(i-2)//8]
                q=[j*4+x if x<4 else x+28 for x in PATTERNS[k]]
                counts['offers']+=128
            check(row['connector']==j,'connector')
            check(np.allclose(mean[j,k],row['forecast'],rtol=0,atol=2e-13),'forecast')
            trials=p[:,:,:,k]
            likelihood=np.where(y,trials,1-trials).prod(-1)
            conditional[j]*=likelihood
            qf=likelihood[:,[1,0,3,2,5,4],:]*cond_seal[j]
            ev=qf.sum(-1)
            cond_seal[j]=qf/ev[...,None]
            mass_seal*=ev
            mass_seal/=mass_seal.sum()
            check(after==a.sha(mass_seal.tobytes()+cond_seal.tobytes()),'posterior bytes')
        check(w==q and z['seal']==a.sha([i,q,row]),'commitment')


def paid(t,replay,b,v,offset,slope,counts):
    x,y=t['x'],t['y']
    check(len(x)==len(y)==32 and x[:2]==OPEN and a.sha([x,y])==t['sha']==replay['sha'],'tape')
    expected={str(n):dict(orders=n,resets=n,tokens=n*8,fields=n*24,replies=n*8,
                          requests=n,actions=n*10) for n in (16,32)}
    check(expected==t['prices'],'price')
    strategy(t,b,counts)
    random=np.random.default_rng(t['g']+100000).random((32,8))
    prob=(32*offset+slope*a.trace(a.specification(v),x))/3200
    check((random<prob).astype(int).tolist()==y,'measured readings')
    verify={k:d for k,d in t.items() if k not in ('g','k','cost')}
    check(replay['seal']==a.sha(verify) and replay['actions']==0,'history playback')
    a.cost(replay['cost'])
    counts.update(orders=32,actions=320,fields=768,readings=256)
    return a.cost(t['cost'],10)


def ref(g):
    v,off,slope=a.generator(g['g'],g['k'])
    x=np.random.default_rng(g['g']+200000).integers(36,size=(128,24))
    z=a.trace(a.specification(v),x)
    check(x.tolist()==g['x'] and z.tolist()==g['z'] and (off,slope)==(g['a'],g['b']),'future')
    a.cost(g['cost'])
    return v,off,slope


def charge(u,w):
    return dict(cpu=u['cpu']+w['cpu'],wall=u['wall']+w['wall'],kib=max(u['kib'],w['kib']))


def cold(t,f,again,b,counts):
    locked={}
    check(set(f['logs'])=={'16','32'},'purchases')
    for n,s in ((16,''),(32,'-cold')):
        x=t['x'][:n]
        y=t['y'][:n]
        row=f['logs'][str(n)]
        check(row['prefix']==a.sha([x,y]),'prefix')
        a.cost(row['all'])
        a.cost(row['cost'])
        r=row['pool']
        pool.verify(x,y,r,counts,b!='uniform')
        if again is not None:
            check(a.sha(r)==again['seals'][str(n)],'pool replay')
        rng=np.random.default_rng(31240+n)
        choices={m:r[m] for m in NAMES[:4]}
        choices.update(joint=r['joint']['spec'],start=a.design(0,[4]*8),
                       random=a.design(int(rng.integers(5)),rng.choice(a.G,8).tolist()))
        for method,spec in choices.items():
            m=method+s
            v=f['arms'][m]
            check(v['spec']==spec,'ancestry')
            if method in NAMES[:5]:
                check(v['fit']==row['cost'],'allocation')
            a.cost(v['fit'])
            a.cost(v['release'])
            check(charge(v['fit'],v['release'])==v['cost'],'release fee')
            locked[m]=v
    check(locked==f['arms'],'arms')
    if again is not None:
        check(again['actions']==0 and again['sha']==t['sha'] and set(again['seals'])=={'16','32'},'again')
        a.cost(again['cost'])
        counts['repeated_antecedents']+=2
    return locked


def case(b,t,rep,goal,f,grades,again,counts,rows,maxima):
    check(t['sha']==f['sha']==grades['sha'],'identity')
    v,off,slope=ref(goal)
    paid_ok=paid(t,rep,b,v,off,slope,counts)
    locked=cold(t,f,again,b,counts)
    check(grades['reference']['spec']==v,'privileged')
    locked['oracle']=grades['reference']
    check(locked.keys()==grades['arms'].keys(),'grade membership')
    cache={}
    z=np.asarray(goal['z'])
    maxima['buy']=max(maxima['buy'],t['cost']['cpu'])
    maxima['kib']=max(maxima['kib'],t['cost']['kib'])
    for m,program in locked.items():
        h=program['sha']
        matrix=a.vm(program)
        if h not in cache:
            cache[h]=(a.trace(matrix,t['x']),a.trace(matrix,goal['x']))
        train,test=cache[h]
        ok=paid_ok and a.cost(program['cost'],5)
        maxima['fit']=max(maxima['fit'],program['cost']['cpu'])
        maxima['kib']=max(maxima['kib'],program['cost']['kib'])
        scores=grades['arms'][m]
        caps=(32,) if m.endswith('-cold') else (16,32)
        check(set(scores)==set(map(str,caps)),'score budgets')
        counts.update(programs=1,eligible=int(ok))
        for n in caps:
            row=scores[str(n)]
            check(h==row['artifact'],'artifact hash')
            exact=a.score(train[:n],test,t['y'][:n],z,off,slope,row,ok)
            k=t['k']
            rows[k,str(n),m].append(row)
            counts.update(scores=1,float_equal=row['probability_matches'],rational_equal=exact,
                          rows_different=int(exact!=row['probability_matches']))
            if m=='oracle':
                check(row['exact']==3072 and row['true_head_q']==1,'oracle')
                counts['oracle_float_equal']+=row['probability_matches']
                counts['oracle_rational_equal']+=exact
    check(cache.keys()==grades['execution'].keys(),'execution cache')
    for fee in grades['execution'].values():
        a.cost(fee)
    counts.update(trajectories=len(cache),evaluation_ticks=3072*len(cache),paid_ticks=256*len(cache))


def run(root,buyers):
    result={}
    goals=a.archive(root,'goals')
    for b in buyers:
        rows=defaultdict(list)
        counts=Counter()
        maxima=Counter()
        stages=[a.archive(root,tag+'-'+b) for tag in ['tapes','check','fit','grade-fit']]
        repeat=a.archive(root,'fit-again-info') if b=='info' else [None]*40
        for args in zip(*stages[:2],goals,*stages[2:],repeat,strict=True):
            case(b,*args,counts,rows,maxima)
        check(len(rows)==5*23 and all(len(v)==8 for v in rows.values()),'conditions')
        avg={}
        for (k,n,m),values in rows.items():
            q={key:math.fsum(x[key] for x in values)/8 for key in
                ('q','mse','exact','front','tail','true_head_q','true_state_q')}
            q['service']=sum(x['q']>=.95 for x in values)
            avg[k+'/'+n+'/'+m]=q
        names=['start','memoryless','best','modal','marginal','joint','oracle']
        focus={k+'/'+n:{m:round(avg[k+'/'+n+'/'+m]['q'],8) for m in names if k+'/'+n+'/'+m in avg}
                 for k in ('Filter','Flux') for n in ('16','32')}
        for key,values in focus.items():
            if key.endswith('32'):
                for m in names[:-1]:
                    values[m+'-cold']=round(avg[key+'/'+m+'-cold']['q'],8)
        result[b]=dict(counts=counts,maxima=maxima,averages=a.sha(avg),focus=focus,
                       logs=[a.sha(d) for d in stages],again=a.sha(repeat) if b=='info' else None)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--buyers',nargs='+',choices=a.TAPE,default=a.TAPE)
    opts=ap.parse_args()
    print(a.canon(run(opts.root,opts.buyers)).decode())
