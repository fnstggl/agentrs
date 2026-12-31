"""Independent review of the two ordered signal workloads."""
import argparse
from collections import Counter,defaultdict
import gzip
from functools import lru_cache
import json
import math
import os
from pathlib import Path
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
if __package__:
    from . import intensity_math as a,training_read as train
else:
    import intensity_math as a,training_read as train

check=a.check
ZERO=[[0,0,[0]*12] for _ in range(2)]
TAGS=[(0,0)]+[(j,d) for j in range(1,4) for d in range(1,5)]
SCHEDULE={'multi':[4,8,16,32],'final':[32]}
METHODS=['retain','erase','single','cold','cache','incremental']
NOISE=160


def head(f,y):
    u=f.reshape(-1,2)
    m=np.column_stack((np.ones(len(u)),u))
    obs=np.ravel(y)
    coef=np.linalg.lstsq(m,obs,rcond=None)[0]
    residual=m@coef-obs
    return dict(h=coef.tolist(),sse=float(residual@residual),rows=len(obs))


def inspect(spec,x,y):
    return head(np.asfortranarray(a.emissions(spec,x).reshape(-1,2)),y)


def safeguard(x,y,proposed):
    base=inspect(a.BASE,x,y)['sse']
    value=inspect(proposed,x,y)['sse']
    protect=bool(base<=value+24*math.log(np.size(y))*NOISE**2)
    return a.BASE if protect else proposed,dict(proposal=proposed,base=base,updated=value,keep=protect)


@lru_cache(maxsize=8)
def parameters(directory,g,sig):
    obj=json.loads((directory/str(g)/'1000.json').read_bytes())
    params=[np.asarray(t) for t in obj['src']['true'][0]]
    check(obj['g']==g and obj['n']==1000 and train.seal(*params)==sig,'prior')
    return params


def describe(ab,residual,w,integer):
    # Each candidate is independently calibrated to the paid residual.
    f=train.responses(ab,integer)
    center=f.mean(axis=2)
    f-=center[:,:,None,:]
    scale=(f**2).sum(axis=2)
    z=residual.reshape(1,-1)
    v=z-z.mean(1,keepdims=True)
    coef=np.einsum('amtj,at->amj',f,v)/np.maximum(scale,1e-10)
    shift=z.mean()-center*coef
    diff=v[:,None,:,None]-coef[:,:,None]*f
    mse=np.mean(diff**2,axis=2)/25600
    score=np.log1p(mse)
    mass=abs(integer)
    move=abs(integer*np.sqrt(abs(coef))[...,None]-w[:,:,None])
    duration=z.size
    features=[score,score-score.min(),score-score.min(2,keepdims=True),
              (abs(diff)/160).mean(2),(abs(diff)<=160).mean(2),abs(coef),abs(shift)/240,
              np.sqrt(scale/duration)/640,center/640,mass.max(3)/8,(mass**2).mean(3)/32,
              (mass==0).mean(3),(mass==8).mean(3),
              (move*move).mean(3),move.max(3),(move>.5).mean(3),
              np.full_like(score,np.sqrt((v**2).mean())/640),
              np.full_like(score,np.sqrt(128/duration))]
    return np.clip(np.stack(features,-1),-10,10),mse


def replace(ab,residual,w0,prior):
    axis=train.fit_axis(*ab,residual[None,:])
    options=train.integer_candidates(axis)
    feat,risk=describe(ab,residual,axis,options)
    rank=np.repeat(np.array(TAGS),33,axis=0)
    candidates=np.column_stack([rank,options.reshape(-1,12)]).astype('i8')
    j=TAGS.index(tuple(w0[:2]))
    held=axis[:,j:j+1].copy()
    if held[0,0]@w0[2]<0:
        held*=-1
    old,cost=describe([u[:,j:j+1] for u in ab],residual,held,np.asarray(w0[2])[None,None,None])
    old=old.reshape(-1)
    old[1]=old[0]-feat[...,0].min()
    old[2]=old[0]-feat[0,j,:,0].min()
    table=np.vstack((candidates,[*w0[:2],*w0[2]]))
    values=np.concatenate((risk.ravel(),cost.ravel()))
    f=np.vstack([feat.reshape(-1,18),old])
    # Deduplicate by canonical sign. Retain actual orientations and first indices.
    seen={}
    for k,row in enumerate(table):
        v=row[2:]
        direction=1 if v[abs(v).argmax()]>=0 else -1
        seen.setdefault((int(row[0]),int(row[1]),(direction*v).tobytes()),k)
    keep=list(seen.values())
    x=table[keep]
    feat=f[keep]
    err=values[keep]
    left,bias,right=prior
    scores=(np.tanh(feat@left+bias)@right).ravel()
    best=int(np.argmin(err))
    win=int(np.argmin(scores))
    def spec(i):
        m,d,*coef=x[i].tolist()
        return [m,d,coef]
    return dict(inputs=train.seal(residual),offers=train.seal(x,feat,err),scores=train.seal(scores),
                raw=430,unique=len(keep),choice=win,sp=spec(win),score=float(scores[win]),
                risk=float(err[win]),least=best,best=spec(best),low=float(err[best]),
                rank=int((err<err[win]).sum()))


def regenerate(x,y,prior,rounds,start):
    ab=train.inputs(a.CHARS[np.asarray(x)][None])
    state=list(start or ZERO)
    path=[]
    for j in [0,1]*rounds:
        signal=a.emissions(state,x)
        current=head(np.asfortranarray(signal.reshape(-1,2)),y)
        residual=np.ravel(y)-signal[...,1-j].ravel()*current['h'][2-j]
        result=replace(ab,residual,state[j],prior)
        path.append(dict(side=j,before=current,**result))
        state[j]=result['sp']
    selected,guard=safeguard(x,y,state)
    trace=dict(guard,path=path,read=a.sha([x,y]))
    return selected,dict(reuse=start is not None,rounds=rounds,trials=860*rounds,trajectory=a.sha(trace)),trace

DIRECT=np.vstack(([t[2] for t in a.BASE],a.generator(771924).integers(-8,9,(46,12))))
WIDTH=13*len(DIRECT)
MEMORY=(WIDTH*WIDTH+2*WIDTH)*8+DIRECT.nbytes+16


def library(x):
    # Build the raw energy of every axis for each reset and each lag.
    z=a.CHARS[np.asarray(x)]@DIRECT.T
    all_rows=[]
    for m,d in TAGS:
        before=np.zeros_like(z)
        if d:
            before[:,d:]=z[:,:-d]
        feature=(z*z,z*z+before*before,(z-before)**2,(z+before)**2)[m]
        all_rows.append(feature.reshape(-1,48).T)
    return np.ascontiguousarray(np.concatenate(all_rows),dtype=np.float64)


def winner(gram,p):
    diagonal=gram.diagonal()
    det=np.outer(diagonal,diagonal)-gram**2
    positive=det>1e-9
    t=p[:,None]**2*diagonal
    score=(t+t.T)-2*gram*(p[:,None]*p)
    score[~positive]=0
    score[positive]/=det[positive]
    check(np.array_equal(score,score.T),'pair symmetry')
    idx=divmod(int(np.argmax(score)),len(p))
    return idx,float(score[idx]),int(np.sum(~positive)-len(p))//2


def residual_ranking(centered,y):
    # Independent Gram-Schmidt ranking, upper triangle only.
    scale=np.linalg.norm(centered,axis=1)
    unit=centered/np.where(scale>0,scale,1)[:,None]
    dot=unit@unit.T
    h=unit@y
    c=1-dot*dot
    ok=np.triu(c>1e-12,1)
    score=h[:,None]**2+(h[None,:]-dot*h[:,None])**2/np.where(ok,c,1)
    score[~ok]=-np.inf
    i=divmod(int(score.argmax()),len(h))
    best=score[i]
    score[i]=-np.inf
    return i,best,best-score.max(),int(np.triu(c<=1e-12,1).sum()),float((h*h).max())


def library_check(x,y,learn,stats):
    # Two different summation orders. All prefixes are computed without
    # consulting the predicted ranking, the logged counts or any goal grades.
    features=library(x)
    n=0
    G=np.zeros((WIDTH,WIDTH))
    M=np.zeros(WIDTH)
    P=np.zeros(WIDTH)
    total=0.
    choices={}
    obs=np.ravel(y)
    for tag,d in [('multi',k) for k in SCHEDULE['multi']]+[('final',32)]:
        j=8*d
        f=features[:,:j]
        z=obs[:j]
        plus=features[:,n:j]
        G+=plus@plus.T
        M+=plus.sum(1)
        P+=plus@obs[n:j]
        total+=obs[n:j].sum()
        gc=G-np.outer(M,M)/j
        pc=P-M*(total/j)
        center=f-f.mean(1,keepdims=True)
        yd=z-z.mean()
        check(np.array_equal(gc,center@center.T),'centered covariance')
        delta=float(abs(pc-center@yd).max())
        check(delta<1e-4,'cross moment')
        stats['cross_max_abs']=max(stats['cross_max_abs'],delta)
        pair,val,bad=winner(gc,pc)
        qr,high,gap,other,single=residual_ranking(center,yd)
        check((pair,bad)==(qr,other) and math.isclose(high,val,rel_tol=1e-11)
              and val>single and gap>0 and pair[0]<pair[1],'strict best unordered pair')
        stats['rank_deficient_unordered']+=bad
        stats['moment_scans']+=1
        stats['smallest_gap']=float(min(stats.get('smallest_gap',gap),gap))
        sp=[[*TAGS[k//48],DIRECT[k%48].tolist()] for k in pair]
        out,info=safeguard(x[:d],y[:d],sp)
        check(math.isclose(yd@yd-info['updated'],val,rel_tol=1e-10),'raw improvement')
        if d in (16,32):
            original=learn['logs'][str(d)]['library']
            check(sorted(original['selected'])==list(pair),'unordered primary pair')
            check(original['entries']==WIDTH and original['pairs']==WIDTH**2 and
                  original['keep']==info['keep'],'guard and accounting')
            key='library'+('-cold' if d==32 else '')
            orig=learn['arms'][key]['sp']
            check(orig in (out,out[::-1]),'primary library release')
            stats['original_library_checks']+=1
            stats['reverse_original']+=int(original['selected']!=list(pair))
            stats['reversed_released']+=int(out!=orig)
        choices[tag,d]=out
        if d==32:
            G.fill(0)
            M.fill(0)
            P.fill(0)
            n,total=0,0.
        else:
            n=j
    check(choices['multi',32]==choices['final',32],'accumulation')
    return choices


def paid(t):
    g,k=t['g'],t['k']
    x,y=t['x'],t['y']
    check(x[:2]==a.OPEN and np.shape(x)==(32,8) and all(type(q) is int and 0<=q<=4096
            for w in x for q in w),'framing')
    check(t['bill']==a.price(32) and t['ok']==a.fee(t['cost']) and t['ok'],'buyer')
    check(t['sha']==a.sha([x,y]) and t['seals']==[
        a.sha([x[:i+1],y[:i]]) for i in range(len(x))],'prefix chronology')
    actual=a.expected(*a.device(g,k),x)
    jitter=a.generator(g+1000000).normal(0,NOISE,(32,8))
    check(np.array_equal(actual+jitter,y),'paid readings')


def event_check(rec,event_cost,valid,expected_size,x,y):
    check(rec['n']==len(x) and rec['read']==a.sha([x,y]),'causal read')
    check(rec['kept']==expected_size,'retained payload')
    price=a.bill(event_cost,rec['cost'])
    check(price==rec['cumulative'],'cumulative charge')
    ok=valid and a.fee(price) and expected_size<=8*1024**2
    check(ok is rec['ok'],'availability')
    return price,ok


def evaluate(rec,v,ok,f,goal,truth,y):
    n=len(y)
    h=head(f[:n],y)
    check(rec['head']==h,'fresh readout')
    b,r,s=h['h']
    mask=abs((b+goal@[r,s])-truth)<=NOISE
    check(v==dict(n=n,sha=rec['graph']['sha'],mask=np.packbits(mask).tobytes().hex(),
         hits=int(mask.sum()),q=float(mask.mean()) if ok else 0.),'bit-level grade')
    return float(v['q'])


def installation(t,w,grade,learn,refine,cache,stats):
    paid(t)
    g,k=t['g'],t['k']
    check(all((r['g'],r['k'],r['sha'])==(g,k,t['sha']) for r in
              (w,grade,learn,refine)),'installation')
    a.fee(grade['cost'])
    x,y=t['x'],t['y']
    params=parameters(cache,g,learn['logs']['16']['live']['prior'])
    goal=a.goals(g)
    truth=a.expected(*a.device(g,k),goal)
    fields=library_check(x,y,learn,stats)
    memo={}
    machine={}
    out={}
    for tag,ns in SCHEDULE.items():
        methods=METHODS+(['refined'] if tag=='final' else [])
        check(set(w[tag])==set(methods)==set(grade[tag]),'methods')
        for method in methods:
            stream=w[tag][method]
            rows=stream['rows']
            target=grade[tag][method]
            check([r['n'] for r in rows]==ns==[r['n'] for r in target],'deadlines')
            previous=None
            price=stream['setup']
            valid=True
            for n,rec,v in zip(ns,rows,target):
                u,z=x[:n],y[:n]
                graph=rec['graph']
                kept=0
                short=method=='single' or (n!=ns[0] and method in ('erase','retain'))
                if method=='refined':
                    spec=refine['arms']['consensus-cold']['sp']
                    check(graph['raw']==refine['arms']['consensus-cold']['raw'],'distilled')
                    stats['matches_peak']+=int(graph['raw']==refine['arms']['refined-cold']['raw'])
                    log=dict(trials=refine['logs']['32']['work']['proposals'])
                elif method=='incremental':
                    spec=fields[tag,n]
                    log=dict(trials=WIDTH**2)
                    kept=MEMORY
                elif method=='cache' and previous and inspect(previous,u,z)['sse']<=2*NOISE**2*np.size(z):
                    spec=previous
                    log=dict(reuse=True,trials=0)
                    stats['cache_hits']+=1
                else:
                    start=previous if method=='retain' else None
                    rounds=1 if short else 3
                    key=(n,rounds,a.sha(start))
                    if key not in memo:
                        memo[key]=regenerate(u,z,params,rounds,start)
                    spec,log,trajectory=memo[key]
                    if method=='cold' and n>=16:
                        main=learn['logs'][str(n)]['live']
                        check(main==dict(trajectory,prior=learn['logs']['16']['live']['prior']),'cold path')
                        check(graph['raw']==learn['arms']['live'+('-cold' if n==32 else '')]['raw'],'cold release')
                        stats['cold_matches']+=1
                    stats['trajectories']+=1
                if method in ('cache','retain'):
                    kept=len(a.canonical(spec))
                    previous=spec
                check(log==rec['log'] and spec==graph['sp'],('policy',g,k,tag,method,n,log,rec['log']))
                price,valid=event_check(rec,price,valid,kept,u,z)
                identity=a.sha(graph)
                if identity not in machine:
                    machine[identity]=a.replay(graph,x,goal)
                q=evaluate(rec,v,valid,*machine[identity],truth,z)
                stats['requests']+=1
                stats['unavailable']+=int(not valid)
                out[tag,method,n]=dict(q=q,cpu=price['cpu'],wall=price['wall'],kib=price['kib'],
                                     bytes=kept,trials=log['trials'],identity=graph['sha'])
    stats['executions']+=len(machine)
    stats['distinct_trajectories']+=len(memo)
    return out


def buyer_rows(root,buyer,cache):
    stats=Counter()
    data=[]
    items=[a.load(root,s+'-'+buyer) for s in ('buy','work','grade-work','learn','refine')]
    for row in zip(*items):
        t,w,grade=row[:3]
        out=installation(*row,cache,stats)
        data.append(dict(g=t['g'],k=t['k'],buy=t['cost'],grade=grade['cost'],
                         stats=[[*key,val] for key,val in out.items()]))
    return stats,data


def totals(stats,rows):
    valid=defaultdict(dict)
    for r in rows:
        for t,m,n,v in r['stats']:
            valid[t,m,n][r['k'],r['g']]=v
    groups=[(k,j) for k in a.LAW for j in range(611300,611308)]
    summary={}
    def by_law(v):
        return np.asarray(v).reshape(5,8)
    for (t,m,n),group in sorted(valid.items()):
        ref=valid[t,'retain',n]
        def column(field,source=group):
            return by_law([source[i][field] for i in groups])
        q=column('q')
        harm=q-column('q',ref)
        cpu=column('cpu')
        retain=column('cpu',ref)
        savings=1-retain.sum(1)/cpu.sum(1)
        stats_at=dict(hits=(q.sum(1)*2048).astype(int).tolist(),cpu=float(cpu.sum()),
                      wall=float(column('wall').sum()),peak=int(column('kib').max()),
                      bytes=int(column('bytes').max()),trials=int(column('trials').sum()))
        if m=='retain':
            stats_at['below_90']=(q<.9).sum(1).tolist()
        else:
            stats_at.update(savings_pct=(100*savings).round(3).tolist(),
               saving20_pairs=(retain<=.8*cpu).sum(1).tolist(),
               harm_over_02=(harm.mean(1)>.02).tolist(),
               max_paired_harm=float(harm.max()))
        summary[f'{t}/{m}/{n}']=stats_at
    check(len(valid)==31,'number of budgets')
    def costs(name):
        return a.bill(*[r[name] for r in rows])
    return dict(receipts=a.sha(rows),checks=stats,buy=costs('buy'),grade=costs('grade'),
                counts=summary)


RADIUS=math.sqrt(2*math.log(2*50000/.05)/8)


def contrast(d):
    # Eight pre-paired, bounded differences, converted to percentage points.
    mean=math.fsum(d)/8
    return [d,100*mean,100*max(-1.,mean-RADIUS),100*min(1.,mean+RADIUS)]


def reported(root,data):
    expected={}
    effects={}
    reversal=[]
    for buyer,(_,units) in data.items():
        for k in a.LAW:
            rows=[{(t,m,n):z for t,m,n,z in r['stats']} for r in units if r['k']==k]
            for tag,ns in SCHEDULE.items():
                label=f'{buyer}/{k}/{tag}'
                expected[label]={}
                for m in METHODS+(['refined'] if tag=='final' else []):
                    z=[row[tag,m,32] for row in rows]
                    cpu=[v['cpu'] for v in z]
                    cost=dict(n=8,cpu=math.fsum(cpu),maximum=max(cpu),
                              wall=math.fsum(v['wall'] for v in z),kib=max(v['kib'] for v in z))
                    quality={str(n):[r[tag,m,n]['q'] for r in rows] for n in ns}
                    missed=sum(x<.9 for v in quality.values() for x in v)
                    peak=max(r[tag,m,n]['bytes'] for r in rows for n in ns)
                    expected[label][m]=dict(cost=cost,cpu=cpu,quality=quality,missed=missed,peak=peak)
                    if m!='retain':
                        base=expected[label]['retain']
                        effects[f'cpu/{label}/{m}']=contrast([
                            .8*min(5.,v)/5-min(5.,p)/5 for v,p in zip(cpu,base['cpu'])])
                        for n,w in quality.items():
                            effects[f'quality/{label}/{m}/{n}']=contrast([
                                x-y for x,y in zip(base['quality'][n],w)])
        # Compare actual masks and orientations where the original batch library
        # returned the equivalent pair with its second axis first.
        for l,b,o in zip(*(a.load(root,s+'-'+buyer) for s in ('learn','grade-learn','grade-work'))):
            for n in (16,32):
                q=l['logs'][str(n)]['library']
                i,j=q['selected']
                if i>j:
                    v=b['arms']['library'+('-cold' if n==32 else '')][str(n)]
                    z=o['multi']['incremental'][2 if n==16 else 3]
                    check((v['artifact']==z['sha'])==q['keep'] and v['mask']==z['mask'],'swapped readout')
                    reversal.append([buyer,l['g'],l['k'],n,i,j,q['keep']])
    scores=json.loads(gzip.decompress((root/'scores.json.gz').read_bytes()))
    actual=json.loads(gzip.decompress((root/'contrasts.json.gz').read_bytes()))
    check(expected==scores['service'] and scores['count']['requests']==2480 and
          scores['count']['service_failed']==0,'service summary')
    selected={k:v for k,v in actual.items() if k.startswith(('cpu/','quality/'))}
    check(selected==effects,'paired comparisons')
    return dict(cells=len(expected),paired=len(effects),swapped=reversal)


def report(root,data):
    result=dict(law_order=list(a.LAW),paired_radius=RADIUS,moves_per_tape=576,
                hits_denominator=8*2048,reported=reported(root,data))
    for buyer,entries in data.items():
        result[buyer]=totals(*entries)
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('intensity'))
    p.add_argument('--cache',type=Path,default=Path('work/.cache/intensity/practice'))
    args=p.parse_args()
    data={b:buyer_rows(args.root,b,args.cache) for b in ('uniform','design')}
    print(a.canonical(report(args.root,data)).decode())


if __name__=='__main__':
    main()
