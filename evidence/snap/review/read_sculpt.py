"""Independent reconstruction of Snap's post-ranking site and palette search."""
import argparse
from collections import Counter
import ctypes as C
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path

import numpy as np
if __package__:
    from .read_active import predictions
    from .read_advantage import snapshots,forecast
    from .read_trajectory import paths
    from .read_world import FIRST,HERE,archive,eligible,require,sha
else:
    from read_active import predictions
    from read_advantage import snapshots,forecast
    from read_trajectory import paths
    from read_world import FIRST,HERE,archive,eligible,require,sha

SOURCE={'protected':'paired','free':'paired','value':'value','vote':'vote','shuffle':'shuffle'}
BUYERS=('plain','cover','local','active','rival')
EPS=1.e-10
OFFERS=np.random.default_rng(93811).integers(0,256,(4,2,7,16),dtype='i4')
MENU=sha(OFFERS.tobytes())


@lru_cache(None)
def library():
    lib=C.CDLL(os.environ['SNAP_SCULPT_READ'])
    lib.examine.argtypes=[C.c_int]*3+[C.c_void_p]*7
    lib.examine.restype=None
    return lib


def spec(row):
    return [row[0],row[1],[] if row[0] else [list(p) for p in zip(row[2:10],row[10:])]]


def evaluate(x,y,future,scores,proposals):
    a=np.ascontiguousarray(proposals,'i4')
    n,b=x.size,len(a)
    require(x.dtype==y.dtype==future.dtype==np.int32 and scores.dtype==np.float64)
    require(all(z.flags.c_contiguous for z in (x,y,future,scores)))
    require(x.shape==y.shape and x.ndim==2 and x.shape[1]==4 and n>0)
    require(future.ndim==2 and future.shape[1]==12 and future.size==scores.size>0)
    require(x.min()>=0 and x.max()<256 and y.min()>=0 and y.max()<=1)
    require(future.min()>=0 and future.max()<256 and np.isfinite(scores).all())
    require(a.shape==(b,9) and b>0 and a.min()>=0 and a.max()<256 and a[:,0].max()<=16)
    require((a[:,1]==0).all() and (np.diff(a[:,1:],axis=1)>0).all())
    values=np.empty(b,'f8')
    reports=np.empty((b,3),'i4')
    library().examine(n,future.size,b,*(d.ctypes.data for d in (x,y,future,scores,a,values,reports)))
    return values,reports


def site_menu(points,q,offered):
    # Remove illegal, occupied and already attempted sites in offer order.
    y,x=divmod(q,16)
    grid=[16*j+i for j in range(max(0,y-2),min(y+3,16))
          for i in range(max(0,x-2),min(x+3,16))]
    blocked=set(points)
    remain=blocked-{q}
    return [sorted(remain|{p})for p in dict.fromkeys(grid+offered.tolist())if p not in blocked]


def expand(pos,mask):
    return [0]+pos+[0]+[(mask>>j)&1 for j in range(7)]


def best_above(incumbent,values):
    index=None
    for i,q in enumerate(values):
        if q>incumbent+EPS:
            index,incumbent=i,q
    return index


def rebuild(x,y,scores,seeds,free,meter):
    paid=np.ascontiguousarray(x,'i4')
    labels=np.ascontiguousarray(y,'i4')
    test=np.ascontiguousarray(paths(),'i4')
    prices=np.ascontiguousarray(scores,'f8')
    rows=[]
    payoff=[]
    tally=Counter()

    def batch(trials):
        values,report=evaluate(paid,labels,test,prices,trials)
        tally['profiles']+=len(values)
        meter['tied_palette']+=int(np.count_nonzero(report[:,2]>1))
        meter['tied_paid_head']+=int(np.count_nonzero(report[:,1]==0))
        return values.tolist(),report.tolist()

    def update(prior,options,round_id,field):
        values,reports=batch(options)
        idx=best_above(prior,values)
        if idx is None:
            return prior
        new_model=expand(options[idx],reports[idx][0])
        rows.append([i,round_id,field]+new_model)
        payoff.append(values[idx])
        return values[idx]

    champions=[]
    credit_only_starts=[]
    for i,seed in enumerate(seeds):
        score=update(-float('inf'),[seed[1:10]],-1,0)
        for sweep in range(2):
            stats0=tally.copy()
            keys=rows[-1][6:13]
            previous=len(rows)
            for slot,old in enumerate(keys):
                credit=rows[-1][4]
                points=rows[-1][5:13]
                alternatives=site_menu(points,old,OFFERS[i,sweep,slot])
                tally['attempts']+=41
                tally['rejected']+=41-len(alternatives)
                score=update(score,[[credit]+p for p in alternatives],sweep,old)
            changed=len(rows)>previous
            if free:
                prior=rows[-1][4]
                tally['credit']+=17
                options=[[v]+rows[-1][5:13] for v in range(17)if v!=prior]
                score=update(score,options,sweep,-1)
                if not changed and len(rows)>previous:
                    meter['credit_only']+=1
                    meter['extra_sweep']+=int(sweep==0)
                    if sweep==0:
                        credit_only_starts.append(i)
                if sweep==1 and i in credit_only_starts:
                    meter['extra_accepted']+=len(rows)-previous
                    for key,amount in (tally-stats0).items():
                        meter['extra_'+key]+=amount
            if len(rows)==previous:
                break
        champions.append((score,rows[-1][3:]))
    best=best_above(-float('inf'),[v for v,_ in champions])
    count=dict(attempts=tally['attempts'],rejected=tally['rejected'],credit=tally['credit'],
               profiles=tally['profiles'],colors=128*tally['profiles'],
               ticks=(tally['profiles']+len(rows))*(paid.size+test.size))
    meter.update(count)
    meter['rows']+=len(rows)
    meter['starts']+=len(seeds)
    meter['moves']+=sum(q[2]>0 for q in rows)
    meter['changes_credit']+=sum(q[2]==-1 for q in rows)
    return champions[best][1],max(payoff)/test.size,dict(count,menu=MENU,rows=rows,payoff=payoff)


def same_trace(a,b):
    require(set(a)==set(b),'trace fields')
    for k,v in a.items():
        if k=='payoff':
            require(len(v)==len(b[k]),'trace length')
            require(np.max(np.abs(np.subtract(v,b[k])))<1.e-8,'trace objective')
        else:
            require(v==b[k],'trace '+k)


def check_method(v,name,scores,x,y,bank,z,anchor,stats):
    w=v['work']
    free=name=='free'
    rank=((2.*z-1.)@scores)/768
    require(w['estimate']==sha(scores.tobytes()) and w['rank']==rank.tolist(),'ranking')
    require(w['anchor']==spec(bank[anchor]))
    allowed=[i for i,r in enumerate(bank) if free or r[:2]==bank[anchor][:2]]
    order=sorted(allowed,key=lambda i:-rank[i])
    seeds=[j for j in order if not bank[j][0]][:4]
    winner=bank[order[0]]
    stats['calls']+=1
    stats['tied_start_rank']+=int(len(order)>1 and rank[order[0]]==rank[order[1]])
    stats['tied_start_frontier']+=int(len(seeds)==4 and any(not bank[j][0] and
        j not in seeds and rank[j]==rank[seeds[-1]] for j in order))
    before=float(rank[order[0]])
    objective=before
    require(w['starts']==seeds and w['before']==before and w['base']==spec(winner),'starts')
    trail={}
    if seeds:
        stats['searches']+=1
        out,val,trail=rebuild(x,y,scores,[bank[j] for j in seeds],free,stats)
        if val>before+EPS:
            objective,winner=val,out
            stats['adopted']+=1
            stats['new_sites']+=int(winner[2:10]!=bank[order[0]][2:10])
        elif abs(val-before)<EPS:
            stats['retained_tie']+=1
    same_trace(trail,w['trace'])
    require(abs(w['after']-objective)<1.e-10 and v['s']==spec(winner),'decision')
    require((winner not in bank)==w['novel'],'novel')
    require(free or winner[:2]==bank[anchor][:2],'protection')
    stats['novel']+=int(w['novel'])
    stats['changed_credit']+=int(winner[:2]!=bank[anchor][:2])
    stats['retained_credit16']+=int(winner[1]==bank[anchor][1]==16)
    stats['vs_anchor']+=int(winner!=bank[anchor])
    stats['cap_misses']+=int(not eligible(v['cost']))
    return winner


def check(root,b,banks,folder):
    results={m:Counter()for m in SOURCE}
    totals=Counter()
    refs=[]
    credit_only=[]
    packed=[archive(root,f+'-'+b) for f in ('buy','base','project')]
    test=paths()
    for tape,base,p in zip(*packed,strict=True):
        g,k=p['g'],p['k']
        h=g-FIRST
        weights=snapshots(root,folder,h)
        require(p['audit']=='protected' and p['sha']==tape['sha']==base['sha']==sha([tape['x'],tape['y']]))
        require(set(p['arms'])=={m+tag for m in (*SOURCE,'identity')for tag in ('','-cold')})
        for n,suffix in ((16,''),(32,'-cold')):
            x,y=tape['x'][:n],tape['y'][:n]
            digest=sha([x,y])
            bank=banks[b,g,k,n,digest]
            a=np.asarray(bank,'<i4')
            common=base['arms']['consensus'+suffix]
            old=common['work']
            require(common['prefix']==digest and a.shape==(len(old['candidates']),18))
            raw=predictions(a,x)
            losses=np.count_nonzero(raw!=y,axis=(1,2))
            flip=losses>2*n
            loss=np.minimum(losses,4*n-losses)
            ii=old['candidates']
            require([old['errors'][j] for j in ii]==loss.tolist())
            z,scores,meta=forecast(x,y,a,dict(loss=loss,direction=flip),weights)
            avg=(scores['vote']+1.)/2.
            # Pairwise disagreement defines the same medoid independently.
            r=loss-4*(a[:,0]>0)
            mass=np.exp((r.min()-r)/.95)
            mass/=mass.sum()
            f=z.astype(float)
            size=f.sum(1)
            risk=((size[:,None]+size[None,:]-2*f@f.T)@mass)/test.size
            anchor=ii.index(old['index'])
            require(abs(risk[anchor]-risk.min())<1.e-12)
            require(np.max(abs(risk-old['risk']))<1.e-12)
            require(common['s']==spec(bank[anchor]))
            require(abs(risk[anchor]-np.mean(abs(f[anchor]-avg)))<1.e-12)
            meta.update(h=h,ix=ii,flip=flip.astype(int).tolist(),
                        ticks=old['ticks']+len(bank)*(4*n+test.size))
            meta.update({key:old[key] for key in ('accepted','cases','chains','count','dividers',
                        'errors','force','proposals','seed','sites','stop','style')})
            current={}
            for method,origin in SOURCE.items():
                arm=p['arms'][method+suffix]
                w=arm['work']
                require(arm['prefix']==digest and w['method']==method)
                require(all(w[key]==v for key,v in meta.items()),'input')
                require(w['model']==('ordinary' if origin=='vote' else sha(weights[origin].tobytes())))
                current[method]=check_method(arm,method,scores[origin],x,y,bank,z,anchor,results[method])
                if method=='free' and w['starts']:
                    rows=w['trace']['rows']
                    for i in range(len(w['starts'])):
                        fields=[r[2]for r in rows if r[:2]==[i,0]]
                        if fields==[-1]:
                            latest=[r for r in rows if r[0]==i][-1]
                            credit_only.append(dict(g=g,k=k,n=n,start=i,
                                retained=spec(latest[3:])==arm['s'],
                                changes_later=sum(r[:2]==[i,1] for r in rows)))
                refs.append([g,k,n,method,digest,arm['sha'],sha(w)])
            repeat=p['arms']['identity'+suffix]
            source=p['arms']['protected'+suffix]
            require(dict(repeat,cost=source['cost'])==source,'repeat')
            totals['repeat_cap_miss']+=int(not eligible(repeat['cost']))
            totals['prefixes']+=1
            totals['candidates']+=len(bank)
            for m in SOURCE:
                if m!='protected':
                    totals['different_'+m]+=int(current[m]!=current['protected'])
    return dict(stats=totals,methods=results,digest=sha(refs),credit_only=credit_only)


def load(path):
    material=json.loads(gzip.decompress(path.read_bytes()))
    banks={(b,g,k,n,prefix):values for b,g,k,n,prefix,values in material}
    require(len(banks)==len(material)==400)
    return banks,sha(material)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('bank',type=Path)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--practice',type=Path)
    parser.add_argument('--buyers',nargs='+',default=BUYERS)
    args=parser.parse_args()
    folder=args.practice or args.root.parent/'work/.cache/snap/practice'
    banks,code=load(args.bank)
    checks={k:check(args.root,k,banks,folder)for k in args.buyers}
    print(json.dumps(dict(source=code,buyers=checks),sort_keys=True,indent=2))
