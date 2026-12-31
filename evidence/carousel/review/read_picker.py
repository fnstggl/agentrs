"""Independent draw replay and synthetic projection on the marked challenge prefixes."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
if __package__:
    from .read_motion import NAMES,archive,require,sha,trajectory,verify
    from .read_grade import BASELINE,calibrate
    from .read_factor import forecast,mass_close,on,posterior,unpack
else:
    from read_motion import NAMES,archive,require,sha,trajectory,verify
    from read_grade import BASELINE,calibrate
    from read_factor import forecast,mass_close,on,posterior,unpack


def field():
    stream=np.random.RandomState(47236571)
    # One integer for the site, then one per tick, interleaved 11 then 8.
    raw=stream.randint(0,2**32,(512,21),dtype='u4')
    longer=np.c_[raw[:,1:12]%8,raw[:,0]%13]
    shorter=np.c_[raw[:,13:]%8,raw[:,12]%13]
    return [(longer[:256],shorter[:256]),(longer[256:],shorter[256:])],stream


def slate(p,v):
    return np.hstack([forecast(w,v) for w in p])


def paid(x,y,choices):
    raw=forecast(x,choices)
    residual=(np.array(y)-raw)%7
    allhits=np.stack([(residual==j).sum(1) for j in range(7)])
    return allhits.argmax(0),allhits.max(0)


def check(x,y,medoid,chosen,work):
    off=(y[0]-2)%7
    draws,laws,bill,_=posterior(x,y,768)
    masses=[l.mass for l in laws]
    mass_close(work['masses'],masses)
    require(work['eliminated']==[1,1,1])
    goals,stream=field()
    fore=[slate(words,draws) for words in goals]
    votes=[np.stack([(f==q).sum(0) for q in range(7)]) for f in fore]
    def utility(i,guess):
        return votes[i][guess,np.arange(512)].sum(1)
    scores=sum(utility(i,f) for i,f in enumerate(fore))
    loc=int(scores.argmax())
    seed=draws[loc]
    require(unpack(seed)==medoid==work['medoid'],'medoid')
    bill['synthetic_paths']+=1024*len(draws)
    selected=seed
    value=int(scores[loc])
    checks=0
    def rank(choices,page):
        nonlocal checks
        h,_=paid(x,y,choices)
        checks+=len(h)
        eligible=h==off
        result=np.full(len(h),-1,dtype=int)
        if eligible.any():
            pred=slate(goals[page],choices[eligible])
            result[eligible]=utility(page,pred)
            bill['synthetic_paths']+=512*int(eligible.sum())
        return result
    last=[0,0]
    if value<768*1024:
        init=np.array([seed.tolist()]+[[z]+[364]*7 for z in range(3)],dtype='u2')
        first=rank(init,0)
        best=init[first.argmax()]
        top=first.max()
        for _ in range(3):
            change=False
            for j in range(1,8):
                variants=np.repeat([best],34,axis=0)
                for h in range(6):
                    step=3**h
                    variants[3*h:3*h+3,j]=int(best[j])+(np.arange(3)-int(best[j])//step%3)*step
                variants[18:,j]=draws[stream.randint(0,2**32,16,dtype='u4')%768,j]
                costs=rank(variants,0)
                bill['edits']+=len(variants)
                i=costs.argmax()
                if costs[i]>top:
                    best=variants[i]
                    top=costs[i]
                    change=True
            if not change:
                break
        last=rank(np.array([seed,best]),1).tolist()
        if last[1]>last[0] and last[1]+top>value:
            value=int(top)+last[1]
            selected=best
    require(unpack(selected)==chosen,'projected')
    for k,v in (dict(bill)|dict(check_medoid=last[0],check_edit=last[1],internal_head_fits=checks,
                          medoid_score=int(scores[loc]),projected_score=value)).items():
        require(work[k]==v,f'{k} {work.get(k)} differs {v}')
    h,hits=paid(x,y,[seed,selected])
    require((h==off).all() and work['shift']==off and
            hits.tolist()==[len(y),work['hits']]==[work['medoid_hits'],work['hits']] and
            work['calibration_checks']==2*len(y))
    return masses,loc


def replay(root,name):
    measures=Counter()
    results=[]
    exact={}
    for t,b in zip(archive(root,'buy-'+name),archive(root,'challenge-'+name)):
        verify(t,name)
        require(t['sha']==b['sha'] and b['audit'] is None)
        require(set(b['arms'])=={'project','medoid','project-cold','medoid-cold'})
        for n,s in ((16,''),(32,'-cold')):
            m,p=[b['arms'][k+s] for k in ('medoid','project')]
            x,y=t['x'][:n],t['y'][:n]
            w=p['work']
            dose=(y[0]-2)%7
            require(w==m['work'] and
                    m['prefix']==p['prefix']==sha([x,y]) and w['orders']==n and w['offset']==dose)
            require(m['spec']==w['medoid'])
            c,u=calibrate(trajectory(BASELINE,x)[0][:,-1],y)
            direct=dose<=1 and c==dose and u[c]==n
            if dose in (0,1):
                require(w['literal_checks']==n)
            if direct:
                require(w['literal'] and p['spec']==m['spec']==BASELINE)
                measures['literal']+=1
            elif any(len(on(v))>2 for v in x):
                require(w['fallback']=='more than two nonzero commands in an order'
                        and w['general']['minimum']==m['spec'])
                measures['general']+=1
            else:
                masses,loc=check(x,y,m['spec'],p['spec'],w)
                exact[f"{t['g']} {t['k']} {n}"]=masses
                results.append([masses,loc,m['sha'],p['sha']])
                measures['factor_replays']+=1
                measures['single_law']+=int(sum(z>0 for z in masses)==1)
                measures['unique_table_and_law']+=int(sum(masses)==1)
                measures['adopt']+=int(m['spec']!=p['spec'])
                measures['imperfect_paid']+=int(w['hits']<n)
                for k in ('edits','pair_tests','synthetic_paths'):
                    measures[k]+=w[k]
    return dict(stats=dict(measures),digest=sha(results),supports=exact)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('names',nargs='*',default=['rival','single',*NAMES])
    flag=parser.parse_args()
    print(json.dumps({s:replay(flag.root,s) for s in flag.names},sort_keys=True,separators=(',',':')))
