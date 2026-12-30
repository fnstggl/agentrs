"""Recompute all endpoints on complete histories only."""
import numpy as np
from pathlib import Path
import sys,json
from .graph import check


def report(folder,first=85101):
    rows=[]
    heads=[]
    bills=[]
    for h in range(first,first+8):
        with open(Path(folder)/f'{h}.jsonl') as f:
            head,*trials,end=map(json.loads,f)
        with open(Path(folder)/f'{h}.check') as f:
            graded=list(map(json.loads,f))
        check(len(trials)==len(graded)==36)
        for r,g in zip(trials,graded):
            check(all(r[k]==g[k] for k in ('j','kind','live','h')))
            rows.append({**r,**g})
        heads.append(head)
        bills.append(end)
    draws=np.random.default_rng(851).integers(8,size=(20000,8))
    def paired(delta):
        hist=np.reshape(delta,(8,3)).mean(1)
        ci=np.quantile(hist[draws].mean(1),[.025,.975])
        return [round(float(x),6) for x in (hist.mean(),*ci)]
    out={}
    for kind in ('keep','relabel','sensor','wire','interaction','double'):
        A,B=([r for r in rows if r['kind']==kind and r['live']==v] for v in (True,False))
        check(len(A)==len(B)==24)
        for a,b in zip(A,B):
            check(a['words'][:8]==b['words'][:8] and a['words'][16:]==b['words'][16:])
        for k in ('16','32'):
            scores={name:np.array([r[k][name][0]/128 for r in A]) for name in A[0][k]}
            scores['blind']=np.array([r[k]['online'][0]/128 for r in B])
            x=scores['online']
            out[kind+k]=dict(accuracy={key:round(float(s.mean()),6) for key,s in scores.items()},
              exact={name:sum(r[k][name][1] for r in A) for name in A[0][k]},
              paired={name:paired(x-s) for name,s in scores.items() if name!='online'},
              history=x.reshape(8,3).mean(1).tolist(),
              singleton=sum(r['counts'][k]['count']==1 for r in A),
              top_possible=sum(r['counts'][k]['top_possible'] for r in A),
              unique_minimum=sum(r['counts'][k]['minimum']==1 for r in A),
              selected_at_16=sum(r['counts'][k]['selected'] for r in A),
              ambiguous_median=float(np.median([r['counts'][k]['count'] for r in A])))
    out['cost']=dict(source_words=sum(r['source']['readings'] for r in heads),
                     source_steps=sum(r['source']['moves'] for r in heads),
                     train_steps=sum(r['simulations'] for r in heads),
                     practice_s=sum(r['practice_s'] for r in heads),
                     total_s=sum(r['cpu_s'] for r in bills),rss_kib=max(r['rss_kib'] for r in bills))
    for group,val in [('live',True),('blind',False)]:
        data=[r for r in rows if r['live']==val]
        out['cost'][group]={q:sum(r[q] for r in data) for q in ('acquisition_s','acquisition_steps','words_steps','aux_steps')}
        for k in ('16','32'):
            out['cost'][group][k]={q:sum(r['read'][k][q] for r in data) for q in ('restart_s','restart_steps')}
            out['cost'][group][k]['fit_s_all']=sum(z['fit_s'] for r in data for z in r['read'][k]['arms'].values())
    return out


if __name__=='__main__':
    print(json.dumps(report(*sys.argv[1:2],*map(int,sys.argv[2:])),indent=1))
