"""Post-hoc falsifiers. Give controls the observed stopping length but no
answers or choices. Refit the pooled solver independently and recheck live.
Only an engineering diagnostic. No more than eight additional queries.
"""
from .challenge import *
from .independent import unarchive
from .distinguish import short_first
from itertools import islice
import json,sys,subprocess,time

def test(q,policy):
    rng=Random(q['seed'])
    words=list(islice(short_first(),120))
    rng.shuffle(words)
    start,menus,goals=words[:8],words[8:56],words[56:80]
    T=[[rng.randrange(4) for _ in range(2)] for i in range(4)]
    O=[[rng.randrange(2) for _ in range(2)] for i in range(4)]
    def answer(w):
        s=0
        for x in w[:-1]:s=T[s][x]
        return O[s][w[-1]]
    rows=[(w,answer(w)) for w in start]
    assert [[list(w),v] for w,v in rows]==q['paid'][:8]
    def stage(arm,raw,data):
        if not raw:return None
        a,h,values=json.loads(subprocess.check_output([sys.executable,'-I','-B','-S','residual_lab/multibit_child.py'],
            input=json.dumps([{arm:raw},data,goals]),text=True))[arm]
        return dict(digest=a,head=h,pred=values,correct=sum((values>>i&1)==answer(w) for i,w in enumerate(goals)))
    used=len(q['paid'])-8
    results={}
    for mode in ('live','blind','first','impact','disagreement'):
        data=rows.copy()
        raw,b=solve(data,cap=5000)
        trace=[];calls=b['calls']
        for i in range(used):
            offers=menus[6*i:6*i+6]
            base,before,attempts,f=build(data,raw,offers,goals)
            calls+=sum(bill['calls'] for alt,bill in attempts)
            possible=[j for j,(alt,bill) in enumerate(attempts) if alt]
            if mode=='live':
                j=q['records'][i]['choice']
                assert j in possible and digest(raw)==q['records'][i]['prior']
            elif mode=='first':j=0
            elif mode=='blind':j=max(range(6),key=lambda j:policy.value(blind(offers[j])))
            elif not possible:j=0
            elif mode=='impact':
                j=max(possible,key=lambda j:sum(a!=b for a,b in zip(before,predict(attempts[j][0],goals))))
            else:
                votes=[predict(g,offers) for g in dict.fromkeys([raw]+[a for a,b in attempts if a])]
                j=max(possible,key=lambda j:min(sum(a[j] for a in votes),sum(1-a[j] for a in votes)))
            w=offers[j]
            y=answer(w)
            trace.append([j,base[j],y])
            data.append((w,y))
            if y!=base[j]:
                raw=attempts[j][0]
                if not raw:
                    raw,b=solve(data,cap=1000000)
                    calls+=b['calls']
                    assert raw
            assert predict(raw,[w for w,t in data])==tuple(t for w,t in data)
        if mode=='live':assert digest(raw)==q['artifact']
        cold,b=solve(data,cap=1000000)
        assert cold and len(data)==len(q['paid'])
        results[mode]=dict(trace=trace,symbols=sum(len(w) for w,y in data),calls=calls,cold_calls=b['calls'],
                           live=stage(mode,raw,data),cold=stage(mode,cold,data))
    return results
if __name__=='__main__':
    train,*rows=unarchive('residual_lab/witness.xz.b64')
    p=Margins()
    p.w={tuple(k):v for k,v in train['weights'][1]}
    for q in rows:
        if q['mode']=='live' and q['fee']==1 and q['seed'] is not None:
            print(json.dumps(dict(seed=q['seed'],result=test(q,p)),separators=(',',':')),flush=True)
