"""Integration tests. Not a new evaluation panel. Keep every scripted case."""
from .challenge import teach, research, predict
from .distinguish import short_first, digest, Program
from itertools import islice
from random import Random
import json,sys,subprocess

def demo(policies,seed,mode,fee=1):
    rng=Random(seed)
    worlds=list(islice(short_first(),120))
    if seed is None:
        # Original no-change, all-zero response smoke test.
        start=worlds[:8]
        menus=worlds[8:56]
        goals=worlds[56:80]
        answer=lambda w:0
    else:
        rng.shuffle(worlds)
        start=worlds[:8];menus=worlds[8:56];goals=worlds[56:80]
        jump=[[rng.randrange(4) for i in range(2)] for j in range(4)]
        send=[[rng.randrange(2) for i in range(2)] for j in range(4)]
        def answer(w):
            state=0
            for x in w[:-1]:state=jump[state][x]
            return send[state][w[-1]]
    def receive(w,event):
        i=event['choice']
        assert w==event['options'][i]
        assert event['alternatives'][i][1]!=event['forecasts'][i]
        return answer(w)
    paid=[(w,answer(w)) for w in start]
    path=research(paid,lambda i:menus[6*i:6*i+6],goals,receive,policies,mode,16,fee)
    raw=path.pop('raw')
    if raw:
        expected=predict(raw,goals)
        check=Program.load(raw)
        assert all(check.run(list(w))[-1]==y for w,y in path['paid'])
        path.update(artifact=digest(raw),forecast=expected,observed=tuple(map(answer,goals)))
    return dict(seed=seed,mode=mode,fee=fee,**path),raw

def run():
    p=teach(193)
    print(json.dumps(dict(training=p[2],weights=[list(q.w.items()) for q in p[:2]])),flush=True)
    for seed in [None,*range(16)]:
        for mode,fee in [('live',1),('blind',1),('sever',1),('live',1000)]:
            q,raw=demo(p,seed,mode,fee)
            if fee==1000:assert len(q['paid'])==8
            if raw:
                for j,rec in enumerate(q['records']):
                    i=rec['choice']
                    if i is None:break
                    y=q['paid'][8+j][1]
                    post=rec['prior'] if rec['forecasts'][i]==y else rec['alternatives'][i][0]
                    assert post==(q['records'][j+1]['prior'] if j+1<len(q['records']) else q['artifact'])
            print(json.dumps(dict(q,program=json.loads(raw) if raw else None),separators=(',',':')),flush=True)
if __name__=='__main__':run()
