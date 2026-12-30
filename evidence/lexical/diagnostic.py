"""Post hoc checks of locked round 2 data. No new learner calls."""
import json
from collections import Counter
from archive import unpack
from review import reach
from second import HERE,path,cases,tape,require,MODES,requests
from audit import Program


def check():
    records=unpack(sorted(HERE.glob('seconddata*.txt')))
    require(set(records)=={path(k,b,m).name for k,b,_ in cases() for m in MODES}|{'grades2.jsonl'})
    for file,body in records.items():
        require((HERE/file).read_text()==body)
    scores=[json.loads(s) for s in records['grades2.jsonl'].splitlines()]
    counts=Counter()
    for job,v in zip(requests(),scores,strict=True):
        k,b,n,a,raw,rows,qs,held=job
        require(v[:4]==[k,b,n,a])
        if raw is None:
            require(v[4:8]==[None,0,0,None])
            counts['missing']+=1
            continue
        import hashlib
        require(v[7]==hashlib.sha256(raw.encode()).hexdigest())
        g=Program.load(raw)
        votes=Counter((pred,int(y)) for w,s in rows for pred,y in zip(g.run(list(map(int,w))),s,strict=True))
        head=[int(votes[i,1]>votes[i,0]) for i in (0,1)]
        outputs=[''.join(str(head[t]) for t in g.run(list(map(int,w)))) for w in qs]
        exact=sum(u==v for u,v in zip(outputs,held,strict=True))
        bits=sum(u==v for u,v in zip(''.join(outputs),''.join(held),strict=True))
        require(v[4:7]==[head,exact,bits])
        counts['regraded']+=1
    print(dict(counts))


def facts(rows):
    return {(w[:j+1],y[j]) for w,y in rows for j in range(len(w))}


def diagnose():
    check()
    for k,b,f in cases():
        if k not in ('csv','shell'):
            continue
        base,held=tape(b)
        initial=[(w,f(w)) for w in base[:8]]
        info={}
        for mode in MODES:
            r=json.loads(path(k,b,mode).read_text())
            rows=initial+[(e['w'],e['y']) for e in r['log']]
            acquired=facts(rows)-facts(initial)
            info[mode]=[len(acquired),sum(len(set(e['w'])) for e in r['log'])]
            if mode!='primary':
                continue
            log=r['log']
            proofs=[]
            for i,e in enumerate(log):
                p=e['proof']
                if not p:
                    continue
                old=facts(rows[:8+i])
                new=facts([rows[8+i]])
                require((p['q']+p['x'],p['prior']) in old)
                require((p['p']+p['x'],p['observed']) in new-old)
                require(p['prior']!=p['observed'])
                require(e['predictions'][0][e['at']]==p['prior'])
                require(e['predictions'][1][e['at']]==p['observed'])
                proofs.append(p)
            suffixes=[e['w'][e['at']+1:] for e in log]
            print(k,b,'forced',len(proofs),'samples after target / zeros',sum(map(len,suffixes)),sum(s.count('0') for s in suffixes))
            for stage,n in [('base',16),('fresh',32)]:
                paid=rows+[(w,f(w)) for w in base[16:n]]
                for arm in ('cold','simple','reverse','last','pooled'):
                    g=Program.load(r[stage][arm]['raw'])
                    require(all(g.run(list(map(int,w)))==list(map(int,y)) for w,y in paid))
                    require(all(reach(g,p['p'])!=reach(g,p['q']) for p in proofs))
                print(stage,'5/5 rebuilds fit and separate every forced pair')
        print('new prefixes, sum distinct symbols over purchases',info)


if __name__=='__main__':
    diagnose()
