"""Replay a fixed subset of inquiry risk choices without importing grade archives."""
from collections import Counter
from pathlib import Path
import json
import sys

from aliases.review import pool_audit as pool

if __package__:
    from . import verify_preferences as v
else:
    import verify_preferences as v


def run(folder):
    out={}
    receipts=[]
    for buyer in v.BUYERS:
        tapes,fits=(v.p.read(folder,s,buyer) for s in ('tapes','fits'))
        total=Counter()
        for tape,fit in zip(tapes,fits,strict=True):
            if tape['g'] not in (96100,96107):
                continue
            d=tape['data']
            post=pool.Distribution()
            for n,(word,y) in enumerate(zip(d['x'],d['y'],strict=True),1):
                post.accept(word,y)
                if n not in (16,32):
                    continue
                x,z=d['x'][:n],d['y'][:n]
                chosen,work=pool.decision(post,x,z,total)
                cap=fit['caps'][str(n)]
                v.check(cap['prefix']==v.r.sha([x,z]),'risk input')
                v.check(chosen==cap['models']['posterior'] and
                        work['best_full']==cap['models']['full'],'risk selection')
                v.check(all(cap['work'][k]==val for k,val in work.items()),'risk cost and outcomes')
                total.update(caps=1,program_lines=work['program_lines'],
                             proxy_gain=work['hits']-work['full_hits'])
                receipts.append([buyer,tape['g'],tape['k'],n,chosen,work])
        v.check(total['caps']==20,'sample size')
        out[buyer]=total
    return dict(groups=[96100,96107],caps=len(receipts),stats=out,decisions=v.r.sha(receipts))


if __name__=='__main__':
    print(v.r.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('aliases'))).decode())
