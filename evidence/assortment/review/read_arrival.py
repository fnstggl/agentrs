"""Reconstruct reserved purchase chronology under the original group pairing."""
import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import numpy as np
if __package__:
    from . import read_rival as rr
    from .read_tapes import archive,check,verify,sha
else:
    import read_rival as rr
    from read_tapes import archive,check,verify,sha


def tapes(root):
    events=Counter()
    search=Counter()
    inputs=archive(root,'buy-late')
    calls=0
    for t in inputs:
        check(t['g']+2000==t['installation'])
        verify('rival',dict(t,g=t['installation']))
        mode,y=rr.registered(t)
        check(t['ok'] and len(t['events'])==32 and t['x'][2]==[255]*3)
        check(mode==int(t['k']=='Sticky'))
        work=Counter(orders=32,mode=mode,actions=160,settings=768,readings=256)
        chosen=[]
        table=None
        for n,(w,event) in enumerate(zip(t['x'],t['events'])):
            check(event['before']==t['seals'][n] and event['n']==n)
            phase=event['phase']
            events[phase]+=1
            if n<2:
                check(phase=='offset' and event['forecast']==y[n].tolist())
            elif n==2:
                check(phase=='leaders')
                if not mode and 6 in y[n]:
                    chosen=[int(np.argmax(y[n]))]
            elif n==3:
                check(phase=='law')
                j=event['item']
                check(event['forecast']==dict(static_at_least=y[2,j],sticky=0))
                check(w[0] ^ w[-1]==1<<j)
            elif chosen:
                if len(chosen)==7:
                    r=Random(234724176+n)
                    check(phase=='known' and w==[r.randrange(1,256) for _ in range(3)])
                    check(y[n].tolist()==event['forecast'])
                else:
                    left=255-sum(2**i for i in chosen)
                    check(phase=='common' and event['remaining']==left and w==[left]*3)
                    if 6 in y[n]:
                        chosen.append(int(y[n].argmax()))
                    else:
                        chosen=[]
            else:
                check(phase=='entropy' and mode==event['mode'])
                if table is None:
                    table=rr.choices(t['x'])[mode]
                    work['table_entries']=255*rr.K
                stats=event['work']
                groups=rr.classes(table[:n],y[:n],stats)
                samples,raw=rr.support(groups,y[:n],stats,224)
                rr.check_menu(w,event,t['x'][:n],mode,samples,raw)
                work.update({k:v for k,v in stats.items() if k!='chosen'})
                work['bound_calls']+=0
                search.update({k:stats[k] for k in ('leaves','nodes','samples','exhausted')})
            calls+=1
        check(t['work']==dict(work))
    return dict(units=len(inputs),purchases=calls,events=events,active=search,seal=sha([r['sha'] for r in inputs]),
                **{q:sum(r[q] for r in inputs) for q in ('moves','fields','replies','resets','extra_moves')})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    print(json.dumps(tapes(cli.parse_args().root),indent=2,sort_keys=True))
