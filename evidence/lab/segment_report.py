"""Replay all registered sessions and independently recount scores."""
from pathlib import Path
import json,sys
from .context_report import read, basic, summary, totals, support
from .context_study import grade,trace
from .segmented import run,cold
from .context_graph import run as old

def report(folder):
    if not __debug__:
        raise ValueError("assertions required")
    groups={'terminal':[], 'remapping':[]}
    for h in range(8):
        rows=read(folder/f'seg{h}.jsonl',16)
        scores=read(folder/f'score{h}.jsonl',16)
        for i,(r,v) in enumerate(zip(rows,scores,strict=True)):
            kind=('terminal','remapping')[i%2]
            seed=41000000+100*h+i//2
            b,t,d=basic(r,seed,kind)
            assert grade(r)==v
            for arm in ('live','old','random'):
                z=r if arm=='live' else r['other'][arm]
                data=d[:16] if arm=='live' else d[:8]+z['extra']
                it=iter(data[8:])
                def ask(w):
                    x,y=next(it)
                    assert list(w)==x and trace(t,x)==y
                    return y
                fn=old if arm=='old' else run
                g,_,events,_,pool=fn(b,data[:8],ask,seed,**({'mode':'random'} if arm=='random' else {}))
                assert next(it,None) is None
                assert g==(r['graphs']['fresh'] if arm=='live' else z['graph'])
                assert json.loads(json.dumps([events,pool]))==[z['events'],z['hyp']]
            for a in ('clock','separate','no_prior'):
                assert cold(b,d[:16],a)[0]==r['graphs'][a]
            assert cold(b,d)[0]==r['late']['fresh32']
            assert cold(b,d[:8]+r['other']['old']['extra'])[0]==r['other']['old_new']['graph']
            groups[kind].append((r,v['scores']))
    result={}
    for k,rows in groups.items():
        rs,vs=zip(*rows)
        result[k]=dict(scores=summary(vs),support=support([r['hyp'] for r in rs]),
                       costs={a:totals([r['costs'][a] for r in rs]) for a in rs[0]['costs']},
                       cuts=sum(r['edge'] is not None for r in rs),
                       cpu_ns=sum(r['cpu_ns'] for r in rs))
    return result

if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=1,allow_nan=False))
