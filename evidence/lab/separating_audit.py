"""Exploratory, host-only. Track one common counterfactual before the fork."""
from collections import Counter
import json,sys
from pathlib import Path
from .workflow_forensics import latent,ambiguity,compile_machine,view
from .separating_study import ARMS,device,catalog,calibrate
from .context_report import read

def report(root):
    out={k:{a:Counter() for a in ARMS} for k in ('loop','branch','foreign')}
    for h in range(10,18):
        for r in read(root/f'sep{h}.jsonl',41)[1:]:
            k=r['kind']
            if k not in out:continue
            seed=r['seed']
            book=catalog(h)[int(k=='foreign')]
            b,t,_=device(seed,k,book)
            base=calibrate(b,r['shared'][:8])
            m=latent(seed,k,book)
            z=ambiguity(base,m,r['shared'],(t['graph'],t['labels']),k)
            if z:
                i=z['row']
                alt=compile_machine(base,m[:i]+((z['alternative'],m[i][1]),)+m[i+1:])
                assert all(view(alt,w)==tuple(y) for w,y in r['shared'])
            for a in ARMS:
                c=out[k][a]
                u=r['arms'][a]
                if z:
                    c['before']+=1
                    c['excluded']+=int(any(view(alt,w)!=tuple(y) for w,y in u['extra']))
                wrong=not r['scores'][a]['16'][1]
                c['ambiguous_wrong']+=int(wrong and bool(u['ambiguity']))
                for e,(w,y) in zip(u['events'],u['extra'],strict=True):
                    p=e['predictions']
                    if not p:c['empty']+=1
                    elif y not in p:c['no_match']+=1
                    elif y==p[0]:c['first']+=1
                    else:
                        c['other']+=1
                        c['other_then_empty']+=int(e['size']==0)
    return out
if __name__=='__main__':
    print(json.dumps(report(Path(sys.argv[1])),indent=1))
