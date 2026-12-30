"""Recreate every scripted call, then rerun exported programs in isolation."""
from .independent import unarchive
from .witness import demo,short_first,islice,Random
from .challenge import Margins
from .distinguish import Program,digest
from collections import Counter,defaultdict
import json,subprocess,sys

def verify():
    train,*rows=unarchive('residual_lab/witness.xz.b64')
    models=[Margins(),Margins()]
    for p,entries in zip(models,train['weights']):
        p.w={tuple(k):v for k,v in entries}
    keys={(k,m,fee) for k in [None,*range(16)] for m,fee in [('live',1),('blind',1),('sever',1),('live',1000)]}
    totals=defaultdict(Counter)
    for q in rows:
        seed,mode,fee=q['seed'],q['mode'],q['fee']
        keys.remove((seed,mode,fee))
        r,raw=demo(models,seed,mode,fee)
        r['program']=json.loads(raw) if raw else None
        assert q==json.loads(json.dumps(r))
        t=totals['constant_'+mode+str(fee) if seed is None else mode+str(fee)]
        t['episodes']+=1
        if not raw:
            t['refused']+=1
            continue
        words=list(islice(short_first(),120))
        if seed is not None:Random(seed).shuffle(words)
        t['experiments']+=len(q['paid'])-8
        t['symbols']+=sum(len(w) for w,y in q['paid'])
        for j,record in enumerate(q['records']):
            t['solver_calls']+=sum(v['calls'] for v in record['search'])
            t['rejected']+=sum(g is None for g in record['alternatives'])
            i=record['choice']
            if i is None:break
            y=q['paid'][8+j][1]
            t['changed']+=int(record['forecasts'][i]!=y)
        t['outside_interlock']+=int(len(q['program']['initial'])>1 or len(q['program']['nodes'])>32)
        job=json.dumps([{'chosen':raw},q['paid'],words[56:80]])
        ans=json.loads(subprocess.check_output([sys.executable,'-I','-B','-S','residual_lab/multibit_child.py'],input=job,text=True))['chosen']
        assert ans[0]==q['artifact']
        assert all(ans[1][v]==(ans[2]>>i&1) for i,v in enumerate(q['forecast']))
        t['correct']+=sum((ans[2]>>i&1)==v for i,v in enumerate(q['observed']))
        t['goals']+=24
    assert not keys
    return dict(totals)
if __name__=='__main__':print(json.dumps(verify(),indent=1))
