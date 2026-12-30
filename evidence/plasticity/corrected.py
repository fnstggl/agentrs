"""Preflight repair entry. Preserve failed attempts and charge observations."""
from racing import race
from bounded import Bounded
from obligations import Repair,Limit,Counter,Program,compile_vm
from inquire import weights
import json,subprocess,time
import numpy as np

def recover(x,y,read,seed,prior,rounds=4,trials=384,cap=2000000):
    start=time.process_time()
    b,m,c=race(None,x,y,trials,seed,prior)
    log=dict(seed=seed,bill=c.tolist(),beam=b.tolist(),fit=m.tolist(),actions=[],rejected=[])
    full=list(zip(x.tolist(),y.tolist()))
    remaining=cap
    def outcome(status,raw=None):
        log.update(status=status,program=raw,cpu=time.process_time()-start,term_calls=cap-remaining)
        return log
    # Respect the original prior. Finite local repair after failure only.
    for index,(g,info) in enumerate(zip(b,m)):
        search=Bounded(g,full,int(info[-1]),remaining)
        try:
            while True:
                offer=search.choose(x.shape[1])
                if offer is None:
                    raw=search.export()
                    log.update(parent=index,work=dict(search.cost))
                    remaining-=search.cost['term_calls']
                    return outcome('consistent',raw)
                w,forecasts=offer
                if len(log['actions'])>=rounds or len(w)>x.shape[1]:
                    remaining-=search.cost['term_calls']
                    log['unresolved']=dict(word=w,alternatives=len(forecasts),work=dict(search.cost))
                    return outcome('ambiguous')
                entry=dict(parent=index,word=list(w),forecasts=forecasts)
                log['actions'].append(entry)
                answer=list(read(list(w)))
                entry['response']=answer
                full.append((list(w),answer))
                search.observe(w,answer)
        except (ValueError,Limit) as err:
            remaining-=search.cost['term_calls']
            log['rejected'].append([index,str(err),dict(search.cost)])
            if isinstance(err,Limit):return outcome('incomplete')
    return outcome('no_fit')

def demonstration():
    from unit_repair import oracle
    from itertools import product
    x=np.array([[4,4],[6,2],[1,7],[8,5]],np.int32)
    y=np.array([oracle(w) for w in x.tolist()])
    report=recover(x,y,oracle,4081,weights())
    print(json.dumps(report))
    if report['program'] is None:return
    cases=[list(w) for w in product(range(9),repeat=4)]
    out=json.loads(subprocess.run(['python','-IB','../deliberation/fresh.py'],
        input=json.dumps([[report['program']],cases]),text=True,capture_output=True,check=True).stdout)[0]
    print(json.dumps(dict(consistent=sum(a==oracle(w) for a,w in zip(out,cases)),total=len(cases))))
if __name__=='__main__':
    demonstration()
