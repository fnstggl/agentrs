"""Same synchronized host. First forecasts must match within the same repair procedure."""
import sys,json,time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier,Lock
from contextlib import ExitStack
import panel
from source import rows as original,check,family

modes=('primary','blind','disagree','passive','forward','direct')
def collect(seed,name,ports):
    t=time.process_time_ns()
    sources=family(seed)
    demo=original(seed+300,16)
    cards=[panel.fragment(demo,sources[a](demo)) for a in ['donor','wrong']]
    donorcpu=time.process_time_ns()-t
    barrier=Barrier(len(modes),timeout=60)
    guard=Lock()
    opened=set()
    def common(s,n,blocked=()):
        if n!=16 or not blocked:
            return original(s,n,blocked)
        check(s==seed+200 and len(blocked)==16)
        with guard:
            opened.update(blocked)
        barrier.wait()
        return original(s,n,sorted(opened))
    panel.rows=common
    def single(mode):
        return panel.run(seed,sources[name],mode,*ports[mode],[a for a,b in cards])
    try:
        with ThreadPoolExecutor(max_workers=len(modes)) as e:
            results=dict(zip(modes,e.map(single,modes),strict=True))
    finally:
        panel.rows=original
    check(all(results[m]['episode']['initial']==results['primary']['episode']['initial'] for m in modes[:4]))
    check(results['blind']['buys'][0]==results['primary']['buys'][0])
    return dict(seed=seed,name=name,donors=cards,donorcpu=donorcpu,arms=results)

if __name__=='__main__':
    first,count=map(int,sys.argv[1:])
    with ExitStack() as stack:
        ports={m:stack.enter_context(panel.child('portal.py')) for m in modes}
        judge=stack.enter_context(panel.child('judge.py'))
        for seed in range(first,first+count):
            for name in ('cascade','mixed','misleading','keep','relabel'):
                t=time.monotonic()
                r=collect(seed,name,ports)
                r['scores']=panel.grade(r,judge)
                r['elapsed']=time.monotonic()-t
                print(json.dumps(r,separators=(',',':')),flush=True)
