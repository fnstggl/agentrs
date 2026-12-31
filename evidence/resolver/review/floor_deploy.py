"""Companion deployment check on the registered mathematical-prior sample."""
import json
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import process_time
import numpy as np
from lab.resolver import build,refit
if __package__:
    from . import floor as f
else:
    import floor as f


def fit(x,y,native,K):
    # Public setup is the current process's shared fresh-law Gram matrix
    # and the native library. No learnt state carries from fit to fit.
    start=process_time()
    assert len(x)==len(y)==32 and all(t in (0,1) for t in y)
    orientation=refit(x,y)
    z=f.codes(x)
    Y=np.array([sum((t^orientation)<<j for j,t in enumerate(y[1:]))],np.uint32)
    out,cost,_,_=f.evaluate(native,z,Y,K)
    choices=[['Revise' if i>=1024 else 'Choose',[j for j in range(10) if (i>>j)&1]]
             for i in out[0].tolist()]
    p=build(choices)
    raw=p.dump()
    return cost[0],(len(p.ops),len(p.initial),len(raw)),process_time()-start


def main():
    start=process_time()
    native=f.lib()
    K=f.gram()
    x=f.fixed('coverage')
    setup=process_time()-start
    z=f.codes(x)
    ys=np.concatenate([z[:121],f.world(z).ravel()])
    # Replay the identical oriented tapes through both coding conventions
    # over the sample. The fit normalizes before decision, so alternating
    # the coding leaves the decision law and every result unchanged.
    losses=[]
    times=[]
    sizes=[]
    for j,t in enumerate(ys):
        b=j&1
        y=[b]+[b^(int(t)>>i&1) for i in range(31)]
        loss,measure,seconds=fit(x,y,native,K)
        losses.append(loss)
        times.append(seconds)
        sizes.append(measure)
    report=json.loads(Path(f.__file__).with_suffix('.json').read_text())['cold']
    loss=np.array(losses)
    assert len(loss)==report['calls']
    assert np.allclose(loss[0,0],0,atol=1.e-10)
    assert np.allclose(loss[1:121,1],0,atol=1.e-10)
    for law,offset in [('Choose',0),('Revise',1)]:
        assert abs(loss[121+offset::2,2+offset].mean()-report['results'][law]['mean'])<1.e-10
    peak=getrusage(RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(calls=len(times),max_ops_cells_bytes=np.max(sizes,axis=0).tolist(),
                         sum_cpu=sum(times),setup_cpu=setup,max_fit_cpu=max(times),
                         ineligible=sum(t+setup>15 or peak>4194304 for t in times),
                         peak_kib=peak),indent=2))


if __name__=='__main__':
    main()
