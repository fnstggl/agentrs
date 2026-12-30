"""Challenge the single truncated onset search and the two archive overflows."""
from . import thermal_inverse,statistical
from .report import read
from lab.graph import check
from .sim import Trial,forecast
from . import host
from .local import sha
import json
import numpy as np


def retry():
    subset=read(7)
    case=subset[1]
    data=case['paths']['fixed']
    check((case['kind'],case['noisy'],data['solves']['16']['join']['stopped'])==('lag',False,4))
    bank,info=thermal_inverse.recover(data['paid'][:16],case['weights'],limit=50000000)
    info.update(host=case['graph'] in bank)
    contrasts={}
    for r in subset[4:6]:
        w=r['weights']
        p=r['paths']['fixed']
        check(p['solves']['16']['tempered']['archive_capped'])
        graphs,stats=statistical.bank(p['paid'][:16],w,True)
        check(graphs[0]==p['frozen']['tempered'] and stats['support']==32)
        trials=[Trial(p['paid'][:n],w,True) for n in (16,32)]
        costs=[t.score(graphs) for t in trials]
        check(all(np.isclose(a['log_likelihood'],128*np.log(6/16)-b)
                   for a,b in zip(stats['scores'],costs[0])))
        samples=host.stream(7,'goals',128,16)
        pred=forecast(graphs,w,samples)
        actual=forecast([r['graph']],w,samples)[0]
        hits=(pred[:,:,-1]==actual[:,-1]).sum(1)
        contrasts[r['kind']]=dict(seen=stats['support_seen'],archive=sha(graphs),
            likelihood_cost=costs[0].tolist(),compatible32=(costs[1]<1e6).tolist(),
            terminal=hits.tolist(),ties=int((costs[0]==costs[0][0]).sum()),
            frames=stats['frames'],proposals=stats['proposals'])
    return dict(join=info,archives=contrasts)


if __name__=='__main__':
    print(json.dumps(retry(),sort_keys=True,separators=(',',':')))
