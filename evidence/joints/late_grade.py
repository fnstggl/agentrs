"""Grade new readouts after the late branches with no access to the proposer."""
import numpy as np
from .judge import inspect
from .records import archive,read,require,digest,canonical
from .branches import inputs


def row(t,f,goals):
    require(t['sha']==f['sha']==digest(canonical([t['x'],t['y']])),'purchases')
    require(goals['digest']==digest(canonical(goals['x'])),'goals')
    truth = np.array(goals['truth'])/20
    d = {}
    for name,arm in f['arms'].items():
        x,y = inputs(t,name)
        d[name] = inspect(arm,x,y,goals['x'],truth,t['bill']['total']['actions']<=256)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],goals=goals['digest'],arms=d)


if __name__=='__main__':
    t,f,g = [read('late-'+s) for s in ('tapes','fits','goals')]
    archive('late-grades',lambda i,k:row(t[i,k],f[i,k],g[i,k]))
