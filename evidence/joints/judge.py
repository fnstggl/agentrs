"""Isolated application of stored graphs and new head fits, with no solver imports."""
import sys
import numpy as np
from lab.joints import execute,fit
from .records import archive, canonical, digest, eligible, measure, require, read


def apply(raw,x,y,goals):
    z_fit = execute(raw,x)
    head = fit(z_fit,y)
    z = execute(raw,goals)
    return dict(hash=digest(raw.encode()),z=z.tolist(),fit_z=z_fit.tolist(),
                head=head.tolist(),prefix=digest(canonical([x,y])))


def inspect(f,x,y,goals,truth,valid):
    r,cost = measure(apply,f['raw'],x,y,goals)
    require(f['hash']==r['hash'],'application bytes')
    error = np.square(np.array(r['head'])[r['z']]-truth)
    valid = valid and f['within'] and eligible(cost)
    r.update(cost=cost,within=valid,q=1-float(error.mean()) if valid else 0.,
             long=1-float(error[128:].mean()) if valid else 0.)
    return r


def row(t,g,f,stages=(('16','16',16),('frozen','16',32),('32','32',32))):
    require((t['g'],t['k'])==(g['g'],g['k'])==(f['g'],f['k']),'unit')
    x,y = t['data']['x'],t['data']['y']
    require(t['sha']==f['sha']==digest(canonical([x,y])),'purchases')
    goals = g['x']
    require(g['digest']==digest(canonical(goals)),'goals')
    truth = np.array(g['truth'])/20
    arms = {}
    for arm,trial in f['arms'].items():
        scores = {}
        for label,key,n in stages:
            scores[label] = inspect(trial[key],x[:n],y[:n],goals,truth,t['within'])
        arms[arm] = scores
    return dict(g=g['g'],k=g['k'],sha=t['sha'],goals=g['digest'],
                sentinel=1-float(np.mean((1-2*truth)**2)),arms=arms)


def main(b,stage='fit'):
    t,g,f = read('tapes-'+b),read('goals'),read(stage+'-'+b)
    tag = 'grade-' + ('' if stage=='fit' else stage+'-') + b
    archive(tag,lambda key,k:row(t[key,k],g[key,k],f[key,k]))


if __name__=='__main__':
    main(*sys.argv[1:])
