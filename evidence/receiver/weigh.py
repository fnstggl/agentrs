"""Fit relative costs for posterior disagreements using subsequent public replies."""
import json
from pathlib import Path
import resource,sys
import numpy as np
from lab.graph import check
from work.route import atomic,canonical,digest,commit_once
from rollup.practice import now,since
from .disagree import source

MODES = ('live','parity','shuffled')


def weights(theta):
    s = np.exp(theta-np.max(theta))
    return s/s.sum()


def predict(x,y,theta):
    # Within-episode centering compares candidates on the same purchased futures.
    x = x-x.mean(axis=1,keepdims=True)
    y = y-y.mean(axis=1,keepdims=True)
    w = weights(theta)
    residual = (x@w)-y
    grad = (x*residual[:,:,None]).mean(axis=(0,1))
    grad = w*(grad-grad@w)
    return .5*np.square(residual).mean(),grad


def advance(step,state,x,y):
    theta,first,second = state
    value,g = predict(x,y,theta)
    m = .9*first+.1*g
    v = .999*second+.001*g*g
    change = .03*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
    check(np.isfinite(change).all())
    return value,g,np.stack([theta-change,m,v])


def run(root,tag,end=500):
    check(tag in MODES and 0<=end<=500)
    src = root/'outlook'
    prior = json.loads((src/'key').read_bytes())
    check(prior['sources']==source())
    index = json.loads((src/'index').read_bytes())
    check(len(index)==500)
    lock = dict(data=digest(canonical(index)),code=digest(Path('receiver/weigh.py').read_bytes()),
                shifted=tag=='shuffled',prior=prior)
    out = root/('cost-'+tag)
    out.mkdir(exist_ok=True)
    commit_once(out/'lock',canonical(lock))
    path = out/'checkpoint'
    state,steps = np.zeros((3,8)),[]
    if path.exists():
        c = json.loads(path.read_bytes())
        check(c['lock']==lock)
        steps = c['steps']
        state = np.asarray(c['state'])
        check(not steps or state[0].tolist()==steps[-1]['theta'])
    for j in range(len(steps),end):
        t = now()
        data = json.loads((src/f'{j}.json').read_bytes())[0]
        check(digest(canonical(data))==index[j])
        raw = (src/f'{j}.raw').read_bytes()
        check(digest(raw)==data['arrays'])
        a = np.frombuffer(raw,dtype='<i4').reshape(20,64,9)
        x,y = a[:,:,:8]/(256*64),a[:,:,8]/16.
        if lock['shifted']:
            y = np.roll(y,10,axis=0)
        read = since(t)
        t = now()
        objective,g,state = advance(j+1,state,x,y)
        stats = dict(step=j+1,loss=float(objective),grad=g.tolist(),theta=state[0].tolist(),
                     weights=weights(state[0]).tolist(),read=read,update=since(t),
                     peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        steps.append(stats)
        if len(steps)%25==0 or len(steps)==end:
            atomic(path,canonical(dict(lock=lock,steps=steps,state=state.tolist())))
    if len(steps)==500:
        commit_once(out/'steps.json',canonical(steps))
    print(tag,len(steps),weights(state[0]))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
