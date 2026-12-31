"""Infer an unlabelled mixture of local update equations from prices."""
import numpy as np
from .practice import data
from .collect import ROOT,measure,CACHE
from lab.allot_rule import grammar,truth
from lab.allot import refit
from work.route import canonical,commit_once,require,digest


def decode(x,y):
    a = [q[0][0] for q in x[2:14:4]]
    b = [q[1][0] for q in x[2:6]]
    require(x[2:14]==[[[i]*3,[j]*3] for i in a for j in b],'catalog')
    y = np.asarray(y,float)
    seen = (y[2:14]-y[0])*(1 if y[0]>=0 else -1)>3
    offset,rate = refit(np.r_[0,3*seen],np.r_[y[0],y[2:14]])
    table = seen.reshape(3,4)
    pairs = np.zeros((18,8,6),np.uint8)
    active = np.zeros((18,6),np.uint8)
    for i,(left,right) in enumerate(x[14:]):
        pairs[i,:len(left),:len(right)] = table[np.ix_(
            [a.index(t) for t in left],[b.index(t) for t in right])]
        active[i,:len(right)] = 1
    return pairs,active,offset,rate,y[14:]


def simulate(pairs,active,rules):
    # D01 updates computed in parallel from the local truth functions only.
    trials = len(pairs)
    table = np.array([truth(r) for r in rules],np.uint8).reshape(-1)
    shift = np.arange(len(rules),dtype=np.int32)*16
    state = np.zeros((9,trials,len(rules)),np.uint8)
    for t in range(6):
        old = state.copy()
        for j in range(8):
            diag = old[j]
            idx = (pairs[:,j,t,None]*8+4*(old[j+1]!=diag)+
                   2*(state[j]!=diag)+(diag==j))
            state[j+1] = np.where(active[:,t,None],diag+table[shift+idx],old[j+1])
    return state[8]


def profiles(rows):
    pairs,active,a,b,y = map(np.asarray,zip(*[decode(x,z) for x,z in rows]))
    counts = simulate(pairs.reshape(-1,8,6),active.reshape(-1,6),grammar())
    pred = a[:,None,None]+b[:,None,None]*counts.reshape(len(rows),18,-1)
    def cost(t):
        return ((pred-t[:,:,None])**2).sum(1)/(.18**2*2)
    return cost(y),cost(np.roll(y,1,axis=0))


def em(loss):
    d = loss-loss.min(1,keepdims=True)
    like = np.exp(-np.minimum(d,700))
    prob = np.full(len(grammar()),1/len(grammar()))
    for _ in range(48):
        mass = like*prob
        prob = (mass/mass.sum(1,keepdims=True)).sum(0)+.001
        prob /= prob.sum()
    return prob


def report(loss,valid,p):
    order = sorted(range(len(p)),key=lambda i:(-p[i],sum(t>0 for t in grammar()[i][:4]),
                                               sum(grammar()[i][:4]),grammar()[i]))
    take = order[:2]
    return dict(rules=[list(grammar()[i]) for i in take],mass=p.tolist(),
                fit=float(loss[:,take].min(1).mean()),hold=float(valid[:,take].min(1).mean()),
                unseen_best=float(valid.min(1).mean()),support=[int(u) for u in
                    np.bincount(np.argmin(loss[:,take],axis=1),minlength=2)])


def run():
    all_rows = list(data('cell',0,10500))
    profiles_all = [profiles(all_rows[j:j+50]) for j in range(0,len(all_rows),50)]
    losses,rotated = [np.vstack(u) for u in zip(*profiles_all)]
    # Rotation is by one whole response block within the current training subset.
    early = profiles(all_rows[:10])[1]
    valid = losses[1000:]
    results = {}
    for n in (10,100,1000):
        loss = losses[:n]
        swap = early if n==10 else rotated[:n]
        results[str(10*n)] = {k:report(loss,valid,em(z)) for k,z in (
            ('trained',loss),('rotated',swap),('flat',np.zeros_like(loss)))}
    return dict(results=results,grammar=digest(canonical(grammar())),
                losses=digest(losses.astype('<f8').tobytes()),profiles=len(losses),
                classes=len(grammar()),work_cells=(len(losses)+10)*18*8*6*len(grammar()))


if __name__=='__main__':
    result,c = measure(run)
    for n,row in result['results'].items():
        for k,out in row.items():
            print(n,k,out['rules'],out['hold'],out['support'])
    print(c)
    commit_once(ROOT/'discovery.json',canonical(result)+b'\n')
    commit_once(CACHE/'discovery-cost.json',canonical(c)+b'\n')
