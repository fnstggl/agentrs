"""Use the shared posterior to value uncertainty about separating designs."""
from itertools import combinations, product
import json
import sys
import numpy as np
from lab.joints import LEVELS
from .design import pair,proposals
from .infer import design,compile_bits,update
from .synthesis import STRUCTURES,ENDS,N,mass
from . import interface
from .records import (archive, setup, receipt, read, path, require, digest, canonical, ROOT,
                      eligible,measure)

POLICIES = ('seeker','flat','scramble','known')


def prior(pi,weights):
    p = {'seeker':'late','flat':'uniform','scramble':'late_shuffled'}
    if pi in p:
        return mass(weights[p[pi]])
    require(pi=='known','prior name')
    a = np.zeros(N)
    for j in (4,5):
        a[ENDS[j]:ENDS[j+1]] = .2/(ENDS[j+1]-ENDS[j])
    a[-2:] = [.4,.2]
    return a


def menu():
    words = proposals()
    for i,j in product(range(2),repeat=2):
        for n in (2,3):
            for ks in combinations(range(5),n):
                for dirs in product(range(2),repeat=n):
                    words.append([i,2+j]+[pair(k,d,1-d) for k,d in zip(ks,dirs)])
    return words


class Buyer:
    def __init__(self):
        self.tokens = compile_bits(STRUCTURES)
        self.tests = [[3,4]]+[[i,2+j,pair(k)] for k in range(5)
                              for i,j in product((0,1),repeat=2)]
        self.basis = design(self.tokens,self.tests).astype(float)
        require(np.unique(self.basis.T,axis=0).shape[0]==N,'separating set')
        proposed = menu()
        boolean = design(self.tokens,proposed)
        rows = np.sort(np.unique(np.packbits(boolean,axis=1),axis=0,return_index=True)[1])
        self.words = [proposed[i] for i in rows]
        self.a = boolean[rows].astype(float)
        require(self.words[:2]==[[],[0,1]],'opening')
        self.count = len(proposed)

    def setup(self):
        return dict(tested=self.count,proposals=len(self.words),words=digest(canonical(self.words)),
                    basis=self.tests, structures=N, bytes=self.tokens.nbytes+self.basis.nbytes+self.a.nbytes)

    def value(self,w):
        # Per structure, probability mass times probability of one at each clean bit.
        s = w@LEVELS
        d = s[:,1]-s[:,0]
        p = s[:,0].sum()+self.a@d
        z = self.basis@w.sum(axis=1)
        joint = (self.a@(self.basis*d).T)+(self.basis@s[:,0])
        delta = joint-p[:,None]*z
        gain = (delta*delta).mean(axis=1)/(p*(1-p))
        return p,gain,float((z*(1-z)).mean())

    def policy(self,pi,weights,ask):
        x,y,events = [],[],[]
        w = np.repeat((prior(pi,weights)/len(LEVELS))[:,None],len(LEVELS),axis=1)
        for i in range(32):
            p,gain,risk = self.value(w)
            j = i if i<2 else int(np.argmax(np.round(gain,13)))
            q = self.words[j]
            event = dict(p=float(p[j]),gain=float(gain[j]),index=j,risk=risk,options=len(p),
                         state=digest(w.tobytes()),proposals=digest(p.tobytes()+gain.tobytes()))
            events.append(dict(event,prefix=digest(canonical([x,y,q,event]))))
            x.append(q.copy())
            y.append(ask(q.copy()))
            w = update(w,self.a[j],y[-1])
        interface.history(x,y)
        return dict(x=x,y=y,events=events,terminal=digest(w.tobytes()))


def acquire(tester,pi,training,g,k,replay=None):
    from .host import sensor
    p = training[g-340200]
    require(p['h']==g-340200,'history')
    if replay is None:
        port = sensor(g,k)
    records = []
    def ask(w):
        interface.validate(w)
        if replay is None:
            answer = port(w)
        else:
            i = len(records)
            require(w==replay['data']['x'][i],'replay order')
            answer = replay['data']['y'][i]
        records.append((w,answer))
        return answer
    data,cost = measure(tester.policy,pi,p['priors'],ask)
    x,y = data['x'],data['y']
    require(records==list(zip(x,y)),'chronology')
    bill = {str(n):interface.costs(x[:n]) for n in (1,2,4,8,16,32)}
    result = dict(g=g,k=k,cost=cost,bill=bill,practice=digest(canonical(p)),
                  sha=digest(canonical([x,y])),within=eligible(cost) and bill['32']['actions']<=256)
    if replay is None:
        result['data'] = data
    else:
        require(canonical(data)==canonical(replay['data']),'buyer identity')
        require(all(result[a]==replay[a] for a in ('bill','practice','sha')),'repeat metadata')
    return result


def init():
    a = Buyer()
    return a,a.setup()


def main(pi,audit):
    require(pi in POLICIES,'policy')
    tag = ('replay-' if audit else 'tapes-')+pi
    if path(tag).exists():
        read(tag)
        return
    own = read('tapes-'+pi) if audit else None
    practice = json.loads((ROOT/'learning.json').read_bytes())
    model = setup(tag,init)
    archive(tag,lambda g,k:acquire(model,pi,practice,g,k,own[g,k] if audit else None))
    receipt(tag)


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:]==['audit'])
