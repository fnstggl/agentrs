"""Use a learned paired forecast only among frequent-split direct and fork tests."""
import json
import math
from pathlib import Path
import resource
import sys
import time
import numpy as np
import torch
from aggregate.train import key
from lab.graph import check
from lab.retry_credit import initialize,infer
from lab.receiver_probe import openings,charges
from rollup.practice import now,since
from work.route import canonical,digest,commit_once
from .review import solver,toggle
from .host import KINDS,port
from .screen import load,code,lock,grade

EXTRA = ('seek','toggle')


def restore(root,mode='live',step=500):
    d = root/('paired-'+mode)
    receipt = load(d/'lock')
    check(all(digest(Path(p).read_bytes())==tag for p,tag in receipt['files'].items()))
    net = initialize(receipt['mode'])
    net.load_state_dict(torch.load(d/f'{step}.pt',weights_only=True))
    if step:
        check(key(net)==load(d/'steps.json')[step-1]['key'])
    else:
        check(key(net)==key(initialize(receipt['mode'])))
    return net.eval()


def stamp(root):
    src = code()
    for p in ('receiver/inquiry.py','receiver/review/toggle.cpp','receiver/review/toggle.py',
              'lab/retry_credit.py','receiver/practice.md','receiver/train.py'):
        src[p] = digest(Path(p).read_bytes())
    src['learned'] = key(restore(root))
    return src


def vector_hash(*arrays):
    return digest(b''.join(np.asarray(x,dtype='<f4').tobytes() for x in arrays))


class Seek(solver.Posterior):
    def __init__(self,net):
        super().__init__()
        self.net = net

    def propose(self):
        if len(self.data)>=14 or self.route:
            return super().propose()
        start = time.process_time_ns()
        stats,votes,_ = self._solve(1,1)
        n = stats['prior_units']
        logits,temporal,pred,delta = infer(self.net,self.data)
        used = [i for i,v in self.data]
        counts = np.ctypeslib.as_array(votes).astype(np.int64)
        difference = np.abs(n-2*counts)
        difference[used] = 3*n
        mask = np.flatnonzero(difference*5<=n)
        if len(mask):
            options = mask[delta[mask]==delta[mask].max()]
            index = int(options[difference[options].argmin()])
        else:
            index = int(difference.argmin())
        hits = votes[index]
        p = hits/n
        h = -p*math.log2(p)-(1-p)*math.log2(1-p) if 0<p<1 else 0.
        stats.update(eligible_queries=len(mask),forecast=vector_hash(logits,temporal,pred,delta),
                     learned_unsigned=float(pred[index]),paired=float(delta[index]),
                     mode_logit=temporal,fallback=not len(mask),action=index,
                     entropy_bits=h,one_units=n-hits if self.sign else hits,
                     ranked_queries=solver.ACTIONS-len(used),cpu_ns=time.process_time_ns()-start)
        return solver.probe(index),stats


def purchase(p,ask):
    x,y,events,times = [],[],[],[]
    for i in range(32):
        info = {}
        if i<2:
            q = openings()[i]
        else:
            q,info = p.propose()
            times.append(info.pop('cpu_ns'))
        events.append(dict(before=digest(canonical([x,y,q,info])),stats=info))
        bit = ask(q.copy())
        p.append(q,bit)
        x.append(q)
        y.append(bit)
    return dict(x=x,y=y,events=events,bill=charges(x)),times


def run(root,buyer,phase):
    check(buyer in EXTRA and phase in ('buy','16','32'))
    t = now()
    tag = stamp(root)
    net = restore(root) if buyer=='seek' else None
    base = root/phase/buyer
    base.mkdir(exist_ok=True,parents=True)
    folder = root/'buy'/buyer
    if phase!='buy':
        check(load(folder/'key')==tag and len(list(folder.glob('*.json')))==80)
    commit_once(base/'key',canonical(tag))
    if not (base/'setup').exists():
        commit_once(base/'setup',canonical(since(t)))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            dest = base/name
            if dest.exists():
                continue
            t = now()
            bill = {}
            if phase=='buy':
                p = Seek(net) if net is not None else toggle.Posterior()
                tape,elapsed = purchase(p,port(g,k))
                bill.update(acquire=since(t),inference_ns=elapsed)
                data = dict(tape=tape,locks={})
                for n in (16,32):
                    data['locks'][str(n)],bill[str(n)] = lock(tape['x'][:n],tape['y'][:n])
            else:
                data = grade(g,k,int(phase),load(folder/name)[0])
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(dest,canonical([data,bill]))
        print(buyer,phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
