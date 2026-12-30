"""Paired outcome training on public histories. No donor labels or structure in fitted data."""
import json
from random import Random
from time import process_time

import numpy as np
from lab.interlock import all_programs, simulate, scores, check
from lab.induce_register import features, predictions, question
from .host import offers


def practice(h,count=48):
    start=process_time()
    g=all_programs()
    X,Y,Z,U=[],[],[],[]
    histories=[]
    # All practice probes are generated independently of the device.
    # A simulator samples compositions with both prospective joins held out.
    bank = np.flatnonzero((g[:,4]>=0) & (g[:,3]==0) &
            ~((g[:,4]==0)&(g[:,5]==0)) & ~((g[:,4]==1)&(g[:,5]==1)))
    rng = Random(217002+h)
    attempts=0
    for j in range(count):
        truth = g[[int(rng.choice(bank))]]
        def paid(words):
            return simulate(truth,words)[0]
        # Two histories end in the very same frame. Let the candidate
        # register decide whether a query can expose a lost distinction.
        common = [[rng.choice([0,63]) for _ in range(7)]+[63*(n%2)] for n in range(8)]
        words = offers(10000+h,j)
        prefix = common + words[:2*(j%4)]
        queries = words[8:]
        new = offers(30510+h,j)
        rows=paid(prefix)
        values=simulate(g,prefix)
        attempts+=values.size
        loss,heads=scores(values,rows)
        ids = np.flatnonzero(loss==0)
        z = features(g[ids],values[ids],rows,heads[ids])
        pred = predictions(simulate(g[ids],queries),heads[ids])
        commits = predictions(simulate(g[ids],new),heads[ids])
        attempts += len(ids)*(len(queries)+len(new))
        # Commit both predictions before buying the clone replies.
        target=paid(new)
        reward=(commits==target).mean(1)
        X.append(z-z.mean(0))
        Y.append(reward-reward.mean())
        prior=np.zeros(len(ids))
        Z.append(question(pred,prior))
        replies = paid(queries)
        # Same future goals and cost for alternatives. Resolve first
        # consistent program in the conventional ordering for rollout.
        picks=np.argmax(pred==replies,axis=0)
        U.append(reward[picks]-reward[0]-.002)
        histories.append([len(prefix),len(ids),int((replies[::2]!=replies[1::2]).sum())])
    def fit(inputs, labels, scramble):
        x,y = map(np.concatenate,(inputs,labels))
        if scramble:
            y=np.random.default_rng(293+h).permutation(y)
        # No intercept on differences. Centered scores price relative choices.
        return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y).tolist()
    return dict(history=h,rank=fit(X,Y,False),buyer=fit(Z,U,False),
                shuffle=fit(X,Y,True),cost=dict(training_words=sum(d[0]+56 for d in histories),
                proposed_words=attempts,paired_replies=sum(d[2] for d in histories),
                episodes=count,cpu=process_time()-start))


if __name__=='__main__':
    for h in range(20,28):
        print(json.dumps(practice(h)),flush=True)
