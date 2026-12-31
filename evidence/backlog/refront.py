"""Unrestricted selection is allowed only during retrospective diagnosis."""
import sys
import numpy as np
from . import frontier,host
from .records import read,archive,measure,require


def scan(t,r):
    g,k=t['g'],t['k']
    require((r['g'],r['k'],r['sha'])==(g,k,t['sha']),'tape')
    goal=host.goals(g,k)
    results={}
    for n,tag in [(16,'live'),(32,'live-cold')]:
        bank=np.array(r['arms'][tag]['work']['weights'])
        require(bank.shape==(18,14),'choices')
        results[n]=frontier.evaluate(bank,n,t,goal)
    return results


def unit(t,r):
    z,c=measure(scan,t,r)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],rows=z,cost=c)


if __name__=='__main__':
    for name in sys.argv[1:]:
        tapes=read('buy-'+name)
        fitted=read('rebind-'+name)
        archive('refront-'+name,lambda g,k:unit(tapes[g,k],fitted[g,k]))
