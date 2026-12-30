"""Post-hoc replay only. Change the editor holding every purchase fixed."""
import json
from pack import unpack
from source import rows,family,check
from invert import Search,Repair,graph,FLAT,WIDTH,M
from judge import refit
from core import deploy
from audit import truth
from portal import review
import numpy as np

def study(r):
    seed=r['seed']
    k=r['name']
    f=family(seed)[k]
    a=r['arms']['primary']
    x,y=a['words'],a['labels']
    qs=rows(seed+400,128,[w for a1 in r['arms'].values() for w in a1['words']]+rows(seed+300,16))
    labels=f(qs)
    target=np.array(f(np.arange(32768)<<9))>>9
    z,v=r['donors'][0][0]
    donor=tuple(z),v
    result={}
    for name,s in [('intact',Repair(donor)),('forward',Repair(donor,'forward')),('direct',Search(donor)),
                   ('random',Repair(donor,'random')),('absent',Repair()),('wide',Search(donor))]:
        for j in range(8,17):
            i=len(s.words)
            s.observe(x[i:j],y[i:j])
            n=4 if j==8 else 2
            if name=='wide' and j in (8,12,16):
                n+=6
            review(s,n,4 if j%4==0 else 0)
            # Match diagnostic inspection counts in original, independent of buyer.
            snap=s.snapshot()
            if name=='intact':
                ref=a['episode']['initial'] if j==8 else a['episode']['events'][j-9]
                for field in ('best','count','work','opened','contexts','inversions'):
                    check(json.loads(json.dumps(snap[field]))==ref[field])
        idx=snap['best'][0]
        g=graph(idx)
        raw=deploy(g)
        out=[]
        for n in (16,32):
            head,p=refit(raw,x[:n],y[:n],qs)
            exact=int((np.array(head)[truth(g)]!=target).sum())
            whole=sum(l==u for l,u in zip(p,labels,strict=True))
            if name=='intact':
                check(whole==r['scores']['primary'+str(n)][0])
            out.append([whole,exact])
        result[name]=[idx,snap['work'],*out]
    return result

if __name__=='__main__':
    for r in map(json.loads,unpack('trial').splitlines()):
        if r['name'] not in ('keep','relabel'):
            print(json.dumps([r['seed'],r['name'],study(r)],separators=(',',':')),flush=True)
