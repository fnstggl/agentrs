"""Additional examiner work only. Preserve all original terminations."""
import ctypes as c
from pathlib import Path
from . import census
from .records import (CACHE,ROOT,read,canonical,commit_once,measure,digest,require)
import json


def load_extended():
    f=c.CDLL(str(CACHE/'extended.so')).expand
    f.argtypes=census.native().argtypes
    f.restype=c.c_int
    return f


def run():
    target=ROOT/'extended.json'
    if target.exists():
        return json.loads(target.read_bytes())
    f=load_extended()
    census.native=lambda:f
    data={}
    for b in census.BUYERS:
        old=read('audit-'+b)
        t,z=read('buy-'+b),read('challenge-'+b)
        for (g,k),entry in old.items():
            for n,r in entry.get('results',{}).items():
                if r['verified']:
                    continue
                j=g,k
                key=b+'-'+str(g)+'-'+k+'-'+n
                p=CACHE/(key+'.json')
                v=z[j]['arms']['compatible'+('-cold' if n=='32' else '')]
                require(r['artifact']==v['sha'],'prior')
                if not p.exists():
                    a,fee=measure(census.check,t[j],v,int(n))
                    commit_once(p,canonical(dict(a,cost=fee,artifact=v['sha'],parent=digest(canonical(r)))))
                data[key]=json.loads(p.read_bytes())
    commit_once(target,canonical(data)+b'\n')
    return data


if __name__=='__main__':
    for k,r in run().items():
        print(k,r['verified'],r['cost']['cpu'],r['steps'])
