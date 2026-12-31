"""Replay published proposal generation and record pre-vote PRNG state for review."""
import ctypes as ct
import subprocess
from . import bank
from .records import ROOT,CACHE,read,archive,require,measure,canonical,digest


def instrument():
    cpp=(ROOT/'bank.cpp').read_text()
    take='*nwin=s.center();'
    require(cpp.count(take)==1,'vote location')
    src='static unsigned long long status_word;\n'+cpp.replace(take,'status_word=p.rng.s;'+take)
    src+='\nextern "C" unsigned long long before_vote(){ return status_word; }\n'
    dest=CACHE/'audit.so'
    subprocess.run(['c++','-std=c++17','-O3','-march=native','-fPIC','-shared','-x','c++',
                    '-I',str(ROOT),'-','-o',str(dest)],input=src.encode(),check=True)
    lib=ct.CDLL(str(dest))
    lib.sample_bank.argtypes=bank.native().sample_bank.argtypes
    lib.sample_bank.restype=None
    lib.before_vote.argtypes=[]
    lib.before_vote.restype=ct.c_ulonglong
    bank.native=lambda:lib
    return lib


def run(name,lib):
    t=read('buy-'+name)
    z=read('conditional-'+name)
    def unit(g,k):
        result={}
        for key,G in z[g,k]['banks'].items():
            kind,n=key.split('-')
            x,y=t[g,k]['x'][:int(n)],t[g,k]['y'][:int(n)]
            group,c=measure(bank.generate,x,y,kind)
            require(group=={a:v for a,v in G.items() if a not in ('cost','sha')},'bank replay')
            require(digest(canonical(group))==G['sha'],'bank identity')
            result[key]=dict(before=lib.before_vote() if group['mode'] else None,sha=G['sha'],cost=c)
        return dict(g=g,k=k,banks=result)
    archive('recover-'+name,unit)


if __name__=='__main__':
    lib=instrument()
    for name in ('design','uniform'):
        run(name,lib)
