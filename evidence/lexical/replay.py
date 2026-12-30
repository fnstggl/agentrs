"""Repeat each learner trajectory from live commitments and compare all but clocks."""
from panel import run, require, jobs, MODES
from audit import read


def stable(x):
    if type(x)==dict:
        return {k:stable(v) for k,v in x.items() if k not in {'host','controlCPU','cpu16','cpuExtra'}}
    if type(x)==list:
        return list(map(stable,x))
    return x


if __name__=='__main__':
    for name,b,f in jobs():
        for m in MODES:
            require(stable(run(m,b,f))==stable(read(name,b,m)))
        print(name,b,len(MODES),'matched',flush=True)
