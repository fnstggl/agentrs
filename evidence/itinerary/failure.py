"""Trace the held programs to the first actual purchase that disproves each one."""
from lab.integer_batch import run,Program
from . import port
from .records import read,canonical,require,RULES


def failures():
    result=[]
    t=read('buy-isolate')
    f=read('challenge-isolate')
    d=read('grade-challenge-isolate')
    for i,r in t.items():
        if i[1] not in RULES[-2:]:
            continue
        v=f[i]['arms']['join']
        mark=d[i]['arms']['join']['16']
        p=Program.load(v['raw'])
        a=((run(p,port.paid(r['x']))[:,-1].reshape(32,2)+mark['head'])%4).tolist()
        require(a[:16]==r['y'][:16],'fit')
        if mark['q']==1:
            continue
        j=next(h for h in range(16,32) if a[h]!=r['y'][h])
        result.append(dict(g=i[0],rule=i[1],sha=v['sha'],choice=v['spec'],head=mark['head'],
                           support=v['work']['count'],order=j+1,query=r['x'][j],forecast=a[j],
                           returned=r['y'][j],q=mark['q'],cold=f[i]['arms']['join-cold']['spec']))
    return result


if __name__=='__main__':
    print(canonical(failures()).decode())
