"""Rebuild each search from its immutable replies. Do not query the meter."""
import sys,time,resource
from work.route import canonical,digest
from lab.graph import check
from .archive import pairs
from .solve import library,acquire,search


def replay(fn):
    keys = []
    for a,_ in pairs():
        g,k,p = a['ix']
        row = a['record']
        cursor = 0
        def ask(line):
            nonlocal cursor
            check(line==row['x'][cursor])
            cursor += 1
            return row['y'][cursor-1]
        x,y,buy = acquire(fn,ask,p,g)
        check(cursor==32 and x==row['x'] and y==row['y'] and canonical(buy)==canonical(row['buy']))
        for n in (16,32):
            choices,stats = search(fn,x[:n],y[:n],750000+g*33+n)
            check(canonical(stats)==canonical(row['checks'][str(n)]) and canonical(choices)==canonical(row['plans'][str(n)]))
        keys.append(a['sha'])
        if len(keys)%30==0:
            print(len(keys),time.process_time(),file=sys.stderr,flush=True)
    return dict(n=len(keys),sha=digest(canonical(keys)))


if __name__=='__main__':
    print(canonical(replay(library(sys.argv[1]))).decode())
    print(time.process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
