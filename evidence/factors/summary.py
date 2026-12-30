import json
import sys
from pathlib import Path

def summary(panel,grades):
    rows=panel[8:]
    data={(i,k,m,n):v for i,k,m,n,v in grades[8:]}
    assert len(data)==800
    result={'isolated':sum(bool(x) for x in data.values()),'training':grades[:8]}
    for k in ['two','three','keep','relabel']:
        rs=[r for r in rows if r['kind']==k]
        stats={}
        for n in (16,32):
            stats[n]={}
            for m in sorted(set(t for _,_,t,j in data if j==n)):
                v=[data[i,k,m,n] for i in range(101,109)]
                ok=[a for a in v if a]
                stats[n][m]=[sum(a[0] for a in ok),sum(a[1] for a in ok),
                             sum(a[-1] is None for a in ok),len(ok)]
            for r in rs:
                assert all(data[r['id'],k,'live',n]==data[r['id'],k,t,n] for t in ['restore','sham'])
        stats['same_bytes']={v:sum(r['raw']['live']==r['raw'][v] for r in rs)
            for v in ['eight','cold','reverse','all']}
        def table(r,which):
            g=json.loads(r['raw'][which])
            return [a for a in g['nodes'] if a[0]=='gather'][:-1]
        stats['same_tables']={v:sum(table(r,'live')==table(r,v) for r in rs)
            for v in ['eight','cold','all']}
        stats['queries_with_dissent']=sum(len(set(q['prior']))>1 for r in rs for q in r['live']['log'])
        stats['timings_us']={v:sum(r['diagnostics'][v]['us'] for r in rs)
            for v in ['cold','all','reverse','flat','passive']}
        stats['timings_us']['active']=sum(r['live']['us'] for r in rs)
        stats['inexact']=[[r['id'],data[r['id'],k,'live',16][-1]] for r in rs
              if data[r['id'],k,'live',16][-1] is not None]
        result[k]=stats
    return result

if __name__=='__main__':
    print(json.dumps(summary(*[list(map(json.loads,open(p))) for p in sys.argv[1:]]),indent=1))
