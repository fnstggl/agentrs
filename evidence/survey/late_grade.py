"""Score final-eight branches with fresh sign readouts. Include every unchanged program."""
import sys
import numpy as np
from lab.traverse import execute,fit
from .relation_grade import unpack
from .records import read,archive,measure,digest,canonical,require,eligible
from .grade import grade_one


def inspect(t,base,goal,learn):
    root=learn['arms']['live']
    require(root['sha']==t['original'] and learn['sha']==t['sha']==base['sha'],'source')
    truth=np.asarray(goal['y'])
    cache={}
    rows={}
    for b,z in t['cases'].items():
        tape=z['tape']
        x,y=tape['x'],tape['y']
        require(x[:16]==base['x'][:16] and y[:16]==base['y'][:16] and
                tape['sha']==digest(canonical([x,y])),'checkpoint')
        frozen=execute(root['raw'],x)
        hit=(frozen*fit(frozen,y)==y).all(1)
        first=None if hit.all() else int(np.flatnonzero(~hit)[0])+1
        require(first is None or first>16,'initial')
        if b in ('late','cross'):
            require(first is None or first>24,'late')
        if b in ('neutral','repeated'):
            require(first is None,'replay')
        result={}
        for n in (24,32):
            log=z['calls'][str(n)]
            require(log['prefix']==digest(canonical([x[:n],y[:n]])),'prefix')
            out={}
            for m in ('frozen','revised','fresh'):
                g=root if m=='frozen' else log[m]
                raw=unpack(g['raw'])
                h=digest(raw.encode())
                require(g['sha']==h,'bytes')
                if m=='revised':
                    require(g['log']['first']==(first if first and first<=n else None),'ordering')
                    if first is None or first>n:
                        require(h==root['sha'],'stability')
                if h not in cache:
                    cache[h]=execute(raw,goal['x'])
                train=execute(raw,x[:n])
                ok=eligible(g['cost']) and eligible(base['cost'],10)
                a=grade_one(train,cache[h],y[:n],truth,ok)
                if m!='frozen':
                    require(a['paid_wrong']==0,'fit')
                code=g['spec'].get('code')
                change='none' if h==root['sha'] else ('field' if code and code==root['spec'].get('code')
                    else 'reference' if code else 'control')
                out[m]=dict(a,change=change,artifact=h,code=code)
            result[str(n)]=out
        rows[b]=dict(first=first,scores=result)
    return rows


def unit(t,base,goal,learn):
    rows,cost=measure(inspect,t,base,goal,learn)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],cases=rows,cost=cost)


if __name__=='__main__':
    goals=read('goals')
    for b in sys.argv[1:]:
        l,q,p=[read(s+'-'+b) for s in ('late','tapes','learn')]
        archive('late-grade-'+b,lambda g,k:unit(l[g,k],q[g,k],goals[g,k],p[g,k]))
        data=read('late-grade-'+b)
        for k in ('Lag','Run'):
            group=[r['cases'] for (_,h),r in data.items() if h==k]
            for family in group[0]:
                rows=[t[family]['scores']['32'] for t in group]
                print(b,k,family,sum(t[family]['first'] is not None for t in group),
                       [sum(t[m]['hits'] for t in rows) for m in ('frozen','revised','fresh')])
