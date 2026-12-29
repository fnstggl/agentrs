"""Two answers to the same query. Count SQLite VM progress events, never wall time.
Only fresh in-memory synthetic data. The scorer, not the learner, knows each test profile.
"""
import itertools, json, random, sqlite3, sys
N=1024
STEP=16
PAIRS=[("a","b"),("b","c"),("c","a"),("a,b","c"),("c,b","a"),("b,a","c,a"),("c","b,a"),("b,c","a,c")]
SQL=["SELECT sum(v) FROM t INDEXED BY i%d WHERE a BETWEEN ? AND ? AND b BETWEEN ? AND ? AND c BETWEEN ? AND ?"%k for k in (0,1)]
def make_rows(seed,side,dependent,shift):
    r=random.Random(seed)
    exponent=r.uniform(1.45,2.55) if not shift else r.uniform(2.55,4.25)
    rho=r.uniform(.58,.85) if not shift else r.uniform(.40,.95)
    for i in range(N):
        u=r.random()
        a=u**exponent if side==0 else 1-u**exponent
        b=r.random()
        c=a if dependent and r.random()<rho else r.random()
        if shift:
            b=1-a if r.random()<.37 else b
            c=min(.99999,max(0,c+r.uniform(-.04,.04)))
        yield int(100*a),int(100*b),int(100*c),r.randrange(1,101)
def probes():
    r=random.Random(791372)
    rows=[]
    for i in range(56):
        query=[]
        for j in range(3):
            width=r.choice([4,9,16,25,44,70])
            start=r.randint(0,100-width)
            query.extend([start,start+width-1])
        rows.append(query)
    assert len({tuple(z) for z in rows})==len(rows)
    return rows
def panel(seed,index,side,dependent,shift,q):
    c=sqlite3.connect(':memory:',cached_statements=0)
    try:
        c.execute('CREATE TABLE t(a INTEGER,b INTEGER,c INTEGER,v INTEGER)')
        c.executemany('INSERT INTO t VALUES (?,?,?,?)',make_rows(seed,side,dependent,shift))
        for k,cols in enumerate(PAIRS[index]):
            c.execute('CREATE INDEX i%d ON t(%s)'%(k,cols))
        c.commit()
        steps=0
        def count():
            nonlocal steps
            steps+=1
            return 0
        c.set_progress_handler(count,STEP)
        out=[]
        for query in q:
            result=[]
            for sql in SQL:
                steps=0
                result.append(c.execute(sql,query).fetchone()[0])
                out.append(1+steps)
            assert result[0]==result[1]
        return out
    finally:
        c.close()
def run(smoke):
    q=probes()
    profiles=list(itertools.product(range(8),range(2),range(2)))
    base=[dict(index=i,side=s,dependent=d,work=[panel(100000+97*j+t,i,s,d,False,q) for t in range(3)]) for j,(i,s,d) in enumerate(profiles)]
    rows=[]
    for shift in [False,True]:
        for j,(i,s,d) in enumerate(profiles):
            for t in range(1 if smoke else 4):
                seed=(300000 if smoke else 400000)+int(shift)*10000+97*j+t
                rows.append(dict(seed=seed,shift=shift,profile=j,work=panel(seed,i,s,d,shift,q)))
    return dict(sqlite=sqlite3.sqlite_version,n=N,step=STEP,queries=q,base=base,targets=rows)
if __name__=='__main__':
    print(json.dumps(run('--smoke' in sys.argv),separators=(',',':')))
