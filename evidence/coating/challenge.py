"""Second reader for both inverse solvers. Isolate selections and refit using rationals."""
from collections import Counter
import sys,json,time,resource
from pathlib import Path
from work.route import canonical,commit_once,digest
from .host import KINDS,source,port
from .review import pair_buyer as buyer,check_meter as reader

HERE = Path(__file__).parent
REVIEW = HERE/'review'
check = reader.check


def load(p):
    return json.loads(p.read_bytes())


def collect(root):
    root.mkdir(exist_ok=True)
    for k in KINDS:
        for g in range(71600,71608):
            path = root/f'{k}-{g}.json'
            if path.exists():
                check(load(path)['id']==[g,k],'case')
                continue
            chosen,tape = buyer.run(port(source(g,k)))
            check(len(tape['x'])<=32,'budget')
            row = dict(id=[g,k],spec=chosen,tape=tape)
            commit_once(path,canonical(row))
    rows = [load(root/f'{k}-{g}.json') for k in KINDS for g in range(71600,71608)]
    return rows


def inspect(g,k,x,y,m,cap):
    truth,a,b,s = reader.stamp(g,k)
    check(2<=len(x)==len(y)<=32 and x[:2]==[[0],[0,0]],'opening')
    terms = reader.bill(x)
    q = reader.goals(g)
    seq = x+q
    target = [reader.value(reader.trace(k,truth,t)[-1],a,b,s) for t in seq]
    check(target[:len(y)]==y,'host')
    raw = reader.assemble(*m)
    values = [reader.execute(raw,t)[-1] for t in seq]
    coeff = reader.fit(values[:cap],y[:cap])
    ans = reader.predict(values[len(y):],coeff,1 if sum(y[:cap])>=0 else -1)
    return dict(program=digest(raw),forecast=digest(canonical(ans)),bill=terms,
                quality=reader.score(ans,target[len(y):]),coeff=[str(c) for c in coeff])


def pairs(fresh):
    out = []
    old = load(REVIEW/'pair_check.json')['rows']
    for start,records in [(71500,old),(71600,fresh)]:
        ids = [(g,k) for k in KINDS for g in range(start,start+8)]
        for (g,k),data in zip(ids,records,strict=True):
            if start==71500:
                check((data['key'],data['kind'])==(g,k),'requested earlier case')
            else:
                check(data['id']==[g,k],'new case')
            tape = data['tape']
            x,y = tape['x'],tape['y']
            check(len(x)==len(y)<=32,'calls')
            if data['spec'] is None:
                out.append(dict(g=g,k=k,miss=True,quality=[0,0,None],bill=reader.bill(x)))
                continue
            # Only the selected model is passed to the standalone compiler.
            model = data['spec'][:2]
            row = inspect(g,k,x,y,model,32)
            row.update(g=g,k=k,at=tape['identified'])
            if start==71500:
                check(row['program']==data['graph']['sha'],'graph')
                check(row['forecast']==data['score']['prediction'],'predictions')
            out.append(row)
    return out


def quotient():
    locks = load(REVIEW/'quotient_locks.json')
    grades = load(REVIEW/'quotient_grades.json')
    check(reader.sha(locks)==grades['locks'],'locks')
    out = []
    for j,(row,grade) in enumerate(zip(locks['rows'],grades['rows'],strict=True)):
        g,k = 71500+j//5,KINDS[j%5]
        check((row['key'],row['case'])==(g,k)==(grade['key'],grade['case']),'case')
        data = {}
        for n in (16,32):
            entry = row['locks'][str(n)]
            for cap in ([16,32] if n==16 else [32]):
                tag = 'fresh'+str(n) if cap==n else 'frozen32'
                result = inspect(g,k,row['x'],row['y'],entry['model'],cap)
                check(result['program']==entry['deployment']['program'],'selected')
                ref = grade['grades'][tag]
                check(result['quality']==ref['held'] and result['forecast']==ref['forecast'],'grade')
                data[tag] = result
        out.append(dict(g=g,k=k,grades=data))
    check(len(out)==40,'all cases')
    return out


if __name__=='__main__':
    start = time.process_time()
    if sys.argv[1]=='acquire':
        result = collect(Path(sys.argv[2]))
    elif sys.argv[1]=='grade':
        result = dict(pairs=pairs(load(HERE/'fresh_inverse.json')),quotient=quotient())
    else:
        raise ValueError('command')
    print(canonical(result).decode())
    print(time.process_time()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
