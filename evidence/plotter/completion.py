"""Use all observed basis contacts when finishing the early partial layout."""
import sys
from . import pair,grade,host,port
from .records import measure,read,archive,digest,canonical,require,eligible
from .compile import emit

START=806400


def complete(m,p,y):
    h=y[0][0]
    target=[v^h for v in y[2]]
    p=p.copy()
    counts=[0,0]
    def visit(j,r,c,mask):
        if j==32:
            return True
        key=pair.SINGLE[j]
        old=p[key]
        candidates=[old] if old else [v for v in range(1,49) if v not in p]
        for v in candidates:
            counts[0]+=1
            a=(r+v//7)%7
            b=(c+v%7)%7
            bit=1<<(a*7+b)
            if int(bool(mask&bit))!=target[j]:
                counts[1]+=1
                continue
            p[key]=v
            if visit(j+1,a,b,mask|bit if m==2 else mask^bit):
                return True
            p[key]=old
        return False
    require(visit(0,0,0,1),'no completion')
    spare=iter(sorted(set(range(1,49))-set(p)))
    return [m,[v or next(spare) for v in p]],counts


def release(x,y,kind):
    a,log=pair.solve(x,y)
    extra=[]
    if kind=='feasible' and a[0]>=2:
        a,extra=complete(a[0],log['partial'],y)
    return dict(emit(a),work=log,visits=extra,prefix=digest(canonical([x,y])))


def purchase(g,k):
    spec,h=host.device(g,k)
    x,y,events=[],[],[]
    def take(word):
        port.check(word,len(x))
        events.append(digest(canonical([x,y,word])))
        x.append(word.copy())
        y.append(host.report(spec,h,word))
    for w in port.OPEN:
        take(w)
    m,_=pair.anchors(y)
    if m<0:
        take(pair.SINGLE)
        mode,_,key=pair.parse(x,y)
        for a,b in pair.blocks(key)[:5]:
            take(pair.word(mode,key,a,b))
    else:
        while len(x)<8:
            take(pair.TAIL)
    return dict(x=x,y=y,events=events,sha=digest(canonical([x,y])),orders=8,moves=216,keys=200)


def unit(g,k):
    t,c=measure(purchase,g,k)
    calls={}
    for m in ('sorted','feasible'):
        caps={}
        for n in (4,8):
            z,a=measure(release,t['x'][:n],t['y'][:n],m)
            caps[n]=dict(z,cost=a)
        calls[m]=caps
    return dict(t,g=g,k=k,arms=calls,cost=c,ok=eligible(c))


def evaluate(t):
    g,k=t['g'],t['k']
    goal=host.goals(g)
    gold=host.flags(*host.device(g,k),goal)
    out={}
    for m,arms in t['arms'].items():
        scores={}
        for j,z in arms.items():
            n=int(j)
            v=grade.grade_one(t,z,n,goal,gold)
            errs=[]
            for i in range(n):
                q=grade.predict(z['raw'],[t['x'][i]])[0]^v['head']
                errs.append(int((q!=t['y'][i]).sum()))
            require(m!='feasible' or not sum(errs),'missed paid evidence')
            scores[n]=dict(v,paid=errs,moves=sum(len(x)+2 for x in t['x'][:n]))
        out[m]=scores
    return dict(g=g,k=k,sha=t['sha'],arms=out)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        archive('completion',unit,start=START)
    elif sys.argv[1]=='grade':
        cases=read('completion',START)
        archive('grade-completion',lambda g,k:evaluate(cases[g,k]),start=START)
    else:
        raise ValueError('action')
