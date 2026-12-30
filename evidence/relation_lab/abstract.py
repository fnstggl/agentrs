"""Induce predicates, erase names and extract substitutions from equations."""
from synth import *
from itertools import product,permutations

def minimal(sets):
    out=[]
    for a in sorted(set(sets),key=lambda x:(len(x),x)):
        if not any(all(x in a for x in b) for b in out):
            out.append(a)
    return tuple(sorted(out))

def distribute(groups):
    return minimal(tuple(sorted(set(xs))) for xs in product(*groups))

def fit(w,y):
    """Each clause is necessary. Cover all observed negatives by their conjunction."""
    want=truth(y)
    if not want or all(y):raise ValueError('unidentified constant')
    trials=0
    for depth in (0,1):
        atoms=descendants(depth)
        tab=dict(zip(atoms,masks(matrix(atoms,w))))
        full=(1<<len(w))-1
        parts=[]
        def cover(start,s,group):
            nonlocal trials
            trials+=1
            if s&want==want:
                if s!=full:
                    parts.append((s,group))
                return
            if len(group)>=3:return
            for j in range(start,len(atoms)):
                a=atoms[j]
                if tab[a]&want&~s:cover(j+1,s|tab[a],group+(a,))
        cover(0,0,())
        # Eliminate identical observed conditions by minimal length.
        unique={}
        for mask,c in sorted(parts,key=lambda v:(size((v[1],)),v[1])):
            unique.setdefault(mask,c)
        live=full
        terms=[]
        for _ in range(6):
            if live==want:break
            if not unique:break
            mask,c=min(unique.items(),key=lambda item:((live&item[0]).bit_count(),size((item[1],)),item[1]))
            if live&mask==live:break
            terms.append(c)
            live&=mask
        if live==want:
            g=distribute(terms)
            check(pred(g,tab)==want)
            return g,trials
    return None,trials

def used(g):
    return tuple(sorted({i for c in g for a in c for i,x in enumerate(a[:6]) if x}))

def swap(g,ids):
    old=used(g)
    def atom(a):
        v=[0]*6+[a[-1]]
        for i,j in zip(old,ids,strict=True):v[j]=a[i]
        return canonical(tuple(v))
    return stamp(tuple(tuple(atom(a) for a in c) for c in g))

def anonymous(g):
    return min(swap(g,p) for p in permutations(range(len(used(g)))))

def fragments(gs):
    result=set()
    for g in gs:
        # A standalone equality can be solved for a variable. Fragment
        # consists of anonymous signed operands, with no original positions.
        if len(g)!=1 or len(g[0])!=1:continue
        a=g[0][0]
        for i,v in enumerate(a[:6]):
            if abs(v)!=1 or a[-1]:continue
            f=tuple(sorted(-v*x for j,x in enumerate(a) if i!=j and x))
            if len(f)>1:result.add(f)
    return sorted(result)

def substitute(g,slot,f):
    """Inline an inferred expression wherever this input is referenced."""
    n=len(used(g))
    if n+len(f)-1>6:return None
    out=[]
    for clause in g:
        terms=[]
        for a in clause:
            v=list(a)
            v[slot]=a[slot]*f[0]
            for j,c in enumerate(f[1:]):
                v[n+j]=a[slot]*c
            # Unsatisfiable on positive integers. No host evaluation.
            lo=v[-1]+sum(t for t in v[:-1] if t>0)
            hi=v[-1]+sum(t for t in v[:-1] if t<0)
            if (min(v[:-1])>=0 and lo>0) or (max(v[:-1])<=0 and hi<0):break
            terms.append(canonical(tuple(v)))
        else:out.append(tuple(sorted(set(terms))))
    if not out:return None
    return anonymous(minimal(out))

def make(roots,fs,budget=2):
    # Breadth by symbolic substitution before enumerating bindings.
    origins={a:(0,None,None,None) for a in roots}
    queue=list(roots)
    tries=0
    for step in range(1,budget+1):
        todo=[]
        for g in queue:
            for slot in used(g):
                for f in fs:
                    tries+=1
                    v=substitute(g,slot,f)
                    if v is not None and v not in origins:
                        todo.append(v)
                        origins[v]=(step,g,slot,f)
        queue=todo
    seen={}
    proposed=0
    for t,info in origins.items():
        for p in permutations(range(6),len(used(t))):
            proposed+=1
            g=swap(t,p)
            seen.setdefault(g,(t,info[0]))
    return seen,origins,dict(substitutionTrials=tries,bindings=proposed,unique=len(seen))

if __name__=='__main__':
    from host import bind,passive
    import time
    clock=time.process_time()
    log=[]
    roots=[]
    for j,name in enumerate(['product','align','join','stack','pair']):
        # Only rows and replies enter fit(). The name stays in the audit.
        p=Random(j+82318).sample(range(6),6)
        w=passive(78329+j,512)
        f=bind(name,p)
        y=list(map(f,w))
        g,trials=fit(w,y)
        if g:roots.append(anonymous(g))
        log.append(dict(task=name,columns=p,labels=''.join(map(str,y)),code=g,attempts=trials))
    fs=fragments(roots)
    before=time.process_time()
    gs,origin,work=make(roots,fs)
    print(json.dumps(dict(roots=roots,fragments=fs,log=log,work=work,fitCPU=before-clock,
                          bindCPU=time.process_time()-before,templates=len(origin)),separators=(',',':')))
