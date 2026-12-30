"""Independent finite terminal-bit diagnostics. Read public records only."""
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import json

LAWS=("iid3","iid4","copy")
ROOT=Path("splice")


def check(ok,why):
    if not ok:
        raise ValueError(why)


def canonical(v):
    return json.dumps(v,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def digest(x):
    return sha256(canonical(x)).hexdigest()


def same(a,b,why):
    check(canonical(a)==canonical(b),why)


def source(law,index):
    seed=f"splice/check/{law}/{index}"
    rng=Random(seed+"/device")
    if law=="copy":
        roles=[0,1,2]
        rng.shuffle(roles)
        read=rng.choice((lambda x,y:x,lambda x,y:y,lambda x,y:x==y,lambda x,y:x*y))
        polarity=rng.randrange(2)
        reset=rng.randrange(4)
        def update(state,j):
            x,y=divmod(state,2)
            return (2*(1-x)+y,3*x,0)[roles[j]]
        transitions=[update(v,j) for v in range(4) for j in range(3)]
        bits=[polarity^int(read(*divmod(v,2))) for v in range(4)]
    else:
        n=int(law[-1])
        reset=0
        transitions=[rng.randint(0,n-1) for _ in range(3*n)]
        bits=[rng.randint(0,1) for _ in range(n)]
    def answer(word):
        v=reset
        for j in word:
            v=transitions[3*v+j]
        return bits[v]
    rng=Random(seed+"/words")
    initial=[(j,) for j in rng.sample((0,1,2),3)]
    def fresh(low,high):
        return tuple(rng.choice((0,1,2)) for _ in range(rng.randint(low,high)))
    while len(initial)<32:
        if len(initial)%2:
            q=rng.choice([w for w in initial if len(w)<=7])+(rng.randrange(3),)
        else:
            q=fresh(2,8)
        if q not in initial:
            initial.append(q)
    goals=[]
    while len(goals)<64:
        q=fresh(2,8) if len(goals)<32 else fresh(9,14)
        if q not in initial and q not in goals:
            goals.append(q)
    rename=lambda s:reset if s==0 else 0 if s==reset else s
    ref=[rename(transitions[3*rename(s)+x]) for s in range(len(bits)) for x in range(3)]
    decoder=[bits[rename(v)] for v in range(len(bits))]
    return [[w,answer(w)] for w in initial],goals,list(map(answer,goals)),ref,decoder


def step(t,w):
    v=0
    for x in w:
        v=t[3*v+x]
    return v


def witness(rows):
    paid={tuple(w):y for w,y in rows}
    options=[]
    for a,ya in paid.items():
        for b,yb in paid.items():
            if ya!=yb or a==b:
                continue
            for u,f in paid.items():
                if not f and len(u)>len(a) and u[:len(a)]==a:
                    v=u[len(a):]
                    if paid.get(b+v)==1:
                        options.append((len(v),len(a)+len(b),a,b,v))
    return min(options)[2:] if options else None


def majority(tokens,bits):
    weights=Counter(zip(tokens,bits,strict=True))
    default=int(2*sum(bits)>len(bits))
    return [int(weights[s,1]>weights[s,0]) if weights[s,0]+weights[s,1] else default for s in range(16)]


def floor(tokens,bits):
    # Minimize over all state-wise Boolean readouts. Ties can take either bit.
    return sum(min(sum(y==target and z==s for z,y in zip(tokens,bits,strict=True)) for target in (0,1))
               for s in set(tokens))


def reconstruct(law,index):
    rows,goals,truth,ref,bits=source(law,index)
    words,answers=zip(*rows)
    check(len(set(words+tuple(goals)))==96,"duplicate word")
    check(all(bits[step(ref,q)]==v for q,v in [*rows,*zip(goals,truth)]),"reset label")
    features=[lambda q:0,lambda q:q[-1],lambda q:3*((0,)+q)[-2]+q[-1],lambda q:step(ref,q)]
    out=dict(law=law,index=index,sha=digest([rows,goals,truth]),data=[])
    floors=[floor(list(map(fn,goals)),truth) for fn in features]
    out.update(last_floor=floors[1],true_refit_floor=floors[3])
    for n in (16,32):
        q,y=words[:n],answers[:n]
        hits=[]
        for i,fn in enumerate(features):
            head=majority(list(map(fn,q)),y)
            hits.append(sum(head[fn(g)]==v for g,v in zip(goals,truth)))
            check(hits[-1]<=64-floors[i],"readout lower bound")
        out["data"].append(dict(n=n,events=sum(map(len,q)),immediate=floor(list(map(features[1],q)),y),
                                witness=witness(rows[:n]),hits=hits))
    return out


def deployed(table,rows,goals,truth):
    if table is None:
        return dict(raw=None,hits=0)
    check(3<=len(table)<=48 and len(table)%3==0 and
          all(type(v) is int and 0<=v<len(table)//3 for v in table),"table")
    t=table if len(table)>3 else table+[0]*3
    raw=dict(initial=[0],nodes=[["input"],["read",0],["affine",1,3,0],["combine",2,0],
                               ["gather",3,t],["write",0,4]],out=4)
    h=majority([step(t,q) for q,y in rows],[y for q,y in rows])
    return dict(raw=digest(raw),fit=sum(h[step(t,q)]==y for q,y in rows),
                hits=sum(h[step(t,q)]==y for q,y in zip(goals,truth,strict=True)))


def controls(d):
    pairs=[[u,u^v,v] for u,v in product(range(2),repeat=2)]
    point=deployed([0]*3,[((0,),1)],[(2,1,2)],[1])
    same(d,dict(constant=point,pairs=pairs,
         optimum=[4-floor([tuple(p[:j]) for p in pairs],[p[-1] for p in pairs]) for j in range(3)]),
         "paired control")


def original(old,corrected,rows,changes):
    for a,b in zip(old["data"],corrected["data"],strict=True):
        if canonical(a["witness"])==canonical(b["witness"]):
            continue
        prefix=dict(rows[:a["n"]])
        x,y,q=map(tuple,a["witness"])
        check(prefix[x]==prefix[y] and prefix[x+q]==0 and prefix[y+q]==1,"invalid old witness")
        i,j,v=b["witness"]
        check(len(v)==len(q) and (len(i)+len(j),i,j,v)<(len(x)+len(y),x,y,q),"bad witness correction")
        changes.append([old["law"],old["index"],a["n"],len(x)+len(y),len(i)+len(j)])
        a["witness"]=b["witness"]
    same(old,corrected,"other recorded change")


def marginals(fixtures,program):
    import subprocess
    n=len(fixtures[0][0])
    tokens=[n,len(fixtures)]
    for rows,goals in fixtures:
        check(len(rows)==n and n in (16,32) and len(goals)==64,"panel shape")
        for w,y in rows:
            tokens.extend([len(w),*w,y])
        for w in goals:
            tokens.extend([len(w),*w])
    raw=subprocess.check_output([program],input=" ".join(map(str,tokens)).encode())
    return raw


def validate_bank(record,counts,k,rows,truth):
    den,*yes=counts
    check(len(yes)==64 and record["complete"] is True and record["count"]==den,"marginal denominator")
    if not den:
        check(record["witness"] is None,"false feasibility")
        return None
    table,head=record["witness"]
    check(len(table)==3*k and len(head)==k and all(v in (0,1) for v in head)
          and all(head[step(table,q)]==t for q,t in rows),"non-fitting pair")
    hist=[[den-x,x] for x in yes]
    hits=sum((x*2>den)==t for x,t in zip(yes,truth,strict=True))
    same([record[k] for k in ("sha","maximum","low","hits")],
         [digest(hist),sum(map(max,hist)),sum(map(min,hist)),hits],"joint count or vote")
    return table


def panel(raw):
    from fractions import Fraction
    lines=iter([list(map(int,line.split())) for line in raw.splitlines()])
    old=json.loads((ROOT/"observed.json").read_bytes())
    fixed=json.loads((ROOT/"shortest.json").read_bytes())
    scores=json.loads((ROOT/"base.json").read_bytes())
    controls(scores["controls"])
    cases=[(law,i) for law in LAWS for i in range(12)]
    changes=[]
    summary={k+"/"+str(n):Counter() for k in LAWS for n in (16,32)}
    fee=Counter()
    for (law,i),a,b,case in zip(cases,old,fixed,scores["cases"],strict=True):
        rows,goals,truth,ref,decoder=source(law,i)
        actual=reconstruct(law,i)
        same(b,actual,"fixture, head or shortest witness")
        original(a,actual,rows,changes)
        same((case["law"],case["index"]),(law,i),"base identity")
        locked={}
        for j,(n,x) in enumerate(zip((16,32),case["data"],strict=True)):
            row=actual["data"][j]
            s=summary[law+"/"+str(n)]
            s.update(cases=1,words=n,events=row["events"],last_event_lower_bound=actual["last_floor"],
                     paid_last_conflicts=row["immediate"],separable=int(row["witness"] is not None))
            s.update(dict(zip(("constant","last","last_two","privileged"),row["hits"],strict=True)))
            models=[next(lines),next(lines)]
            table={"merge":x["merge"]["result"]["table"]}
            for k,name,dist in zip((3,4),("three","four"),models):
                table[name]=validate_bank(x[name]["result"],dist,k,rows[:n],truth)
                fee.update(enumerations=1,feasible=int(dist[0]!=0))
            for arm,t in table.items():
                if n==16:
                    locked[arm]=t
                for tag,v in (("rebuild",t),("locked",locked[arm])):
                    result=deployed(v,rows[:n],goals,truth)
                    same(x[arm][tag],result,"scored readout or bytes")
                    check(not v or tag=="locked" or result["fit"]==n,"rebuild error")
                    s[arm+"_"+tag]+=result["hits"]
                    fee["deployments"]+=1
            # Compare an equal-prior mixture on every case. The conditional
            # means for a known law are computed only as diagnostics.
            mixture=[u*(4**12*16)+v*(3**9*8) for u,v in zip(*models,strict=True)]
            den,*yes=mixture
            check(den>0,"mixture support")
            s["mixture_votes"]+=sum((x*2>den)==t for x,t in zip(yes,truth))
            if law!="copy":
                total,*votes=models[int(law[-1])-3]
                check(total>0 and all((w if t else total-w)>0 for w,t in zip(votes,truth)),"truth excluded")
                s["bayes_expected"]+=Fraction(sum(max(w,total-w) for w in votes),total)
                s["bayes_realized"]+=sum((2*w>total)==t for w,t in zip(votes,truth))
                s["ambiguous_bits"]+=sum(0<w<total for w in votes)
    check(next(lines,None) is None,"extra forecasts")
    for v in summary.values():
        if "bayes_expected" in v:
            v["bayes_expected"]=round(float(v["bayes_expected"]),8)
    return dict(summary=summary,checks=fee,witness_changes=changes,forecast_digest=sha256(raw).hexdigest())


def boundary_test(program):
    # Bit 0 observed at the state reached by event 0. A fresh event hits
    # that state with chance 1/s. A repeated event is forced back there
    # if the first transition stayed at reset.
    first=[((0,),0)]*16
    q=[(0,),(1,),(0,0),(1,)]*16
    for n in (16,32):
        cases=[(first*(n//16),q),(first+[((0,),1)]*(n-16),q)]
        raw=marginals(cases,program)
        expected=[]
        for j in range(2):
            for s in (3,4):
                mass=0 if n==32 and j==1 else s**(3*s)*2**(s-1)
                one=mass*(s-1)//(2*s)
                repeated=mass*(s-1)**2//(2*s*s)
                expected.append([mass]+[0,one,repeated,one]*16)
        same([list(map(int,row.split())) for row in raw.splitlines()],expected,"fresh versus repeated")


def run():
    import tempfile
    import subprocess
    import os
    with tempfile.TemporaryDirectory() as directory:
        program=Path(directory)/"bits"
        cpp=Path(__file__).with_name("bit_sum.cpp")
        subprocess.run(["g++","-std=c++17","-O3",cpp,"-o",program],
                       check=True,env=dict(os.environ,TMPDIR=directory))
        boundary_test(program)
        panel_input=[source(k,i)[:2] for k in LAWS for i in range(12)]
        results=[]
        for n in (16,32):
            public=[(rows[:n],q) for rows,q in panel_input]
            lines=marginals(public,program).splitlines(keepends=True)
            check(len(lines)==72,"query coverage")
            results.append([lines[i]+lines[i+1] for i in range(0,len(lines),2)])
        return panel(b"".join(x+y for x,y in zip(*results)))


if __name__=="__main__":
    print(canonical(run()).decode())
