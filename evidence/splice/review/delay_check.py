"""Independent exhaustive upper bound for the fixed recurring-bit family."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import tempfile
from lab.graph import Program
from splice import delay as audited
if __package__:
    from . import paired_check as pc
else:
    import paired_check as pc

t=pc.t
same,check=t.same,t.check
KEYS=("early","late","joint","preserve","free")


@contextmanager
def binary():
    with tempfile.TemporaryDirectory() as root:
        exe=Path(root)/"gray"
        src=Path(__file__).with_name("delay_gray.cpp")
        subprocess.run(["g++","-O3","-std=c++17","-march=native",src,"-o",exe],check=True,
                       env=dict(os.environ,TMPDIR=root))
        yield exe


def sweep(cases,exe):
    data=[len(cases)]
    for table,rows in cases:
        check(len(rows)==96 and len(table)%3==0,"panel shape")
        data.extend([len(table)//3,*table])
        for w,y in rows:
            data.extend([len(w),*w,y])
    v=subprocess.check_output([exe],input=" ".join(map(str,data)).encode())
    out=[]
    for line in v.splitlines():
        rec=list(map(int,line.split()))
        check(len(rec)==22,"sweep record")
        count,preserve,*values=rec
        out.append(dict(count=count,preserve=preserve,
                        best=[values[j:j+3] for j in range(0,15,3)],edge=values[15:]))
    check(len(out)==len(cases),"missing case")
    return out


def refine(table,code):
    check(type(code) is int and 0<=code<4**len(table),"bad selector")
    actions=[(0,0),(1,0),(0,1),(1,1)]
    register=[None]*(2*len(table))
    for i,d in enumerate(table):
        z,x=divmod(i,3)
        code,a=divmod(code,4)
        for old,b in enumerate(actions[a]):
            register[3*(2*z+old)+x]=2*d+b
    return register


def mismatch(parent,head,child,after):
    # First distinguishing nonempty word in the parent x child graph.
    frontier={(0,0):()}
    visited=set()
    while frontier:
        later={}
        for (a,b),prefix in frontier.items():
            visited.add((a,b))
            for e in range(3):
                c=parent[3*a+e]
                d=child[3*b+e]
                if head[c]!=after[d]:
                    return prefix+(e,)
                if (c,d) not in visited:
                    later.setdefault((c,d),prefix+(e,))
        frontier=later
    return None


def scalar(table,code,rows):
    child=refine(table,code)
    w,y=zip(*rows)
    z=[t.step(child,q) for q in w]
    early=t.majority(z[:16],y[:16])
    late=t.majority(z[:32],y[:32])
    parent=t.majority([v//2 for v in z[:16]],y[:16])
    changed=mismatch(table,parent,child,early)
    a=sum(early[v]==b for v,b in zip(z[32:],y[32:],strict=True))
    b=sum(late[v]==r for v,r in zip(z[32:],y[32:],strict=True))
    free=64-t.floor(z[32:],y[32:])
    return [a,b,a+b,b if changed is None else -1,free]


def graph(table,rows):
    code="".join(map(str,table))
    raw=pc.compiled(code)
    same(audited.artifact(table),raw.decode(),"compiler bytes")
    vm=Program.load(raw.decode())
    check(vm.dump()==raw.decode(),"round trip")
    for k,v in enumerate(table):
        z,x=divmod(k,3)
        same(vm.step((z,),x),((v,),v),"VM transition")
    endpoints=[]
    for w,y in rows:
        states=vm.run(w)
        check(states==[table[u*3+e] for u,e in zip([0]+states[:-1],w,strict=True)],"VM trace")
        endpoints.append(states[-1])
    y=[b for w,b in rows]
    heads=[t.majority(endpoints[:cap],y[:cap]) for cap in (16,32)]
    hits=[sum(h[v]==b for v,b in zip(endpoints[32:],y[32:],strict=True)) for h in heads]
    return sha256(raw).hexdigest(),hits,heads,endpoints


def projection(case,graded,rows):
    fixed=[]
    y=[v for q,v in rows]
    for cap,data,marks in zip((16,32),case["results"],graded["grades"],strict=True):
        table=list(pc.parse(data["picks"]["prior-project"][0]))
        check(3<=len(table)<=12,"parent dimensions")
        digest,hits,h,z=graph(table,rows)
        j=int(cap==32)
        same(marks["prior-project"],[hits[j],hits[1],digest],"projected hits or digest")
        check(all(h[j][a]==b for a,b in zip(z[:cap],y[:cap],strict=True)),"projected fit")
        fixed.append((table,hits,h[0]))
    return *fixed[0],fixed[1][1][1]


def certify(record,measured,m):
    check(measured["count"]==record["count"]==4**m,"enumeration size")
    check(0<measured["preserve"]<=measured["count"],"preserving subset")
    expected={}
    for key,(high,code,ties) in zip(KEYS,measured["best"],strict=True):
        total=measured["preserve"] if key=="preserve" else measured["count"]
        check(1<=ties<=total and 0<=code<measured["count"],"maximizer")
        expected[key]=[high,code]
    same(record["score"],expected,"maximum or tie code")


def replay(identity,raw,rows,table,head,best):
    receipts=[]
    for j,(name,(score,code,mass)) in enumerate(zip(KEYS,best,strict=True)):
        child=refine(table,code)
        same(child,audited.expanded(table,code),"expanded register")
        digest,hits,heads,endpoints=graph(child,rows)
        expected=scalar(table,code,rows)
        same(audited.rates(table,code,rows),expected,"production scalar")
        same(hits,expected[:2],"VM and direct")
        check(expected[j]==score,"witness admissibility")
        old=pc.language(tuple(table),tuple(head[:len(table)//3]))
        new=pc.language(tuple(child),tuple(heads[0][:len(child)//3]))
        same(old==new,expected[3]>=0,"all positive paths")
        y=[b for q,b in rows]
        oracle=t.majority(endpoints[32:],y[32:])
        same(sum(oracle[z]==b for z,b in zip(endpoints[32:],y[32:],strict=True)),
             expected[4],"readout ceiling")
        if name=="preserve":
            check(hits[0]==raw[0],"preserved early output")
        receipts.append([*identity,name,code,digest,expected,mass])
    return receipts


def panel():
    records=(pc.read(path) for path in ("projected.json","projected_grade.json","split.json","delay.json"))
    ids=[(k,i) for k in t.LAWS for i in range(32)]
    cases=[]
    checks=[]
    for key,c,g,local,r in zip(ids,*records,strict=True):
        check(all((v["law"],v["index"])==key for v in (c,g,local,r)),"case order")
        paid,w,y,ref,bits=pc.source(*key)
        rows=paid+list(zip(w,y,strict=True))
        check(len(set(q for q,v in rows))==96,"duplicate probes")
        check(all(bits[t.step(ref,q)]==b for q,b in rows),"generator")
        table,raw,head,fresh=projection(c,g,rows)
        cases.append((table,rows))
        checks.append((r,raw,head,fresh,local["score"]))
    with binary() as exe:
        computed=sweep(cases,exe)
    digest_data=[]
    totals={k:Counter() for k in (*t.LAWS,"all")}
    for key,(table,rows),(record,raw,head,fresh,local),m in zip(ids,cases,checks,computed,strict=True):
        certify(record,m,len(table))
        same(scalar(table,0,rows)[:2],raw,"zero-bit baseline")
        same(local["base"],raw,"incoming baseline")
        same(m["edge"],[local["early"][0],local["late"][1],sum(local["joint"]),
                         local["preserve"][1],local["ceiling"]],"incoming-only optima")
        best=m["best"]
        high=[row[0] for row in best]
        check(all(v>=u for v,u in zip(high,m["edge"],strict=True)),"nesting")
        a,b,j,p,f=high
        check(raw[0]<=a<=f and raw[1]<=p<=b<=f and raw[0]+p<=j<=a+b,"bound order")
        digest_data.extend(replay(key,raw,rows,table,head,best))
        for group in (key[0],"all"):
            z=totals[group]
            z.update(cases=1,candidates=m["count"],preserving=m["preserve"],
                     baseline=raw[0],frozen=raw[1],fresh=fresh,late_below_fresh=int(b<fresh),
                     late_above_fresh=int(b>fresh),free_below_fresh=int(f<fresh),
                     strict_tradeoff=int(j<a+b),strict_preservation_cost=int(p<b))
            z.update(dict(zip(KEYS,high,strict=True)))
            z[f"states_{len(table)//3}"]+=1
    return dict(groups=totals,exports=len(digest_data),export_receipts=t.digest(digest_data),
                gray_records=t.digest(computed))


if __name__=="__main__":
    print(t.canonical(panel()).decode())
