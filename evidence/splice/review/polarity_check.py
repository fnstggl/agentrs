"""No training streams. Case 12 and finite graph fixtures only."""
import json
from pathlib import Path
from hashlib import sha256
from itertools import combinations, product
from lab.graph import Program
from lab import polarity as impl
if __package__:
    from . import check_threshold as reg
    from . import terminal_check as t
else:
    import check_threshold as reg
    import terminal_check as t

check,same=t.check,t.same


def responders(paid):
    # Infer every *named* pair from only the sixteen observations.
    survivors=[]
    for table in product(range(3),repeat=9):
        labels={}
        if all(labels.setdefault(t.step(table,w),v)==v for w,v in paid):
            for decoder in product(*[(labels[j],) if j in labels else (0,1) for j in range(3)]):
                survivors.append((table,decoder))
    return sorted(survivors,key=lambda x:x[0][::-1])


def named_graph(a,family):
    # Direct product on all named states including aliases. No source minimization.
    todo=[(0,)*len(family)]
    names={todo[0]:0}
    words=[()]
    rows=[]
    for z in todo:
        row=[]
        for x in range(a):
            nxt=tuple(tbl[a*q+x] for q,(tbl,out) in zip(z,family,strict=True))
            column=tuple(out[y] for y,(tbl,out) in zip(nxt,family,strict=True))
            if nxt not in names:
                names[nxt]=len(names)
                todo.append(nxt)
                words.append(words[names[z]]+(x,))
            row.append((column,names[nxt]))
        rows.append(row)
    return rows,words


def distinguish(rows):
    # Mark distinguishable pairs from shortest future witnesses. Keep the
    # suffix for each pair, so the lower bound has concrete certificates.
    pairs=set(combinations(range(len(rows)),2))
    cert={}
    while pairs:
        additional={}
        for i,j in pairs:
            for k,((v,r),(u,s)) in enumerate(zip(rows[i],rows[j],strict=True)):
                key=min(r,s),max(r,s)
                if v!=u:
                    additional[i,j]=(k,)
                    break
                if key in cert:
                    additional[i,j]=(k,)+cert[key]
                    break
        if not additional:
            break
        cert.update(additional)
        pairs.difference_update(additional)
    return cert


def canonical_edges(rows,cert,signed):
    # Traverse named product in BFS order. Retain the earliest representative
    # of each indistinguishable pair, independently of graph refinement.
    lookup=[]
    reps=[]
    for j in range(len(rows)):
        for i in reps:
            if (i,j) not in cert:
                lookup.append(lookup[i])
                break
        else:
            lookup.append(len(reps))
            reps.append(j)
    classes={}
    result=[]
    for i in reps:
        row=[]
        for vector,nxt in rows[i]:
            origin=vector[0] if signed else 0
            key=tuple(b^origin for b in vector)
            idx,base=classes.setdefault(key,(len(classes),origin))
            row.append((2*idx+(base^origin),lookup[nxt]))
        result.append(tuple(row))
    return tuple(result),len(classes)


def serialize(rows):
    tags,states=zip(*(edge for row in rows for edge in row))
    obj=dict(initial=[0],out=4,nodes=[
        ["input"],["read",0],["affine",1,len(rows[0]),0],["combine",0,2],
        ["gather",3,tags],["gather",3,states],["write",0,5]])
    return t.canonical(obj).decode()


def verify_family(a,family,signed=True):
    rows,w=named_graph(a,family)
    cert=distinguish(rows)
    expected,count=canonical_edges(rows,cert,signed)
    deployed,cost=impl.compile_relation(a,family,signed=signed,state_cap=256,slot_cap=256)
    same([deployed.edges,deployed.slots],[expected,count],"state or parameter minimum")
    same(serialize(expected),deployed.dump(),"encoded relation")
    vm=Program.load(serialize(expected))
    for i,row in enumerate(expected):
        for e,(tag,nxt) in enumerate(row):
            same(vm.step((i,),e),((nxt,),tag),"D01 transition")
    check(vm.dump()==deployed.dump(),"round trip")
    same([cost["states"],cost["edges"],cost["slots"],cost["bytes"]],
         [len(expected),len(expected)*a,count,len(deployed.dump().encode())],"costs")
    check(cost["work"]==sum(len(table) for table,_ in family)+cost["distinct"]*cost["edges"],
          "transition lookup charge")
    return deployed,dict(named=len(rows),states=len(expected),columns=len({c for r in rows for c,j in r}),
                         slots=count,separated=len(cert),depth=max(map(len,cert.values()),default=0),
                         sha=sha256(vm.dump().encode()).hexdigest(),cost=cost)


def observe(graph,w):
    z=0
    for e in w:
        tag,z=graph.edges[z][e]
    return tag


def fit(graph,rows):
    values=[[] for _ in range(graph.slots)]
    for w,y in rows:
        q=observe(graph,w)
        values[q//2].append(y^(q%2))
    head=[int(2*sum(v)>len(v)) for v in values]
    sizes=list(map(len,values))
    same(impl.head_from_zero(graph.dump(),graph.slots,rows),(head,sizes),"votes")
    return head,sizes


def verify_restore(graph,history,goals,world,require_exact=True):
    h,counts=fit(graph,history)
    table,decoder=world
    vm=Program.load(graph.dump())
    queue=[(0,0)]
    exact=True
    for z,u in queue:
        for e in range(3):
            (k,),tag=vm.step((z,),e)
            j=table[3*u+e]
            prediction=h[tag//2]^(tag%2)
            same(prediction,impl.read(tag,h),"classifier")
            exact &= prediction==decoder[j]
            if (k,j) not in queue:
                queue.append((k,j))
    if require_exact:
        check(exact,"positive reachable disagreement")
    hits=0
    for w in goals:
        q=vm.run(w)[-1]
        same(q,observe(graph,w),"cold VM")
        hits+=decoder[t.step(table,w)]==(h[q//2]^(q%2))
    return dict(hits=hits,all=exact,head=h,seen=counts)


def record(family,early,late,goals,methods,usage):
    # Reconstruct the complete public record after case setup. The named
    # product and the emitted machine have the same canonical states here.
    raw,words=named_graph(3,family)
    records={}
    for name,graph in methods.items():
        data=serialize(graph.edges)
        def predict(h,q):
            tag=observe(graph,q)
            return h[tag//2]^(tag%2)
        start,visits=fit(graph,early)
        check(all(predict(start,w)==v for w,v in early),"early fit")
        r=dict(raw=data,sha=sha256(data.encode()).hexdigest(),early_counts=visits,
               early_prediction=t.digest([predict(start,q) for q in goals]),branches={})
        for j,(table,bits) in enumerate(family):
            labels=[bits[t.step(table,q)] for q in late]
            head,count=fit(graph,early+list(zip(late,labels,strict=True)))
            pred=[predict(head,w) for w in goals]
            diffs=[]
            for z,w in enumerate(words):
                for e,(col,nxt) in enumerate(raw[z]):
                    check(graph.edges[z][e][1]==nxt,"diagnostic product indexing")
                    if predict(head,w+(e,))!=col[j]:
                        diffs.append(w+(e,))
            val=dict(count=count,head=head,first_difference=min(diffs,key=lambda q:(len(q),q)) if diffs else None,
                     hits=sum(v==bits[t.step(table,w)] for v,w in zip(pred,goals,strict=True)),
                     predictions="".join(map(str,pred)))
            key="".join(map(str,labels))
            same(r["branches"].setdefault(key,val),val,"aliased world")
        records[name]=r
    expected=dict(records=records,usage=usage)
    same(expected,json.loads(Path("splice/reversal.json").read_text()),"regression record")
    return t.digest(expected)


def case12():
    early,late,goals=reg.fixture(12)
    family=responders(early)
    check(len(family)==4,"survivors")
    signed,s=verify_family(3,family)
    unsigned,u=verify_family(3,family,False)
    same([s["cost"]["distinct"],s["states"],s["columns"],s["slots"],s["depth"]],[2,8,4,2,1],
         "reversal size")
    same(u["slots"],4,"unsigned width")
    cold,seen=fit(signed,early)
    same(seen,[16,0],"coverage")
    slot=seen.index(0)
    invert=signed.change(slot,"invert")
    erase=signed.change(slot,"erase")
    for candidate,action in ((invert,lambda t:t^1),(erase,lambda t:t&~1)):
        expected=[[(action(tag) if tag//2==slot else tag,nxt) for tag,nxt in row] for row in signed.edges]
        same(candidate.dump(),serialize(expected),"intervention scope")
    same(invert.change(slot,"invert").dump(),signed.dump(),"byte restoration")
    check(fit(invert,early)[0]==cold,"empty defaults")
    reloaded,_=impl.compile_relation(3,list(reversed(family))+family*24)
    check(reloaded==signed,"redundant entries")
    digest=record(family,early,late,goals,
                  dict(signed=signed,unsigned=unsigned,erase=erase,flip=invert,reload=reloaded),
                  [s["cost"],u["cost"]])
    branch={}
    for table,decoder in family:
        answer=lambda w:decoder[t.step(table,w)]
        v=tuple(map(answer,late))
        branch.setdefault(v,[]).append((table,decoder))
    low,high=sorted(branch)
    changed=[j+17 for j,(x,y) in enumerate(zip(low,high)) if x!=y]
    same(changed,[25],"one paid bit")
    check(low[8]<high[8],"paid direction")
    q=[observe(signed,w) for w in goals]
    check(observe(signed,late[8])==observe(signed,(2,0,0,0))==3 and observe(signed,(2,0,0))==2,
          "relative sign")
    down=[j+1 for j,v in enumerate(q) if v==2]
    up=[j+1 for j,v in enumerate(q) if v==3]
    check(len(down)==6 and len(up)==7 and 37 in down,"reversal directions")
    detail=[]
    for y in (low,high,low,high):
        paid=early+list(zip(late,y,strict=True))
        results=[]
        for world in branch[y]:
            full=verify_restore(signed,paid,goals,world)
            swapped=verify_restore(invert,paid,goals,world)
            check(full["head"][slot]^swapped["head"][slot]==1,"orientation undo")
            base=verify_restore(unsigned,paid,goals,world,False)
            off=verify_restore(erase,paid,goals,world,False)
            pre=verify_restore(signed,early,goals,world,False)
            fresh=branch[y][0][0]
            target=[world[1][t.step(world[0],w)] for w in goals]
            mark=t.deployed(list(fresh),paid,goals,target)
            check(mark["fit"]==32 and mark["hits"]==64,"fresh")
            results.append(dict(signed=full,flipped=swapped,unsigned=base,erased=off,early=pre,
                                fresh=mark["hits"]))
        same(results[0],results[1],"behavior copies")
        detail.append(results[0])
    same(detail[:2],detail[2:],"two-way restoration")
    same([sum(v[name]["hits"]*2 for v in detail[:2]) for name in ("signed","flipped","unsigned","erased")],
         [256,256,244,232],"diagnostic totals")
    return dict(record=digest,signed=s,unsigned=u,first_changed=changed,up=up,down=down,
                lower=detail[0],higher=detail[1])


def cycle(n):
    table=tuple(list(range(1,n))+[0])
    decoder=(1,)+(0,)*(n-1)
    return [(table,decoder),(table,tuple(1^v for v in decoder))]


def rotating(m,broadcast=False):
    # A rotating address shared by m independent toggles. An extra Moore
    # state records a successful addressed test until the next event.
    family=[]
    for i in range(m):
        size=2*m+int(not broadcast)
        table=[]
        for z in range(size):
            address,b=divmod(z,2) if z<2*m else (i,1)
            table.extend([2*((address+1)%m)+b,
                          2*address+(b^(address==i)),
                          2*m if not broadcast and address==i and b else 2*address+b])
        bits=[j%2 if broadcast else int(j==2*m) for j in range(size)]
        family.append((table,bits))
    return family


def limits():
    output={}
    for n in (2,17,64):
        graph,rec=verify_family(1,cycle(n))
        same((rec["slots"],rec["states"]),(1,n),"single signed column")
        output[f"cycle_{n}"]=rec
    for m in (3,4,5):
        for full in (False,True):
            graph,rec=verify_family(3,rotating(m,full))
            width=2**(m-1) if full else m+1
            same([rec["slots"],rec["states"]],[width,m*2**m],"common address")
            output[("broadcast" if full else "addressed")+str(m)]=rec
    return output


if __name__=="__main__":
    print(t.canonical(dict(case12=case12(),limits=limits())).decode())
