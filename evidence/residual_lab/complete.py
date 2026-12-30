"""Minimum consistent deterministic binary transducer from reset receipts.
The search bound applies to *all* state counts together, including rejects.
"""
from collections import Counter
from .distinguish import circuit,Program,check

class SearchCap(Exception):pass
def solve(rows,maximum=6,cap=1000000):
    # Every prefix gives a latent variable. Only terminal edges carry labels.
    labels={}
    internal={()}
    prefixes=set()
    for word,y in rows:
        w=tuple(word)
        check(w and y in (0,1) and all(x in (0,1) for x in w))
        check(labels.setdefault(w,y)==y)
        internal.update(w[:j] for j in range(1,len(w)))
        prefixes.update(w[:j] for j in range(1,len(w)+1))
    order=sorted(prefixes,key=lambda w:(len(w),w))
    index={w:j+1 for j,w in enumerate(order)}
    index[()]=0
    effects=[(index[w[:-1]],w[-1],labels.get(w,-1),w in internal) for w in order]
    bill=Counter()
    for limit in range(1,maximum+1):
        next_state=[-1]*(2*limit)
        emit=[-1]*(2*limit)
        slot=[0]*(len(order)+1)
        def visit(i,count):
            if bill['calls']>=cap:raise SearchCap
            bill['calls']+=1
            if i==len(order):return True
            parent,x,y,needed=effects[i]
            idx=2*slot[parent]+x
            pred=emit[idx]
            if y!=-1:
                if pred not in (-1,y):
                    bill['conflicts']+=1
                    return False
                emit[idx]=y
            before=next_state[idx]
            # A terminal occurrence alone places no constraint on successor.
            # Unseen successors and outputs default to zero after success.
            if not needed:
                if visit(i+1,count):return True
            elif before!=-1:
                slot[i+1]=before
                if visit(i+1,count):return True
            else:
                # Renumber by first appearance. No possible partition lost.
                for v in range(min(count+1,limit)):
                    bill['bindings']+=1
                    next_state[idx]=slot[i+1]=v
                    if visit(i+1,max(count,v+1)):return True
                next_state[idx]=-1
            emit[idx]=pred
            return False
        try:found=visit(0,1)
        except SearchCap:return None,dict(bill,exhausted=True)
        if not found:
            bill['sizes_rejected']+=1
            continue
        def unpack(vals):
            return [[max(0,a),max(0,b)] for a,b in zip(vals[::2],vals[1::2])]
        edges,out=unpack(next_state),unpack(emit)
        width=(limit-1).bit_length()
        codes=[tuple((s>>j)&1 for j in range(width)) for s in range(limit)]
        raw,_=circuit(codes,edges,out)
        vm=Program.load(raw)
        check(all(vm.run(list(w))[-1]==y for w,y in rows))
        return raw,dict(bill,states=limit,unseen_outputs=emit.count(-1),
                         unseen_successors=next_state.count(-1))
    return None,dict(bill,outside=True)
