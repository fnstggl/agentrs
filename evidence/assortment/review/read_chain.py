"""Rebuild the conditional pair sampler independently from the public compressed signatures."""
import numpy as np
if __package__:
    from .read_tapes import check
    from .read_rival import stream
else:
    from read_tapes import check
    from read_rival import stream


def rng_after_shuffle(n,k):
    # Recover the number of 32-bit variates consumed by this standard shuffle.
    order,probe=stream(n,k)
    raw=np.random.RandomState(208370143+n).randint(0,2**32,120000,dtype='u4')
    loc=next(int(i) for i in np.flatnonzero(raw==probe[0]) if np.array_equal(raw[i:i+16],probe[:16]))
    return order,iter(raw[loc:].tolist())


def draw(rng,total):
    # Rejection sampling with the multiply-high reduction for a 32-bit MT source.
    cut=(2**32)%total
    while True:
        value=next(rng)*total
        if value%(2**32)>=cut:
            return value//(2**32)


def chain(group,y,work):
    ids,q,first,inverse,freq=group
    n,k=len(y),len(first)
    permutation,rng=rng_after_shuffle(n,k)
    order=np.argsort(first)[permutation]
    choices=q[first[order]]
    start=np.cumsum(freq)-freq
    members=np.split(ids[np.argsort(inverse,kind='stable')],start[1:])
    blocks=[members[i].tolist() for i in order]
    mult=[len(z) for z in blocks]
    cells=choices+np.arange(n)*8
    demanded=np.flatnonzero(y.ravel()).tolist()
    bits={z:int.from_bytes(np.packbits(choices[:,z//8]==z%8,bitorder='little').tobytes(),'little')
          for z in demanded}
    demanded.sort(key=lambda z:bits[z].bit_count())
    all_live=(1<<k)-1
    quota=y.ravel().tolist()
    def first_cover(live,slots):
        if len(slots)==6:
            return slots
        pivot=min((live & bits[z] for z in demanded if quota[z]),key=int.bit_count)
        while pivot:
            b=pivot & -pivot
            j=b.bit_length()-1
            nxt=live
            for z in cells[j]:
                quota[z]-=1
                if not quota[z]:
                    nxt &= ~bits[z]
            won=first_cover(nxt,slots+[j])
            if won:
                return won
            for z in cells[j]:
                quota[z]+=1
            live^=b
            pivot^=b
    def code(signature):
        return sum((v%8)<<(4*i) for i,v in enumerate(signature))
    slots=cells.tolist()
    keys=[code(row) for row in slots]
    index={z:i for i,z in enumerate(keys)}
    check(len(index)==k)
    steps=changed=examined=evals=0
    def pair(a,b):
        nonlocal steps,examined
        steps+=1
        target=code(a)+code(b)
        active=all_live
        for p,r in zip(a,b):
            active &= bits[p]|bits[r]
        if not active:
            return
        candidates=np.flatnonzero(np.unpackbits(np.frombuffer(active.to_bytes((k+7)//8,'little'),dtype='u1'),
                                                bitorder='little')).tolist()
        examined+=len(candidates)
        pairs=[]
        volume=0
        for j in candidates:
            l=index.get(target-keys[j])
            if l is not None:
                volume+=mult[j]*mult[l]
                pairs.append((j,l,volume))
        if pairs:
            pos=draw(rng,volume)
            return next((j,l) for j,l,c in pairs if pos<c)

    def repair():
        nonlocal evals
        for _ in range(16):
            row=[next(rng)%k for _ in range(6)]
            error=y.ravel()-np.bincount(cells[row].ravel(),minlength=n*8)
            for j in range(24):
                loc=j%6
                error[cells[row[loc]]]+=1
                score=(error[cells]>0).sum(1)
                offset=next(rng)%k
                top=(np.roll(score,-offset).argmax()+offset)%k
                row[loc]=int(top)
                error[cells[top]]-=1
                evals+=k
                if j>=4:
                    if not error.any():
                        return row
                    for a in range(5):
                        for b in range(a+1,6):
                            need=error.copy()
                            need[cells[row[a]]]+=1
                            need[cells[row[b]]]+=1
                            if need.min()>=0:
                                remaining=np.repeat(np.arange(n*8),need).reshape(n,2)
                                new=pair(*remaining.T.tolist())
                                if new:
                                    row[a],row[b]=new
                                    return row
                if evals>=6000000:
                    raise ValueError('no exact repair')
    check(work['chain_exact']==1)
    row=first_cover(all_live,[]) if work['leaves'] else repair()
    check(np.array_equal(np.bincount(cells[row].ravel(),minlength=n*8),y.ravel()))
    draws=[]
    for j in range(-256,3072):
        a=next(rng)%6
        b=(a+1+next(rng)%5)%6
        swap=pair(slots[row[a]],slots[row[b]])
        changed+=int(swap!=(row[a],row[b]))
        row[a],row[b]=swap
        if j>=0 and j%3==0:
            draws.append(sorted(blocks[v][next(rng)%mult[v]] for v in row))
    actual=(steps,changed,examined,evals)
    expected=tuple(work[key] for key in ('pair_updates','pair_changes','pair_candidates','repair_evaluations'))
    check(actual==expected,(actual,expected))
    return np.array(draws)
