"""D09 learned induction over bounded components. No access to case, hidden law or test."""
import hashlib
import json
import numpy as np
from .interlock import all_programs, simulate, scores, check, compile_vm


def sha(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def predictions(matrix,heads):
    return np.take_along_axis(heads,matrix,axis=1)


def features(spec,matrix,y,heads):
    # Fit quality is used for feasibility. Within the version space,
    # regress future risk from observed evidence and structure alone.
    past = predictions(matrix,heads)
    counts = past.mean(1)
    a,b,c,d,p,t,h = spec.T
    return np.column_stack([np.ones(len(spec)),p<0,
            *[p==j for j in range(4)],*[t==j for j in range(3)],*[h==j for j in range(3)],
            matrix.mean(1),heads[:,0],heads[:,1],(past!=y).mean(1),counts])


def question(votes,prior):
    prob = votes.mean(0)
    diff = np.minimum(prob,1-prob)
    weights = np.exp(np.clip(prior-prior.max(),-8,0)*5)
    weighted = weights @ votes / weights.sum()
    pair = (votes[:,::2]!=votes[:,1::2]).mean(0).repeat(2)
    return np.column_stack([np.ones(len(prob)),diff,np.minimum(weighted,1-weighted),pair,
                            diff*pair,abs(weighted-votes[prior.argmax()]),diff**2])


def update(mat, y, pool, prior, previous=None):
    # Contradictions reopen the complete support at a new prefix. A
    # detached ranking baseline sees these same survivors, in batch.
    loss,heads = scores(mat,y)
    good = loss==loss.min()
    ids = pool[good]
    features_ = features(all_programs()[ids],mat[good],y,heads[good])
    ranking = features_ @ prior
    if previous is not None:
        # Weak inertia is supplied and is separately deleted in pooling.
        ranking += .01*np.isin(ids,previous)
    return ids,heads[good],ranking,mat[good],int(loss.min())


def select(ids,ranking):
    ix = np.argsort(-ranking,kind='stable')
    return ids[ix[:8]].tolist()


def fresh(rows,prior,mode='pooled'):
    """Fresh fit on any complete ordered transcript, with no retained set."""
    x,y = zip(*rows)
    spec = all_programs()
    ok = np.arange(len(spec))
    if mode=='library':
        ok=ok[(spec[:,4]<0)|((spec[:,4]==0)&(spec[:,5]==0))]
    if mode=='start':
        # Stronger than fixed input zero: fit any current contact.
        ok=ok[:6]
    if mode=='reorder':
        ok=ok[::-1]
    if mode=='practice':
        ok=ok[(spec[:,4]<0)|((spec[:,3]==0)&~((spec[:,4]==0)&(spec[:,5]==0))&
                               ~((spec[:,4]==1)&(spec[:,5]==1)))]
    mat = simulate(spec[ok],x)
    loss,heads = scores(mat,y)
    best = np.flatnonzero(loss==loss.min())
    eligible = ok[best]
    if mode in ('enumerate','start','library'):
        pick=0
    elif mode=='random':
        pick=np.random.default_rng(911).integers(len(best))
    elif mode=='best':
        from random import Random
        rng = Random(857)
        probe = [[rng.randrange(64) for _ in range(12)] for _ in range(128)]
        values=predictions(simulate(spec[eligible],probe),heads[best])
        risk=((values-values.mean(0))**2).sum(1)
        pick=np.lexsort((risk,spec[eligible,3]!=0))[0]
    elif mode=='conventional':
        # Majority prediction centroid on a public unlabeled reference
        # design. Choose a single consistent program, never a mixture.
        probe = np.random.default_rng(71).integers(0,64,(64,8)).tolist()
        values=predictions(simulate(spec[eligible],probe),heads[best])
        pick=np.argmin(((values-values.mean(0))**2).sum(1))
    else:
        z = features(spec[eligible],mat[best],y,heads[best])@prior
        if mode=='restart':
            # Optimize among tied fits, preferring the least reliance
            # on the last purchased block (leave-last-quarter-out).
            end = max(1,3*len(y)//4)
            _,later = scores(mat[best,:end],y[:end])
            z -= (predictions(mat[best,end:],later)!=y[end:]).mean(1)
        pick=z.argmax()
    work=len(x)*len(ok)+dict(best=128,conventional=64).get(mode,0)*len(best)
    return int(eligible[pick]),int(work),int(len(best))


def search(examples, offers, ask, emit, prior, buyer, mode='learned', end=32):
    """Only operations on public words. A replay supplies the same sequence through ask."""
    table = all_programs()
    rows = list(examples)
    pool = np.arange(len(table))
    mat = simulate(table,[w for w,_ in rows])
    spent = mat.size
    previous = []
    summaries = {}
    while True:
        n = len(rows)
        y = [a for _,a in rows]
        pool,heads,rank,mat,errors = update(mat,y,pool,prior,previous)
        check(errors==0)
        previous = select(pool,rank)
        chosen = previous[0]
        tree = table[chosen].tolist()
        if n in (8,9,10,12,16,24,32,end):
            summaries[n] = dict(program=tree,bank=previous,remaining=len(pool),
                    vm=sha(compile_vm(tree)),work=spent,
                    state=sha([rows,previous,pool.tolist(),rank.tolist()]))
        if n==end:
            return rows,summaries
        words=offers(n-8)
        check(len(words)==32 and all(len(w)==8 for w in words))
        values = simulate(table[pool],words)
        spent += values.size
        votes = predictions(values,heads)
        q = question(votes,rank)
        logits = q@buyer if mode=='learned' else q[:,1]
        ix = 0 if mode=='blind' else int(logits.argmax())
        local = int(np.argmax(rank))
        item = words[ix]
        record = dict(n=n,choice=ix,word=item,logits=logits.tolist(),offers=sha(words),
             program=tree,proposals=table[previous].tolist(),pred=float(votes[:,ix].mean()),
             anticipated=votes[local,ix//2*2:ix//2*2+2].tolist(),bank_hash=sha(previous),
             candidates=len(pool),charge=10,work=spent)
        emit(record)
        response=ask(item)
        check(type(response) is int and response in (0,1))
        rows.append((item,response))
        mat=np.column_stack([mat,values[:,ix]])
        check(spent<=10000000 and mat.nbytes+votes.nbytes+values.nbytes<=64000000)
