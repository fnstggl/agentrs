"""Reconstructible posterior over delayed-write programs, with paid goal-aware queries."""
from random import Random
import numpy as np
from .induce_register import predictions, sha
from .interlock import all_programs, simulate, scores, check


def reference_design():
    rng=Random(857)
    return [[rng.randrange(64) for _ in range(12)] for _ in range(128)]


def weights(g,prior):
    mass=np.ones(len(g))
    expanded=g[:,4]>=0
    for j,column in enumerate(np.asarray(prior)):
        mass[expanded]*=column[g[expanded,j]]
    # A matched no-growth preference when all paid rows still permit it.
    mass[~expanded]=np.max(mass[expanded],initial=1.e-12)
    return mass/mass.sum()


def expected_value(votes,test,prob):
    """Predicted reduction in minimum bit error, integrated over the next reply."""
    prior = prob @ test
    expected = prob @ votes
    joint = (votes.T*prob) @ test
    one = np.minimum(joint,expected[:,None]-joint)
    zero = np.minimum(prior-joint,1-expected[:,None]-prior+joint)
    return np.minimum(prior,1-prior).mean()-(one+zero).mean(1)


def choice(ids,pred,prior):
    g=all_programs()[ids]
    weight=weights(g,prior)
    risk=np.mean((pred-(weight@pred))**2,axis=1)
    order=np.argsort(risk,kind='stable')
    nochange=np.flatnonzero(g[:,4]<0)
    if len(nochange):
        order=np.r_[nochange,order[g[order,4]>=0]]
    return order


def posterior(rows,prior,design):
    words,y=zip(*rows)
    g=all_programs()
    loss,heads=scores(simulate(g,words),y)
    selected=np.flatnonzero(loss==0)
    check(len(selected)>0)
    forecast=predictions(design[selected],heads[selected])
    order=choice(selected,forecast,prior)
    return int(selected[order[0]]),len(selected)


def operate(initial, offers, ask, prior, policy='goal'):
    g=all_programs()
    ids=np.arange(len(g))
    ws,ys=map(list,zip(*initial))
    commitment=[]
    design=simulate(g,reference_design())
    seen=simulate(g,ws)
    tested=design.size+seen.size
    snaps={}
    while True:
        n=len(ws)
        loss,heads=scores(seen,ys)
        keep=loss==0
        ids=ids[keep]
        seen=seen[keep]
        check(len(ids)>0)
        test=predictions(design[ids],heads[keep])
        order=choice(ids,test,prior)
        best=int(ids[order[0]])
        if n in (8,12,16,24,32):
            snaps[n]=[best,len(ids),tested]
        if n==32:
            return list(zip(ws,ys)),snaps,commitment
        menu=offers(n-8)
        bits=simulate(g[ids],menu)
        guesses=predictions(bits,heads[keep])
        tested+=bits.size
        check(tested<=10_000_000 and sum(x.nbytes for x in (seen,design,test,bits,guesses))<64_000_000)
        if policy=='goal':
            prob=weights(g[ids],prior)
            value=expected_value(guesses,test,prob)
        else:
            q=guesses.mean(0)
            value=np.minimum(q,1-q)
        i=int(value.argmax())
        commitment.append([i,float(value[i]),float(guesses[:,i].mean()),best,
                            ids[order[:8]].tolist(),sha([ws,ys,ids[order[:8]].tolist(),value.tolist()])])
        y=ask(menu[i])
        check(type(y) is int and y in (0,1))
        seen=np.column_stack((seen,bits[:,i]))
        ws.append(menu[i])
        ys.append(y)
