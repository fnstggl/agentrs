"""Choose only from received slot bindings, paid replies and a fresh cold fit."""
import math
from random import Random
import sys
import numpy as np
from lab.telemetry import LEVELS, execute, build
from . import rival, stable
from .interface import PAIRS, history
from .records import archive, read, measure, require, digest, canonical
from .receiver import FIRST, unpack, pack_edges
from .review.filter_policy import decide


def marginal(z,y):
    p = LEVELS[:,np.ravel(z)]
    return float(np.log(np.where(np.ravel(y),p,1-p).prod(1).mean()))


def blank(x,y):
    """Approximate cold marginal mass and four competitive point predictions."""
    initial,base = rival.solve_report(x,y)
    projected,fresh = stable.solve_report(x,y)
    require(base['map']==fresh['initial_map'],'cold identity')
    a = np.asarray(x)
    delta = a^np.pad(a[:,:-1],((0,0),(1,0)))
    single = [marginal(((delta&e)==e).astype(int),y) for e in PAIRS]
    terms = [math.log(.4)+single[0],
             math.log(.2/119)+float(np.logaddexp.reduce(single[1:]))]
    for i in range(2):
        mass = max(base['normal_log_smc'][i],base['normal_log_lower'][i])
        terms.append(math.log(.2)+mass+fresh['gain_log_evidence'][i])
    choices = dict(cold=projected,peak=tuple(fresh['map']),plain=initial,map=tuple(base['map']))
    return choices,base,fresh,float(np.logaddexp.reduce(terms))


def assess(packet,x,y,denom,cold,force):
    edges = unpack(packet)
    ll = [marginal(execute(build(mode,edges).dump(),x),y)
          for mode in ((False,) if len(edges)==1 else (False,True))]
    ratio = float(np.logaddexp.reduce(ll)-math.log(len(ll))-denom)
    accept = force or ratio>=math.log(10)
    result = (bool(np.argmax(ll)),edges) if accept else cold
    return result,dict(packet=packet.hex(),ll=ll,log_ratio=ratio,accept=accept,force=force)


def substitutions(packet,g):
    r = Random(g+500000)
    formed = unpack(packet)
    wrong = r.sample(PAIRS,len(formed))
    out = r.choice(formed)
    new = r.choice([m for m in PAIRS if m not in formed])
    near = [m for m in formed if m!=out]+[new]
    unrelated = r.sample(PAIRS,16)
    return dict(intact=packet,wrong=pack_edges(wrong),near=pack_edges(near),
                unrelated=pack_edges(unrelated))


def decode_schedule(x):
    known = [v for w in x[2:5] for v in w[::2]]
    if len(set(known))==1:
        return pack_edges(known[:1])
    last = PAIRS.index(known[-1])
    require(len(set(known))==12 and last<116,'noncanonical suggestion')
    return pack_edges(known+list(PAIRS[last+1:last+5]))


def suggested_choice(packet,y,cold):
    edges = unpack(packet)
    if len(edges)==16:
        report = decide(edges,y)
        result = (report['mode']=='Posted',edges) if report['accepted'] else cold
    else:
        flip = int(sum(y[0])>sum(y[1]))
        votes = sum(b^flip for w in y[2:5] for b in w)
        report = dict(flip=flip,votes=votes,accepted=votes>=15,mode='Adjacent')
        result = (False,edges) if report['accepted'] else cold
    return result,dict(packet=packet.hex(),**report)


def sum_cost(*charges):
    return dict(cpu=sum(t['cpu'] for t in charges),wall=sum(t['wall'] for t in charges),
                kib=max(t['kib'] for t in charges))


def fit(tape,stage):
    x,y = tape['x'],tape['y']
    history(x,y,6)
    g,k = tape['g'],tape['k']
    require(tape['sha']==digest(canonical([x,y])),'tape')
    (choices,base,fresh,denom),common = measure(blank,x,y)
    cold = choices['cold']
    arms = {}

    def emit(name,fn,send=False):
        def run():
            (posted,edges),work = fn()
            return dict(posted=posted,edges=edges,work=work,raw=build(posted,edges).dump())
        result,extra = measure(run)
        costs = [common,extra]+([tape['tx']] if send else [])
        arms[name] = dict(result,cost=sum_cost(*costs),extra=extra)

    emit('cold',lambda:(cold,{}))
    if stage=='active':
        for name in ('peak','plain','map'):
            emit(name,lambda:(choices[name],{}))
        emit('deleted',lambda:(cold,{}))
        for name,wire in substitutions(bytes.fromhex(tape['packet']),g).items():
            for force in (False,True):
                emit(('force-' if force else '')+name,
                     lambda:assess(wire,x,y,denom,cold,force),True)
        emit('restored',lambda:assess(bytes.fromhex(tape['packet']),x,y,denom,cold,False),True)
        for i,j in [('cold','deleted'),('intact','restored')]:
            require(arms[i]['raw']==arms[j]['raw'] and arms[i]['work']==arms[j]['work'],'restore')
    elif stage=='offer':
        emit('offered',lambda:suggested_choice(bytes.fromhex(tape['packet']),y,cold),True)
        emit('decoded',lambda:suggested_choice(decode_schedule(x),y,cold))
    else:
        raise ValueError(stage)
    return dict(g=g,k=k,sha=tape['sha'],common=common,base=base,stable=fresh,denom=denom,arms=arms)


if __name__=='__main__':
    stage = sys.argv[1]
    tapes = read('receive-'+stage,FIRST)
    archive('recvfit-'+stage,lambda g,k:fit(tapes[g,k],stage),first=FIRST)
