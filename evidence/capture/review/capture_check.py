"""Finite prior checks and constructed interventions for the two-buffer diagnostic."""
from collections import Counter
from itertools import permutations,product
import json
import numpy as np

OPS={'add':np.add,'sub':np.subtract,'min':np.minimum,'max':np.maximum}
Z=[0]*6
TRI=[3]*6
LARGE=(-3,-2,-1,1,2,3)


def grid(values):
    a=np.asarray(values,dtype=np.int16)
    return a[np.indices((len(a),)*6,dtype=np.int8).reshape(6,-1)]


def calc(t,x):
    if type(t) is int:
        return x[t]
    op,a,b=t
    return OPS[op](calc(a,x),calc(b,x))


def triggers():
    # An ordered triple using distinct columns can always be renamed (0,1,2).
    for u,v in product(OPS,repeat=2):
        yield [v,[u,0,1],2]
        yield [v,0,[u,1,2]]


def payloads():
    for i,j in permutations(range(6),2):
        for op in OPS:
            yield [op,i,j]


def mask(x):
    return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')


def lemma():
    full=grid(range(-3,4))
    probe=grid(LARGE)
    tiny=grid((-1,0,1))
    options=list(payloads())
    nonpos=[mask(calc(p,full)<=0) for p in options]
    below=[mask(calc(p,probe)<0) for p in options]
    nonzero=[mask(calc(p,probe)!=0) for p in options]
    exceptions=Counter()
    result=Counter()
    for g in triggers():
        hot=mask(calc(g,full)>0)
        reduced=mask(calc(g,probe)>0)
        if not (calc(g,tiny)>0).any():
            raise AssertionError('missing small positive direction')
        result['triggers']+=1
        for i,p in enumerate(options):
            if not hot&nonpos[i]:
                result['strict_positive']+=1
                continue
            possible=reduced&below[i]
            if not possible:
                raise AssertionError(('possible zero without negative',g,p))
            result['negative_possible']+=1
            for j,q in enumerate(options):
                result['ordered_checks']+=1
                if not possible&nonzero[j]:
                    exceptions[p[0]+' with '+q[0]]+=1
    if set(exceptions)-{'max with sub'}:
        raise AssertionError('asymmetry required')
    return dict(result,exceptions=dict(exceptions),full_rows=full.shape[1],nonzero_rows=probe.shape[1])


def program(parts,law):
    if law not in ('guard','copy'):
        raise ValueError(law)
    return [[g,1-j if law=='guard' else -1,p,j if law=='guard' else 1-j]
            for j,(g,p) in enumerate(parts)]


def trace(system,rows,sign=1):
    state=[0,0]
    answers=[]
    states=[]
    for row in rows:
        if len(row)!=6 or any(type(v) is not int or abs(v)>3 for v in row):
            raise ValueError('row')
        old=[*state,0]
        state=[int(calc(p,row)) if calc(g,row)>old[c] else old[f] for g,c,p,f in system]
        answers.append(sign*max(state))
        states.append(state)
    return dict(replies=answers,states=states)


def distinguish(parts):
    """Return a legal eight-tick reset log for a specified equal-arithmetic pair."""
    rows=grid(LARGE)
    data=[(calc(g,rows),calc(p,rows)) for g,p in parts]
    witness=None
    for j in (0,1):
        g,p=data[j]
        h,q=data[1-j]
        ix=np.flatnonzero((g>0)&(p<0)&((h<=0)|(q!=0)))
        if len(ix):
            x=rows[:,ix[0]].tolist()
            witness=[x,x,Z]
            break
    if witness is None:
        small=grid((-1,0,1))
        v=small[:,np.flatnonzero(calc(parts[0][0],small)>0)[0]]
        witness=[(3*v).tolist(),v.tolist()]
    return [Z]*(8-len(witness))+witness


def raw_tests():
    rows=[Z]*8
    base=[rows,rows[:7]+[TRI]]
    return base+[[[sign*int(i==j) for i in range(6)]]+[Z]*7
                 for j in range(6) for sign in (1,-1)]


def detect_raw(answers):
    for j in range(6):
        for s in (1,-1):
            if [r[0] for r in answers[2:]]==[s*lot[0][j] for lot in raw_tests()[2:]]:
                return [j,s]
    return None


def payments(logs):
    return dict(resets=logs,settings=48*logs,tokens=16*logs,replies=8*logs)


def masked():
    parts=[(['max',0,['max',1,2]],['sub',0,1]),(['min',3,['min',4,5]],['max',3,4])]
    examples={}
    for law,read in [('guard',[3,3,0,0,0,0]),('copy',[0,0,0,1,1,1])]:
        actual=program(parts,law)
        changed=program(parts,'copy' if law=='guard' else 'guard')
        cases=[]
        for a in (1,2):
            row=[3,0,0,a,1,1]
            word=[row]+[Z]*6+[read]
            record=trace(actual,word)
            if record['replies']!=[3]*7+[a]:
                raise AssertionError('masked report')
            converse=trace(changed,word)['replies']
            if converse!=[3]*8:
                raise AssertionError('opposite twin')
            cases.append(dict(first=row,**record,opposite_replies=converse))
        examples[law]=dict(last=read,program=actual,cases=cases)
    return dict(examples=examples,per_pair_including_commissioning=payments(4),
                combined_including_commissioning=payments(6))


def equivalent():
    g=['min',0,['min',1,2]]
    pairs=[[(g,['max',0,1]),(g,p)] for p in (['min',0,1],['sub',0,1])]
    machines=[program(a,'copy') for a in pairs]
    x=grid(range(-3,4))
    writes=calc(g,x)>0
    high=calc(pairs[0][0][1],x)
    q,r=(calc(a[1][1],x) for a in pairs)
    if np.any(writes&((q>high)|(r>high))):
        raise AssertionError('lost dominance')
    rows=[[1,3,2,0,0,0]]+[Z]*7
    outputs=[trace(c,rows) for c in machines]
    if outputs[0]['replies']!=outputs[1]['replies'] or outputs[0]['states']==outputs[1]['states']:
        raise AssertionError('equivalence witness')
    return dict(controllers=machines,first=rows[0],log=outputs,firing_rows=int(writes.sum()),
                different_hidden_on_firing=int((writes&(q!=r)).sum()))


def run():
    return dict(lemma=lemma(),raw_panel=payments(len(raw_tests())),masked=masked(),equivalent=equivalent())


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
