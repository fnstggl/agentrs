"""Read the common fit and grade protocol without running a proposal mechanism."""
from collections import Counter
from functools import lru_cache
import json
import math
import numpy as np
if __package__:
    from . import gauge_source as a
else:
    import gauge_source as a

check = a.check
GRID = [(base,slope) for base in (40,50,60) for slope in (34,-34)]


@lru_cache(16)
def grid(r,flux):
    return np.array([[[a.step(s,e,r,flux and change) for e in range(-4,5)]
                        for change in (False,True)] for s in range(-32,33)])


def table(entry):
    spec = entry['spec']
    mode,gains,r = (spec[k] for k in ('mode','gains','r'))
    check(type(r) is int and (mode,r) in (('memoryless',0),('current',3),('current',4),
            ('flux',3),('flux',4)) and len(gains)==8 and all(type(e) is int and abs(e)<=4 for e in gains),
          'deployed domain')
    current = r!=0
    program = json.loads(entry['raw'])
    check(a.canonical(program)==entry['raw'].encode() and a.sha(program)==entry['sha'],'lock')
    nodes = program['nodes']
    units = len(nodes)+sum(len(node[2]) for node in nodes if node[0]=='gather')
    check(len(nodes)==entry['nodes']<=256 and entry['units']==units<=65536 and
          program['initial']==([0] if current else []) and entry['cells']==int(current),'VM size')
    z = np.arange(-32,33)[:,None]
    token = np.arange(36)[None,:]
    values = []
    next_state = None
    for op,*args in nodes:
        if op=='input':
            value = token
        elif op=='constant':
            value, = args
        elif op=='read':
            check(current and args==[0],'read')
            value = z
        elif op=='write':
            check(current and args[0]==0 and next_state is None,'write')
            next_state = values[args[1]]
            value = None
        elif op=='affine':
            first,scale,bias = args
            value = values[first]*scale+bias
        elif op=='combine':
            value = values[args[0]]+values[args[1]]
        elif op=='compare':
            value = values[args[0]]==values[args[1]]
        elif op=='select':
            value = np.where(*(values[j] for j in args))
        else:
            check(op=='gather','opcode')
            idx = values[args[0]]
            check(idx.min()>=0 and idx.max()<len(args[1]),'table range')
            value = np.asarray(args[1])[idx]
        values.append(value)
    result = np.broadcast_to(values[program['out']],(65,36))
    signal = np.asarray(gains+[4])[token//4]*((token%2)*2-1)
    expected = grid(r,mode=='flux')[z+32,token//2%2,signal+4]
    check(np.array_equal(result,expected) and (not current or np.array_equal(result,next_state)),
          'all-state transition')
    return result


def execute(lookup,x):
    z = np.zeros(len(x),int)
    history = []
    for t in np.array(x).T:
        z = lookup[z+32,t]
        history.append(z)
    return np.array(history).T.copy()


def head(train,bits):
    stats = Counter(zip(train.ravel().tolist(),bits.ravel().tolist()))
    weights = []
    for alpha,beta in GRID:
        w = 1
        for (z,y),n in stats.items():
            p = alpha*32+beta*z
            w *= (p if y else 3200-p)**n
        weights.append(w)
    total = sum(weights)
    A,B = (sum(w*q for w,q in zip(weights,col)) for col in zip(*GRID))
    coeff = [A/(total*100),B/(total*100)]
    ll = [math.log(w)-train.size*math.log(3200) for w in weights]
    return np.array(coeff),np.array([w/total for w in weights]),np.array(ll),(A,B,total)


def exact_count(integer_abc,test,target,alpha,beta):
    A,B,C = integer_abc
    target_state = []
    for z in range(-32,33):
        state,residue = divmod(32*(A-C*alpha)+B*z,C*beta)
        target_state.append(state if not residue else 99)
    return int(np.count_nonzero(np.array(target_state)[test+32]==target))


def digest(matrix):
    return a.sha(matrix.astype(np.int8).tobytes())


def grade(row,train,test,bits,goal,ok,counts):
    coeff,mass,ll,abc = head(train,bits)
    check(np.max(np.abs(np.array(row['ll'])-ll))<2.e-12 and
          np.max(np.abs(np.array(row['weights'])-mass))<1.e-13 and
          np.max(np.abs(np.array(row['head'])-coeff))<1.e-13,'exact head check')
    # Also reproduce floating operation order to check prediction locks and exact float matches.
    cal = np.asarray(GRID)/100
    p = cal[:,0:1]+cal[:,1:]*train.reshape(1,-1)/32
    loglike = np.log(np.where(bits.ravel(),p,1-p)).sum(1)
    u = np.exp(loglike-loglike.max())
    weight = u/u.sum()
    estimate = weight@cal
    check(loglike.tolist()==row['ll'] and weight.tolist()==row['weights']
          and estimate.tolist()==row['head'],'operational calibration')
    readings = estimate[0]+estimate[1]*test/32
    truth = np.asarray(goal['z'])
    A,B = goal['a'],goal['b']
    probability = (32*A+B*truth)/3200
    diff = np.abs(readings-probability)
    n = int(np.count_nonzero(readings==probability))
    exact = exact_count(abc,test,truth,A,B)
    expected = dict(head=row['head'],weights=row['weights'],ll=row['ll'],artifact=row['artifact'],
        cost=row['cost'],q=1.-float(diff.mean()) if ok else 0,ok=ok,mse=float((diff**2).mean()),
        probability_matches=n,exact=int(np.count_nonzero(test==truth)),train=digest(train),test=digest(test),
        front=float(diff[:,:8].mean()),tail=float(diff[:,8:].mean()),prediction=a.sha(readings.tobytes()),
        true_state_q=1-float(np.abs(probability-(estimate[0]+estimate[1]*truth/32)).mean()),
        true_head_q=1-float(np.abs(probability-(32*A+B*test)/3200).mean()))
    check(a.canonical(expected)==a.canonical(row),'grade')
    a.cost(row['cost'])
    counts.update(grades=1,eligible=int(ok),float_equal=n,rational_equal=exact,
                  equal_count_differs=int(n!=exact))


def read(buyer):
    groups = [a.read(s) for s in ('tapes-'+buyer,'fit-'+buyer,'grade-fit-'+buyer,'goals')]
    counts = Counter()
    for t,f,g,goal in zip(*groups,strict=True):
        check(t['sha']==f['sha']==g['sha']==a.sha([t['x'],t['y']]),'source')
        for n in (16,32):
            check(f['logs'][str(n)]['prefix']==a.sha([t['x'][:n],t['y'][:n]]),'prefix')
        specs = f['arms']|{'oracle':g['reference']}
        names = ('memoryless','best','modal','marginal','joint','start','random')
        check(set(specs)==set(g['arms'])==({'oracle'}|{m+s for m in names for s in ('','-cold')}),
              'arm coverage')
        bank = {}
        for m,item in specs.items():
            h = item['sha']
            trans = table(item)
            if h not in bank:
                bank[h] = execute(trans,t['x']),execute(trans,goal['x'])
            train,test = bank[h]
            if m=='oracle':
                check(test.tolist()==goal['z'],'privileged model')
            else:
                q,v = item['fit'],item['release']
                a.cost(q)
                a.cost(v)
                check(item['cost']==dict(cpu=q['cpu']+v['cpu'],wall=q['wall']+v['wall'],
                                         kib=max(q['kib'],v['kib'])),'emission accounting')
            ok = a.cost(item['cost'],5) and a.cost(t['cost'],10)
            deadlines = (32,) if m.endswith('-cold') else (16,32)
            check(set(g['arms'][m])==set(map(str,deadlines)),'frozen deadlines')
            for n in deadlines:
                score = g['arms'][m][str(n)]
                check(score['artifact']==h,'immutable graph')
                grade(score,train[:n],test,np.asarray(t['y'][:n]),goal,ok,counts)
        check(set(g['execution'])==set(bank),'scored artifacts')
        for fee in g['execution'].values():
            a.cost(fee)
        counts.update(graphs=len(specs),distinct_within_case=len(bank))
    return dict(grades=a.sha(groups[2]),fits=a.sha(groups[1]),counts=counts)


if __name__=='__main__':
    print(a.canonical({b:read(b) for b in a.BUYERS}).decode())
