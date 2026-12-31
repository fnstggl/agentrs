"""Learned deployment reader. Does not import producer models, solvers, VM or graders."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch

from gauge.review import gauge_source as src, gauge_vm as vm
if __package__:
    from . import induct_state as state
else:
    import induct_state as state

check = src.check
ARMS = tuple(state.SNAP)+state.CHANGES
HORIZONS = ('16','frozen','cold')


@lru_cache(1)
def functions():
    product = np.multiply.outer(np.arange(-64,65),np.arange(-32,33)).ravel()
    x = np.arange(-3072,3073)
    # The logistic identity avoids relying on a libm tanh table builder.
    u = 64/(1+np.exp(-x/256))-32
    curve = np.sign(u).astype(int)*np.floor(np.abs(u)+.5).astype(int)
    direct = state.nearest((32*torch.tanh(torch.tensor(x,dtype=torch.float32)/512)).numpy())
    check(np.array_equal(curve,direct) and np.array_equal(curve,-curve[::-1]),'activation arithmetic')
    return product,curve,src.canonical(product.tolist()).decode(),src.canonical(curve.tolist()).decode()


def transition(weights,scale,entry):
    check(weights.shape==(18,3) and weights.dtype.kind=='i' and np.abs(weights).max()<=32
          and scale in (-1,1),'legal coefficients')
    check(src.canonical(entry['weights'])==src.canonical(weights.tolist()) and type(entry['output']) is int
          and entry['output']==scale,'binding')
    product,curve,body,activation = functions()
    compact = entry['raw']
    check(compact.count('@product@')==compact.count('@curve@')==1,'fixed tables')
    raw = compact.replace('@product@',body).replace('@curve@',activation)
    check(src.sha(raw.encode())==entry['sha'],'byte identity')
    # Parse the compact program with table names as typed placeholders. Check the
    # precise template including all constant, index and connectivity operands.
    program = json.loads(compact.replace('@product@','"product"').replace('@curve@','"curve"'))
    token = np.arange(36)
    sign = token%2*2-1
    da,db,dc = weights[token//2].T
    signal,lag,change = da*sign,db,dc*sign
    instructions = [['input']]
    def slot(table):
        node = ['gather',0,table.tolist()]
        if node not in instructions:
            instructions.append(node)
        return instructions.index(node)
    # The invariant tables are distinct, but two learned projections can coincide.
    bias,carry,interaction = map(slot,(signal,lag,change))
    gate = len(instructions)
    instructions.extend([['combine',carry,interaction],['affine',gate,65,4192],['read',0],
        ['combine',gate+1,gate+2],['gather',gate+3,'product'],['affine',bias,32,3072],
        ['combine',gate+5,gate+4],['gather',gate+6,'curve'],['write',0,gate+7],
        ['affine',gate+7,scale,0]])
    expected = src.canonical(dict(initial=[0],nodes=instructions,out=gate+9)).decode()
    check(expected.replace('"product"','@product@').replace('"curve"','@curve@')==compact,
          'program structure')
    check(entry['cells']==1 and entry['nodes']==len(instructions) and
          entry['units']==len(instructions)+(gate-1)*36+len(product)+len(curve),
          'graph price')
    # Index by the previous emitted value. For a reversed coordinate the internal
    # cell is also reversed, so conjugate the old value by the output scale.
    z = np.arange(-32,33)[:,None]
    values = []
    cell = None
    for op,*args in program['nodes']:
        if op=='input':
            val = token
        elif op=='read':
            val = scale*z
        elif op=='write':
            cell = values[args[1]]
            val = None
        elif op=='affine':
            k,m,c = args
            val = values[k]*m+c
        elif op=='combine':
            val = values[args[0]]+values[args[1]]
        else:
            check(op=='gather','opcode')
            col,table = args
            if isinstance(table,str):
                table = {'curve':curve,'product':product}[table]
            ix = values[col]
            check(ix.min()>=0 and ix.max()<len(table),'gather index')
            val = np.asarray(table)[ix]
        values.append(val)
    predicted = values[program['out']]
    direct = state.nearest(32*np.tanh((signal*32+(lag+change)*scale*z)/512))*scale
    check(np.array_equal(predicted,direct) and np.array_equal(cell,scale*predicted),'all-state semantics')
    return predicted


def charges(arm,base,edit):
    if edit:
        check(arm['fit']==base['fit'] and arm['load']==base['load'],'copied training cost')
    slots = ('change','release','fit','load') if edit else ('load','fit','release')
    for k in slots:
        src.cost(arm[k])
    total = {q:sum(arm[k][q] for k in slots) for q in ('cpu','wall')}
    total['kib'] = max(arm[k]['kib'] for k in slots)
    check(arm['cost']==total,'individual charge')
    return src.cost(total,5)


def effects(tables,out,train,held,counters):
    target = tables['live']
    for key in ('history','format','interaction','restore','sham'):
        arm = tables[key]
        if key in ('restore','sham'):
            check(np.array_equal(arm,target) and np.array_equal(held[key],held['live'])
                  and np.array_equal(train[key],train['live']),'reversal/restoration')
        if key=='restore':
            check(out[key]['sha']==out['live']['sha'] and out[key]['raw']==out['live']['raw'],'restore')
        if key=='history':
            check((arm==arm[0]).all(),'history removal')
        if key=='format':
            check(np.array_equal(arm,arm[:,np.arange(36)^2]),'format removal')
        counters[key].update(cases=1,identical_bytes=int(out[key]['sha']==out['live']['sha']),
            identical_function=int(np.array_equal(arm,target)),identical_paid=int(np.array_equal(train[key],train['live'])),
            identical_goals=int(np.array_equal(held[key],held['live'])))


def solve_prefix(t,fit,goal,n,params,counters,edits):
    g = t['g']-478100
    x,y = t['x'][:n],t['y'][:n]
    suffix = '-cold' if n==32 else ''
    arms = {m:fit['arms'][m+suffix] for m in ARMS}
    note = fit['logs'][str(n)]
    check(note['prefix']==src.sha([x,y]) and set(note['log'])==set(state.SNAP),'paid commitment')
    src.cost(note['all'])
    features,up,occ = state.features(x,y)
    if n==16:
        counters.update(orientation_ties=int(up==0),
                        reversed_orientation=int((up>0)!=(goal['b']>0)))
    counters.update(unobserved_slots=int((occ==0).sum()),prefixes=1)
    selected,transitions,train,held,available = {},{},{},{},{}
    for m in ARMS:
        row = arms[m]
        edit = m in state.CHANGES
        if edit:
            weights,sign = state.controls(selected['live'],m)
        else:
            sign = 1
            r = note['log'][m]
            if params is None:
                weights = np.array(row['weights'])
                check(r['parameters']==state.fingerprint(g,m) and r['features']==src.sha(features.numpy().tobytes())
                      and r['active']==np.count_nonzero(weights,axis=0).tolist(),'recorded coefficient summary')
            else:
                log,weights,v = state.infer(params[g,m],features,x)
                check(src.canonical(r)==src.canonical(log),('inference',m,g,n))
            counters.update(passes=1,emitted_coefficients=int(weights.size))
        selected[m] = weights
        transitions[m] = transition(weights,sign,row)
        train[m] = vm.execute(transitions[m],t['x'])
        held[m] = vm.execute(transitions[m],goal['x'])
        if not edit:
            check(vm.digest(train[m][:n])==note['log'][m]['forecast'],'paid neural parity')
        available[m] = charges(row,arms['live'],edit) and src.cost(t['cost'],10)
        counters.update(graphs=1,eligible_graphs=int(available[m]))
        counters[f'{m}_units_{row["units"]}'] += 1
    effects(transitions,arms,{m:train[m][:n] for m in ARMS},held,edits)
    return train,held,available


def summarize(scores):
    out = {}
    for (kind,point),rows in scores.items():
        data = np.asarray(rows)
        check(data.shape==(8,len(ARMS)),'independent history denominator')
        delta = data[:,ARMS.index('live'),None]-data
        entry = dict(mean=data.mean(0).tolist(),wins=(delta>0).sum(0).tolist(),losses=(delta<0).sum(0).tolist())
        if kind in ('Filter','Flux'):
            entry['effects'] = {m:delta[:,ARMS.index(m)].tolist() for m in ('history','format','interaction')}
        out.setdefault(kind,{})[point] = entry
    return out


def panel(buyer,goals,params):
    tapes,proposed,grades = [src.read(s+'-'+buyer) for s in ('tapes','learn','grade-learn')]
    replays = src.read('learn-again-info') if buyer=='info' else [None]*len(tapes)
    counters = Counter()
    edits = defaultdict(Counter)
    scores = defaultdict(list)
    for t,f,g,q,replay in zip(tapes,proposed,grades,goals,replays,strict=True):
        check(t['sha']==f['sha']==g['sha']==src.sha([t['x'],t['y']]),'tape')
        check(t['prices']=={str(n):src.bill(n) for n in (16,32)},'prices')
        check(set(f['arms'])==set(g['arms'])=={m+s for m in ARMS for s in ('','-cold')} and
              set(f['logs'])=={'16','32'} and g['reference'] is None,'arm coverage')
        outputs = {n:solve_prefix(t,f,q,n,params,counters,edits) for n in (16,32)}
        for m in ARMS:
            check(f['arms'][m]['load']==f['arms'][m+'-cold']['load'],'shared immutable prior')
        for label,n,deadline in (('16',16,16),('frozen',16,32),('cold',32,32)):
            train,held,ok = outputs[n]
            qualities = []
            for m in ARMS:
                key = m+('-cold' if n==32 else '')
                check(set(g['arms'][key])==({'32'} if n==32 else {'16','32'}),'head deadlines')
                score = g['arms'][key][str(deadline)]
                check(score['artifact']==f['arms'][key]['sha'],'frozen bytes')
                vm.grade(score,train[m][:deadline],held[m],np.asarray(t['y'][:deadline]),q,ok[m],counters)
                qualities.append(score['q'])
            check(qualities[ARMS.index('live')]==qualities[ARMS.index('sham')]==qualities[ARMS.index('restore')],
                  'sign and restore quality')
            scores[t['k'],label].append(qualities)
        check(set(g['execution'])=={r['sha'] for r in f['arms'].values()},'execution coverage')
        for fee in g['execution'].values():
            src.cost(fee)
        if replay is not None:
            seal = src.sha([{m:v['sha'] for m,v in f['arms'].items()},
                            {k:dict(log=v['log'],prefix=v['prefix']) for k,v in f['logs'].items()},t['sha']])
            check(replay==dict(g=t['g'],k=t['k'],sha=t['sha'],seal=seal,cost=replay['cost'],actions=0),
                  'info rehearing')
            src.cost(replay['cost'])
            counters['replays'] += 1
    return dict(counts=counters,edits=edits,metrics=summarize(scores),release=src.sha(proposed),
                scored=src.sha(grades),reset=src.sha(replays) if buyer=='info' else None)


if __name__=='__main__':
    root = Path(sys.argv[1]) if len(sys.argv)>1 else state.ROOT
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params = None if str(root)=='archive' else {(g,m):state.load(root,g,m) for g in range(8) for m in state.SNAP}
    goals = src.read('goals')
    result = {b:panel(b,goals,params) for b in src.BUYERS}
    print(src.canonical(dict(order=ARMS,panels=result)).decode())
