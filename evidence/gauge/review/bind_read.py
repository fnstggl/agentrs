"""Read the original four-port transfer histories with independent review modules."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import gzip
import json
import math
import os
import sys
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from gauge.review import gauge_source as src, gauge_vm as vm, gauge_read as prior
from gauge.review import induct_state as net, preserve_bank as edits

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
check,sha,encode = src.check,src.sha,src.canonical
ROOT = Path('work/.cache/gauge')
FIRST = 498100
PRICES = (4,8,16)
ARMS = ('deleted','intact','base','wrong','misleading','restored')


def rows(label):
    buf = gzip.decompress((src.FOLDER/(label+'.json.gz')).read_bytes())
    data = json.loads(buf)
    check([(d['g'],d['k']) for d in data]==list(product(range(FIRST,FIRST+8),src.LAWS))
          and buf==encode(data),'membership')
    return data


def combine(parts):
    for fee in parts:
        src.cost(fee)
    return dict(cpu=sum(v['cpu'] for v in parts),wall=sum(v['wall'] for v in parts),
                kib=max(v['kib'] for v in parts))


@lru_cache(None)
def local_models(g):
    weights,h = net.load(ROOT/'prior',g,'live')
    ref = edits.records()[g]['methods']['both']
    with np.load(ROOT/'ranking'/f'{g}-both.npz',allow_pickle=False) as pack:
        tensors = dict(pack)
    mu,sd = tensors.pop('mu'),tensors.pop('sd')
    check(edits.parameter_hash(tensors)==ref['net'] and
          sha(mu.tobytes()+sd.tobytes())==ref['scaling'],'selector')
    return (weights,h),(tensors,mu,sd),ref['net']


def choose(g,x,y):
    # Compute only from recipient history or, in a separate call, donor history.
    params,selector,seal = local_models(g)
    data,_,_ = net.features(x,y)
    log,w,_ = net.infer(params,data,x)
    bank,ids = edits.bank(w)
    z = edits.all_states(bank,x)
    f,ll,count = edits.columns(bank,ids,np.asarray(x),np.asarray(y),z)
    rank = edits.scores(f,selector)
    win = int(ids[np.argmax(rank[ids])])
    info = dict(default=win,local=params[1],selector=seal,proposals=sha(bank.tobytes()),
                estimate=sha(rank.tobytes()),prefix=sha([x,y]),points=w.tolist())
    traces = dict(allowed=ids.tolist(),descriptors=sha(f.tobytes()),states=sha(z.tobytes()),
                  ll=ll.tolist(),terms=count.tolist(),projections=info['proposals'])
    return info,bank,z,log,traces,rank


@lru_cache(1)
def tables():
    prod = [a*b for a in range(-64,65) for b in range(-32,33)]
    values = [32*math.tanh(u/512) for u in range(-3072,3073)]
    curve = [int(math.copysign(math.floor(abs(v)+.5),v)) for v in values]
    return encode(prod),encode(curve)


def read_graph(graph,w):
    """Expand both public tables. Run every input on every legal old state."""
    check(graph['weights']==w.tolist() and graph['output']==1 and w.shape==(18,3)
          and np.max(abs(w))<=32,'recipient coefficients')
    raw = graph['raw'].encode()
    check(raw.count(b'@product@')==raw.count(b'@curve@')==1,'packing')
    for key,body in zip((b'@product@',b'@curve@'),tables()):
        raw = raw.replace(key,body)
    program = json.loads(raw)
    check(sha(raw)==graph['sha'] and raw==encode(program),'graph hash')
    ops = program['nodes']
    units = len(ops)+sum(len(row[2]) for row in ops if row[0]=='gather')
    check(program['initial']==[0] and program['out']==13 and
          (graph['nodes'],graph['cells'],graph['units'])==(14,1,14652)==(len(ops),1,units),'capacity')
    v = []
    old = np.arange(-32,33)[:,None]
    tokens = np.arange(36)
    update = None
    for op,*args in ops:
        if op=='input':
            val = tokens
        elif op=='gather':
            i,t = args
            ix = v[i]
            check(ix.min()>=0 and ix.max()<len(t),'lookup')
            val = np.asarray(t)[ix]
        elif op=='read':
            check(args==[0],'memory')
            val = old
        elif op=='write':
            check(args[0]==0 and update is None,'writer')
            update = v[args[1]]
            val = None
        elif op=='combine':
            val = v[args[0]]+v[args[1]]
        elif op=='affine':
            val = v[args[0]]*args[1]+args[2]
        else:
            raise ValueError(op)
        v.append(val)
    s = (tokens%2)*2-1
    a,b,c = w[tokens//2].T
    for i,arr in enumerate((a*s,b,c*s),1):
        check(ops[i]==['gather',0,arr.tolist()],'bound ports')
    expected = net.nearest(32*np.tanh((32*a*s+(b+c*s)*old)/512))
    check(np.array_equal(update,expected) and np.array_equal(v[13],expected),'recurrence')
    return update


def donor(i,track,learned,chosen,meter):
    g,k = track['g'],track['k']
    check(g==478100+i and track['sha']==learned['sha']==chosen['sha']==sha([track['x'],track['y']]),
          'donor provenance')
    x,y = track['x'][:16],track['y'][:16]
    check(track['prices']['16']==src.bill(16) and x[:2]==src.OPEN,'donor prices')
    uniforms = src.stream(g+100000).random((32,8))
    check(y==[src.reply(src.hidden(g,k),w,u) for w,u in zip(x,uniforms)],'donor sensor')
    info,bank,z,log,summaries,rank = choose(i,x,y)
    source = learned['arms']['live']
    a = learned['logs']['16']
    entry = chosen['arms']['both']
    b = chosen['logs']['16']
    check(a['prefix']==b['prefix']==info['prefix'] and a['log']['live']==log,'donor model')
    read_graph(source,np.asarray(info['points']))
    check(b['prior']==source['sha'] and all(b[name]==value for name,value in summaries.items()),
          'donor search')
    check(b['ranking']['both']==dict(sha=info['selector'],scores=rank.tolist()),'donor scores')
    edit = info['default']
    check(b['chosen']['both']==entry['chosen']==edit and edits.decode(edit)==entry['edit'],'donor edit')
    trans = read_graph(entry,bank[edit])
    check(np.array_equal(vm.execute(trans,x),z[edit]),'donor graph')
    check(source['cost']==combine([source[t] for t in ('load','fit','release')]) and
          entry['cost']==combine([source['cost'],b['common'],entry['ranking'],entry['release']]),
          'donor work')
    check(src.cost(track['cost'],10) and src.cost(entry['cost'],5),'donor limits')
    meter['donor_buyer_32'].append(track['cost'])
    meter['donor_graph_16'].append(entry['cost'])
    return entry


def messages(g,k,d):
    chosen = d[g,k]
    other = d[g,'Filter' if k=='Flux' else 'Flux']
    a,b,f,c = chosen['edit']
    wire = dict(intact=chosen['edit'],base=[0]*4,deleted=None,wrong=[a,2-b,1-f,c],
                misleading=other['edit'],restored=chosen['edit'])
    return dict(g=g,k=k,origin=chosen['sha'],original=chosen['cost'],
                misleading=other['sha'],other=other['cost'],
                wires={m:None if z is None else encode(z).decode() for m,z in wire.items()},
                bytes={m:0 if z is None else len(encode(z)) for m,z in wire.items()})


def port(message,default):
    if message is None:
        return default
    p = json.loads(message)
    check(type(p) is list and len(p)==4 and
          all(type(v) is int and 0<=v<n for v,n in zip(p,(4,3,2,3))) and
          encode(p).decode()==message,'illegal packet')
    a,b,f,c = p
    return 18*a+6*b+3*f+c


def subject(g,k):
    v,r,h,a,_ = src.hidden(g,k)
    s = 1+g%7
    direction = -src.hidden(g-20000,k)[4]
    return tuple(v[(j+s)%8] for j in range(8))+(4,),r,h,a,direction


def recipient(g,k):
    env = subject(g,k)
    x = src.OPEN+[prior.order(prior.KEYS[11-j//8],j%8) for j in range(14)]
    u = src.stream(g+100000).random((16,8))
    y = [src.reply(env,w,row) for w,row in zip(x,u,strict=True)]
    goal_x = src.stream(g+200000).integers(36,size=(128,24)).tolist()
    z = [src.states(w,*env[:3]) for w in goal_x]
    target = dict(a=env[3],b=env[4],z=z)
    return x,y,goal_x,target


def grade(train,y,states,goal,ok,stats):
    # Integer likelihood-product reference. Replicate floating reduction only
    # to check the stored coefficient, value and prediction byte strings.
    coeff,posterior,ll,abc = vm.head(train,np.asarray(y))
    cal = np.asarray(vm.GRID)/100
    p = cal[:,0:1]+cal[:,1:]*train.reshape(1,-1)/32
    likelihood = np.log(np.where(np.ravel(y),p,1-p)).sum(1)
    weights = np.exp(likelihood-likelihood.max())
    weights /= weights.sum()
    h = weights@cal
    check(abs(coeff-h).max()<1.e-13 and abs(weights-posterior).max()<1.e-13
          and abs(likelihood-ll).max()<2.e-12,'exact likelihood products')
    target = np.asarray(goal['z'])
    base,slope = goal['a'],goal['b']
    def truth(v):
        return (base*32+slope*v)/3200
    pred = h[0]+h[1]*states/32
    difference = abs(pred-truth(target))
    matches = int((difference==0).sum())
    rational = vm.exact_count(abc,states,target,base,slope)
    stats['equality_discrepancies'] += int(rational!=matches)
    stats['float_equal'] += matches
    stats['rational_equal'] += rational
    return dict(q=1-float(difference.mean()) if ok else 0,ok=ok,mse=float((difference**2).mean()),
                head=h.tolist(),ll=likelihood.tolist(),weights=weights.tolist(),
                front=float(difference[:,:8].mean()),tail=float(difference[:,8:].mean()),
                probability_matches=matches,exact=int((target==states).sum()),
                true_head_q=1-float(abs(truth(target)-truth(states)).mean()),
                true_state_q=1-float(abs(truth(target)-(h[0]+h[1]*target/32)).mean()),
                train=vm.digest(train),test=vm.digest(states),prediction=sha(pred.tobytes()))


def account(g,k,tx,t,s,costs,stats,effects):
    x,y,goals,target = recipient(g,k)
    local = (g-FIRST+1)%8
    check(t['receiver']==local and t['x']==x and t['y']==y and t['prices']==src.bill(16),
          'recipient history')
    check(sha([x,y])==t['sha']==s['sha'] and s['goal']==sha([goals,target]),'target')
    check(set(t['fits'])==set(s['scores'])==set(map(str,PRICES)),'prices')
    costs['acquire'].append(t['cost'])
    costs['load'].append(t['load'])
    costs['grade'].append(s['cost'])
    src.cost(s['cost'])
    for n in PRICES:
        fit = t['fits'][str(n)]
        a,b = x[:n],y[:n]
        info,bank,trajectories,_,traces,_ = choose(local,a,b)
        check(info==fit['details'],'local default and bank')
        check(set(fit['arms'])==set(ARMS),'arms')
        costs['common'].append(fit['common'])
        answers = {}
        for m in ARMS:
            entry = fit['arms'][m]
            idx = port(tx['wires'][m],info['default'])
            check(entry['choice']==idx,'chosen packet')
            check(entry['cost']==combine([t['load'],fit['common'],entry['emission']]),'receiver work')
            costs['emission'].append(entry['emission'])
            costs['charged'].append(entry['cost'])
            trans = read_graph(entry,bank[idx])
            train = vm.execute(trans,a)
            check(np.array_equal(train,trajectories[idx]),'integer execution')
            test = vm.execute(trans,goals)
            ok = src.cost(t['cost'],10) and src.cost(entry['cost'],5)
            scores = grade(train,b,test,target,ok,stats)
            answers[m] = dict(scores,artifact=entry['sha'],index=idx)
            stats['grades'] += 1
            stats['eligible'] += int(ok)
            stats['all_state_inputs'] += int(trans.size)
            stats['noncanonical_candidate'] += int(idx not in traces['allowed'])
        check(encode(answers)==encode(s['scores'][str(n)]), (g,k,n,'grade'))
        check(answers['intact']==answers['restored'] and
              fit['arms']['intact']['raw']==fit['arms']['restored']['raw'],'restore')
        stats['restores'] += 1
        stats['base_reversals'] += int(info['points'][16][0]<0)
        effects[k,n].append(answers)


def impacts(matrix):
    result = {}
    for (law,n),group in sorted(matrix.items()):
        check(len(group)==8,'pairs')
        def summary(arm):
            diff = [v[arm]['q']-v['deleted']['q'] for v in group]
            return dict(delta=diff,losses=sum(d<0 for d in diff),wins=sum(d>0 for d in diff),
                        harm_over_02=sum(d<-.02 for d in diff),
                        same_graph=sum(v[arm]['artifact']==v['deleted']['artifact'] for v in group),
                        same_prediction=sum(v[arm]['prediction']==v['deleted']['prediction'] for v in group))
        item = {m:summary(m) for m in ('intact','misleading','wrong')}
        item['wrong_over_intact'] = sum(v['wrong']['q']>v['intact']['q'] for v in group)
        item['base_over_intact'] = sum(v['base']['q']>v['intact']['q'] for v in group)
        result[law+str(n)] = dict(mean=[sum(v[m]['q'] for v in group)/8 for m in ARMS],**item)
    return result


def audit():
    fees = defaultdict(list)
    stats, wire = Counter(),Counter()
    effects = defaultdict(list)
    donor_sets = [src.read(z+'-horizon') for z in ('tapes','learn','preserve')]
    donors = {}
    for a,b,c in zip(*donor_sets,strict=True):
        g,k = a['g'],a['k']
        d = donor(g-478100,a,b,c,fees)
        donors[g+20000,k] = d
        stats['intact_unmodified'] += int(d['chosen']==0)
        stats['intact_prototype'] += int(d['edit'][0]==3)
        stats[k+'_intact_prototype'] += int(d['edit'][0]==3)
        stats[k+'_omit_second'] += int(d['edit'][2]==1)
    for out,t,s in zip(rows('send'),rows('recipient'),rows('transfer'),strict=True):
        g,k = out['g'],out['k']
        tx = messages(g,k,donors)
        check(encode(out)==encode(dict(tx,cost=out['cost'])),'origin and serialization')
        check(all(v==(0 if m=='deleted' else 9) for m,v in out['bytes'].items()),'wire sizes')
        wire.update(out['bytes'])
        same = tx['wires']['misleading']==tx['wires']['intact']
        stats['misleading_equals_intact'] += int(same)
        stats[k+'_same_packet'] += int(same)
        fees['send'].append(out['cost'])
        account(g,k,tx,t,s,fees,stats,effects)
    charges = {k:dict(sum_or_peak=combine(v),max_cpu=max(t['cpu'] for t in v),records=len(v))
               for k,v in fees.items()}
    return dict(counts=stats,wire_bytes=wire,arms=ARMS,results=impacts(effects),costs=charges,
                price_each={n:src.bill(n) for n in PRICES})


if __name__=='__main__':
    if len(sys.argv)>1:
        ROOT = Path(sys.argv[1])
    print(encode(audit()).decode())
