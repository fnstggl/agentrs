"""Independent replay of the held pair-selection diagnostic, without importing the study."""
import argparse
import base64
from collections import defaultdict
from hashlib import sha256
from itertools import combinations,product
import json
import lzma
import math
from pathlib import Path
from random import Random
import sys
import numpy as np


I = range(8)
OLD = [[i,i,0] for i in I]
DEST = np.arange(672)//84
OPTIONS = np.asarray([(a,b,d) for i,d,a,b in product(I,range(2),I,I)
                      if len({i,a,b})==3],np.int32)
PAIR = np.asarray([(4*i+s,4*j+t) for i,j in combinations(I,2)
                   for s,t in product(range(4),repeat=2)])
L,R = PAIR.T
NAMES = ('live100','rotated100','live1000','rotated1000','additive','raw',
         'linear','independent','random','all')
CLOCK = np.array([3**i for i in I])


def check(condition,field):
    if not condition:
        raise ValueError(field)


def raw(item):
    return json.dumps(item,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sig(data):
    return sha256(data).hexdigest()


def float_sig(values):
    return sig(np.asarray(values,dtype='<f8').tobytes())


def stream(key,kind,count,n):
    rng = Random(f'heat/control/{key}/{kind}')
    return np.array([rng.randrange(3)-1 for _ in range(count*n*8)],np.int32).reshape(count,n,8)


def device(h,i,held):
    key = f'pair/{int(held)}/{h}/{i}'
    rng = Random(key)
    w = [1+j//2 for j in I]
    rng.shuffle(w)
    b = rng.randrange(17)-8
    noisy = bool(rng.getrandbits(1))
    active = rng.sample(I,8 if held else rng.randrange(2,6))
    lag = set(rng.sample(active,(3 if held else 1)*rng.getrandbits(1)))
    true = [row.copy() for row in OLD]
    for j in active:
        true[j] = rng.sample([k for k in I if k!=j],2)+[int(j in lag)]
    tapes = stream(key,'calibration',24,8)
    y = simulate([true],w,tapes)[0][0]
    if noisy:
        rand = Random('heat/noise/'+key)
        y += [[rand.getrandbits(4).bit_count()-2 for _ in I] for _ in range(24)]
    rows = [[x.tolist(),[b]+(v+b).tolist()] for x,v in zip(tapes,y)]
    return dict(key=key,w=w,b=b,noisy=noisy,z=true,paid=rows[:8],more=rows[8:])


def simulate(graphs,w,tapes,detail=False):
    """Use an explicit rolling state and nearest-even division on complete numerators."""
    g = np.asarray(graphs,np.int32)
    p,q,lag = g.transpose(2,0,1)
    check(g.shape==(len(g),8,3) and g.min()>=0 and g.max()<=7 and lag.max()<=1,'shape')
    rows = np.arange(len(g))[:,None]
    now = prev = np.zeros((len(g),8,len(tapes)),np.int32)
    output,trajectory = [],[]
    for command in np.asarray(tapes,np.int32).transpose(1,2,0):
        primary = np.where(lag[:,:,None],prev[rows,p],now[rows,p])
        z = 3*now+2*primary+now[rows,q]+16*command
        prev,now = now,np.rint(z/8).astype(np.int32)
        output.append(np.einsum('ijk,j->ik',now,np.array(w,np.int32)))
        if detail:
            trajectory.append(now)
    return np.stack(output,axis=2),np.stack(trajectory,axis=0) if detail else None


def observations(rows):
    x,y = zip(*rows)
    y = np.asarray(y,np.int32)
    return x,y[:,1:]-y[:,0,None]


def cost(delta,noisy):
    a = abs(delta)
    sq = (a*a).sum((1,2))
    if not noisy:
        return np.where(sq>0,10**6+sq,0)
    logcost = np.log(6/np.array([6.,4.,1.]))
    loss = logcost[np.minimum(a,2)].sum((1,2))
    return np.where(a.max((1,2))>2,10**6+sq,loss)


def moves(base):
    out = np.tile(base,(672,1,1))
    out[np.arange(672),DEST] = OPTIONS
    return out


def prefix(rows,w,noisy,depth):
    x,y = observations(rows)
    g = np.array(OLD,np.int32)
    start = cost(simulate([g],w,x)[0]-y,noisy)[0]
    steps,spent = [],1
    for _ in range(depth):
        if start<10**6:
            break
        options = moves(g)
        scores = cost(simulate(options,w,x)[0]-y,noisy)
        spent += len(options)
        k = int(scores.argmin())
        if scores[k]>=start:
            break
        steps.append(k)
        g,start = options[k],scores[k]
    one = moves(g)
    predicted,cells = simulate(np.vstack((g[None],one)),w,x,True)
    residual = y-predicted[0]
    losses = cost(predicted[1:]-y,noisy)
    selected = []
    for j in I:
        ids = [k for k in range(84*j,84*(j+1)) if not np.array_equal(g[j],OPTIONS[k])]
        selected.extend(sorted(ids,key=losses.__getitem__)[:4])
    ids = np.array(selected)
    change = predicted[1+ids]-predicted[0]
    activity = cells[:,1+ids]-cells[:,0,None]
    details = dict(steps=steps,meter=dict(frames=64*spent,proposals=spent))
    return g,ids,residual,change,activity,details


def features(g,w,ids,residual,change,activity):
    """Only paid single substitutions enter this function."""
    scale = max(1.,float(np.sqrt((residual.astype('f')**2).mean())))
    r = residual.astype('f')[None]/scale
    d = change.astype('f')/scale
    e = r-d
    # Preserve the second float32 mean over repeated per-time residuals.
    power = np.repeat((r*r).mean(1,keepdims=True),8,axis=1).mean(1).repeat(32,0)
    averages = np.stack([power,(r*d).mean(1),
                         (d*d).mean(1),(abs(e)-abs(r)).mean(1),(d!=0).mean(1),
                         (e==0).mean(1)-(r==0).mean(1),
                         (e>0).mean(1)-(e<0).mean(1)],axis=-1)
    w = np.array(w)
    dst = DEST[ids]
    a,b,delay = OPTIONS[ids].T
    u,v,prior = g[dst].T
    load = np.bincount(g[:,:2].flatten(),minlength=8)/8
    meta = np.column_stack([w[dst]/4,w[a]/4,w[b]/4,delay,prior,a==u,b==v,a==v,b==u,
                            load[dst],load[a],load[b],u==dst,
                            (activity!=0).mean((0,2,3)),abs(activity).mean((0,2,3)),
                            np.tile([np.log(scale),np.log(8)],(32,1))])
    dots = d.reshape(32,64)
    gram = (dots@dots.T)/64
    power = gram.diagonal()
    agree = gram[L,R]
    cov = (d*r).mean((1,2))
    linear = 2*(cov[L]+cov[R])-power[L]-power[R]-2*agree
    def count(out,sources):
        return (out[L]==sources[R]).astype(int)+(out[R]==sources[L])
    relation = np.column_stack([*(count(dst,col) for col in (a,b,u,v)),
                                a[L]==a[R],b[L]==b[R],count(a,b),
                                delay[L]*delay[R],w[dst[L]]==w[dst[R]],agree,linear,
                                agree/np.sqrt(1.e-6+power[L]*power[R])])
    return averages.astype('f'),meta.astype('f'),PAIR,relation.astype('f')


def combine(g,ids):
    joint = np.tile(g,(448,1,1))
    for part in (ids[L],ids[R]):
        joint[np.arange(448),DEST[part]] = OPTIONS[part]
    return joint


def continuation(graph,ids,both,w,more):
    x,y = observations(more)
    branches = np.concatenate(([graph],moves(graph)[ids],both))
    delta = simulate(branches,w,x)[0]-y
    ss = (delta*delta).sum((1,2))
    u = -ss/max(ss[0],128)
    one = u[1:33]-u[0]
    gain = u[33:]-u[0]
    extra = gain-(one[L]+one[R])
    # Also derive the interaction directly from the four integer sums.
    direct = ss[L+1]+ss[R+1]-ss[33:]-ss[0]
    check(np.allclose(direct/max(ss[0],128),extra,rtol=0,atol=1e-12),'four-way identity')
    return tuple(v.astype('f') for v in (one,extra,gain))


def analytic(ctx,h,i):
    side = ctx[3]
    return {'linear':side[:,-2],'independent':side[:,-2]+2*side[:,-3],
            'random':np.random.default_rng(713441+48*h+i).random(448)}


def integer_ranks(r,d):
    reduction = lambda t:(t*t).sum((1,2))
    marginal = int((r*r).sum())-reduction(r-d)
    return dict(linear=-reduction(r-d[L]-d[R]),independent=marginal[L]+marginal[R])


def orders(row,scores):
    choices = row['choices']
    check(set(choices)==set(NAMES),'choice arms')
    result = {}
    for name in NAMES[:-1]:
        sealed = choices[name]['rank']
        ids = sealed['indices']
        check(len(ids)==len(set(ids))==8 and min(ids)>=0 and max(ids)<448,'rank bounds')
        if name in scores:
            estimate = scores[name]
            check(float_sig(estimate)==sealed['scores'],('scores',name,row['h'],row['i']))
            check(np.argsort(-estimate,kind='stable')[:8].tolist()==ids,('ranks',name))
        result[name] = ids
    return result


def decide(row,selected,costs,base):
    check(row['loss']==base,'base')
    choices = row['choices']
    expected = {}
    for name in NAMES:
        entry = choices[name]
        if name=='all':
            ids = list(range(448))
            check(entry['loss']==float_sig(costs) and entry['minimum']==costs.min(),'full replay')
        else:
            ids = selected[name]
            check(entry['losses']==costs[ids].tolist(),'top losses')
        best = min(ids,key=costs.__getitem__)
        first = best if name=='all' else ids[0]
        final = best if costs[best]<base else -1
        check((first,final)==(entry['first'],entry['search']),('choice',name))
        expected[name] = (first,final)
    return expected


def load_models(cache,h,doc):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(135913+h)
    # Use the recorded parameter-generation order and ordinary Torch primitives.
    layers = nn.ModuleDict()
    for key,layer in [
        ('start',nn.Sequential(nn.Linear(17,64),nn.Tanh())),
        ('fold',nn.GRU(7,64,batch_first=True)),('key',nn.Linear(64,64,bias=False)),
        ('value',nn.Linear(64,64)),('query',nn.Linear(64,64,bias=False)),
        ('cell',nn.GRUCell(64,64)),('gain',nn.Linear(64,1)),
        ('joint',nn.Sequential(nn.Linear(140,64),nn.SiLU(),nn.Linear(64,1)))]:
        layers[key] = layer
    def digest(state):
        parts = []
        for name in sorted(state):
            data = state[name].detach().numpy()
            parts.extend([raw([name,data.dtype.str,data.shape]),data.tobytes()])
        return sig(b''.join(parts))
    init = {k.replace('cell.','update.'):v.clone() for k,v in layers.state_dict().items()}
    check(digest(init)==doc['model']['raw'],'initial')
    import copy
    result = {'raw':layers.eval()}
    for f in doc['fits']:
        tag = ('rotated' if f['shuffled'] else 'live')+str(f['n'])
        prefix = cache/f"weights-{h}-{f['n']}-{int(f['shuffled'])}"
        check(json.loads(prefix.with_suffix('.json').read_bytes())==f,'fit details')
        weights = torch.load(prefix.with_suffix('.pt'),map_location='cpu',weights_only=True)
        check(digest(weights)==doc['model'][tag]==f['weights'],'weights')
        net = copy.deepcopy(layers)
        net.load_state_dict({k.replace('update.','cell.'):v for k,v in weights.items()})
        result[tag] = net.eval()
    return result


def neural(models,ctx):
    import torch
    inp,meta,_,side = [torch.from_numpy(x[None]) for x in ctx]
    values = {}
    with torch.inference_mode():
        for name,m in models.items():
            initial = m['start'](meta)
            _,h = m['fold'](inp[0],initial)
            for _ in range(2):
                score = m['query'](h)@m['key'](h).transpose(-2,-1)
                message = torch.softmax(score/8,-1)@m['value'](h)
                h = m['cell'](message[0],h[0])[None]
            single = m['gain'](h)[0,:,0]
            x,y = h[:,L],h[:,R]
            additive = single[L]+single[R]
            synergy = m['joint'](torch.cat([x+y,x*y,side],dim=-1))[0,:,0]
            values[name] = (additive+synergy).numpy()
            if name=='live1000':
                values['additive'] = additive.numpy()
    return values


def read(root,h):
    name = f'progress-{h}.xz.b64'
    data = (root/name).read_bytes()
    manifest = (root/'progress.sha256').read_text().splitlines()
    check(any(row.split()[0]==sig(data) and row.split()[1].endswith('/'+name)
              for row in manifest),'archive digest')
    lines = lzma.decompress(base64.b64decode(data.strip(),validate=True)).splitlines()
    doc,*cases = map(json.loads,lines)
    check(doc['h']==h and [(r['h'],r['i']) for r in cases]==[(h,i) for i in range(48)],'cohort')
    for f in doc['fits']:
        check(f['initial']==doc['model']['raw'] and f['history']==h,'history')
        n = f['n']
        rng = np.random.default_rng(824517+h)
        perms = [sig(rng.permutation(n).astype('<i4').tobytes()) for _ in range(10)]
        check([z['order'] for z in f['epochs']]==perms and f['steps']==n//2,'orders')
    return doc,cases


# Rebuild the byte commitment from graph syntax. Freeze the nine lookup tables.
HEAT = [raw([((code//power)%3-1)*16 for code in range(6561)]) for power in map(int,CLOCK)]
ROUND = raw([round(v/8) for v in range(-64,65)])


def physical(g,w):
    seen,ops,delayed = {},[],{}
    def put(op,*args):
        spec = (op,*args)
        if op!='write' and spec in seen:
            return seen[spec]
        seen[spec] = len(ops)
        if op=='gather':
            ops.append(b'["gather",'+raw(args[0])+b','+(ROUND if args[1]==8 else HEAT[args[1]])+b']')
        else:
            ops.append(raw(spec))
        return seen[spec]
    put('input')
    temp = [put('read',i) for i in I]
    z = put('constant',0)
    for i,(p,q,d) in enumerate(g):
        if d and p not in delayed:
            j = 8+len(delayed)
            delayed[p] = put('read',j)
            put('write',j,temp[p])
        a = put('affine',temp[i],3,64)
        b = put('affine',delayed[p] if d else temp[p],2,0)
        c = put('combine',a,put('combine',b,temp[q]))
        v = put('gather',put('combine',c,put('gather',0,i)),8)
        put('write',i,v)
        z = put('combine',z,put('affine',v,w[i],0))
    size = 8+len(delayed)
    data = b'{"initial":'+raw([0]*size)+b',"nodes":['+b','.join(ops)+b'],"out":'+raw(z)+b'}'
    return dict(hash=sig(data),bytes=len(data),nodes=len(ops),cells=size)


def deployment(row,chosen,g,pairs):
    graphs = row['graphs']
    required = {j for decisions in chosen.values() for j in decisions}|{-1}
    rivals = {'tempered'} if row['noisy'] else {'tempered','join'}
    check(set(graphs)==set(row['grades'])==set(map(str,required))|rivals,'graph keys')
    for j in required:
        check(graphs[str(j)]==(g if j<0 else pairs[j]).tolist(),'selected graph')
    words = stream(row['key'],'terminal',32,16)
    w,b = row['w'],row['b']
    answer = simulate([row['z']],w,words)[0][0]+b
    goal = list(zip(((words+1)@CLOCK).tolist(),answer.tolist()))
    check(sig(raw(goal))==row['goals'],'fresh goals')
    output = simulate(list(graphs.values()),w,words)[0]+b
    hashes = {}
    for (key,graph),predicted in zip(graphs.items(),output):
        err = abs(predicted-answer)
        expected = physical(graph,w)
        hashes[key] = expected['hash']
        expected.update(head=b,exact=int(np.count_nonzero(err[:,-1]==0)),
                        perfect=int(np.count_nonzero(err.max(1)==0)),points=int((err==0).sum()),
                        absolute=int(err.sum()),pred=sig(predicted.astype('<i2').tobytes()))
        check(row['grades'][key]==expected,('deployment',key))
    check(sig(raw([row['choices'],hashes]))==row['lock'],'lock')
    count = len(set(hashes.values()))
    check(row['audit']['programs']==count and row['audit']['steps']==512*count,'work')


def replay(row,models):
    h,i,w,noisy = (row[x] for x in ('h','i','w','noisy'))
    for k,x in device(h,i,True).items():
        check(row[k]==x,('draw',k))
    g,ids,r,d,cells,history = prefix(row['paid'],w,noisy,i%3)
    check(row['source']==g.tolist() and row['tokens']==ids.tolist(),'options')
    check(row['first']==history and row['proposal']==dict(proposals=673,frames=64*673),'prefix work')
    ctx = features(g,w,ids,r,d,cells)
    scores = analytic(ctx,h,i)
    if models:
        scores.update(neural(models,ctx))
    ranked = orders(row,scores)
    # Pair forecasts follow ranking. Continuation labels are still unavailable.
    both = combine(g,ids)
    x,y = observations(row['paid'])
    costs = cost(simulate(both,w,x)[0]-y,noisy)
    base = cost(r[None],noisy)[0]
    chosen = decide(row,ranked,costs,base)
    check(row['work']==dict(proposals=521,frames=521*64),'choice work')
    deployment(row,chosen,g,both)
    one,effect,gain = continuation(g,ids,both,w,row['more'])
    for name,a in zip(('singles','effects','gain'),(one,effect,gain)):
        check(np.array_equal(a,row[name]),name)
    check(row['branches']==dict(branches=481,frames=481*128,purchases=16),'continuation work')
    for k,v in scores.items():
        if k!='random':
            check(float(np.mean((v-gain)**2))==row['errors'][k],('mse',k))
    result = {}
    for name,integer in integer_ranks(r,d).items():
        ref = int(integer.argmax())
        check(integer[chosen[name][0]]==integer[ref],'integer objective')
        result[name] = (ref,int(ref!=chosen[name][0]),float(gain[ref]))
    return result


def practice_check(root,h,doc):
    indices = [0,99,999]
    for index in indices:
        block,k = divmod(index,20)
        data = root/f'credit-{h}-{block}.npz'
        check(sig(data.read_bytes())==doc['fits'][-1]['source']['shards'][block],'practice hash')
        a = device(h,index,False)
        g,ids,r,d,cells,history = prefix(a['paid'],a['w'],a['noisy'],index%3)
        expected = features(g,a['w'],ids,r,d,cells)
        expected += continuation(g,ids,combine(g,ids),a['w'],a['more'])
        with np.load(data,allow_pickle=False) as z:
            for j,item in enumerate(expected):
                check(np.array_equal(z[f'arr_{j}'][k],item),('practice item',h,index,j))


def verify(root,cache=None):
    rows,exact,docs = [],[],[]
    for h in range(4):
        doc,cases = read(root,h)
        docs.append(doc)
        if cache:
            practice_check(cache,h,doc)
            models = load_models(cache,h,doc)
        else:
            models = None
        for r in cases:
            try:
                exact.append(replay(r,models))
            except Exception as e:
                raise ValueError((h,r['i'],str(e))) from e
            rows.append(r)
        print('History',h,'replayed',file=sys.stderr)
    return docs,rows,exact


def near(a,b,name):
    check(np.allclose(a,b,rtol=1e-12,atol=1e-12),name)


def group(rows,reported):
    """Validate each diagnostic separately, including denominator and zero-gain choices."""
    check(set(reported)==set(NAMES)|{'upper','-1','tempered'}|
          ({'join'} if any(not x['noisy'] for x in rows) else set()),'summary keys')
    estimates = {}
    cap = np.mean([max(x['gain']) for x in rows])
    near(cap,reported['upper'],'unconditional optimum')
    for label in ('-1','join','tempered'):
        found = [x['grades'][label] for x in rows if label in x['grades']]
        if found:
            summary = reported[label]
            check(len(found)==summary['n'],'competitor count')
            for metric,field in [('exact','terminal'),('perfect','full')]:
                near(np.mean([x[metric] for x in found])/32,summary[field],'competitor grade')
    for name in NAMES:
        record = reported[name]
        estimates[name] = {}
        for mode in ('first','search'):
            columns = defaultdict(list)
            for r in rows:
                idx = r['choices'][name][mode]
                score = r['grades'][str(idx)]
                columns['gain'].append(0 if idx<0 else r['gain'][idx])
                columns['stopped'].append(idx<0)
                columns['terminal'].append(score['exact']/32)
                columns['full'].append(score['perfect']/32)
                columns['mae'].append(score['absolute']/512)
            result = {k:sum(v)/len(v) for k,v in columns.items()}
            result.update(positive=sum(y>0 for y in columns['gain']),
                          negative=sum(y<0 for y in columns['gain']))
            check(set(record[mode])==set(result),'fields')
            for k,v in result.items():
                near(v,record[mode][k],(name,mode,k))
            estimates[name][mode] = result
        if name not in ('random','all'):
            mse = np.mean([r['errors'][name] for r in rows])
            near(mse,record['mse'],'mse')
            estimates[name]['mse'] = float(mse)
    return estimates


def summarise(root,docs,rows,exact):
    published = json.loads((root/'progress.json').read_bytes())
    groups = []
    for h in range(4):
        groups.append(group([r for r in rows if r['h']==h],published['by_history'][h]))
    strata = dict(all=rows)
    for k,test in [('clean',lambda r:not r['noisy']),('noisy',lambda r:r['noisy']),
                   ('mix',lambda r:not any(a[2] for a in r['z'])),
                   ('lag',lambda r:any(a[2] for a in r['z']))]:
        strata[k] = list(filter(test,rows))
    panels = {}
    for kind,subset in strata.items():
        claim = published['panel'][kind]
        check(len(subset)==claim['n'],'panel size')
        panels[kind] = group(subset,claim['out'])
    deltas = {}
    check(len(published['contrasts'])==36,'contrast count')
    for name,field in product(NAMES,('first','search')):
        if name=='live1000':
            continue
        for metric in ('gain','terminal'):
            label = '/'.join((field,name,metric))
            record = published['contrasts'][label]
            d = [g['live1000'][field][metric]-g[name][field][metric] for g in groups]
            near(d,record['paired'],label)
            avg = sum(d)/4
            near(avg,record['mean'],label)
            if metric=='terminal':
                radius = math.sqrt(math.log(1440)/2) if any(d) else 1-1440**(-.25)
                near([avg,max(-1,avg-radius),min(1,avg+radius)],record['simultaneous95'],'interval')
            elif field=='first' and name in ('live100','additive','rotated1000','linear','all'):
                deltas[name] = [round(v,7) for v in d]
    charge = published['cost']
    for key,actual in {
        'tapes':192*24,'proposal_frames':673*64*192,'proposals':673*192,
        'selection_frames':521*64*192,'utility_frames':481*128*192,
        'init_frames':sum(r['first']['meter']['frames'] for r in rows),
        'programs':sum(r['audit']['programs'] for r in rows),
        'steps':sum(f['steps'] for doc in docs for f in doc['fits']),
        'score_steps':sum(r['audit']['steps'] for r in rows),
        'practice_episodes':4000,'practice_purchases':96000,
        'tempered_fallback':sum(r['competitors']['tempered']['fallback'] for r in rows),
        'tempered_frames':sum(r['competitors']['tempered']['frames'] for r in rows)}.items():
        check(charge[key]==actual,('counter',key))
    peak = [max(0.,max(r['gain'])) for r in rows]
    conditional = []
    for r in rows:
        s = np.asarray(r['singles'])
        conditional.append((np.maximum(s[L],s[R])<=0)&(np.asarray(r['gain'])>0))
    report = {}
    for name in NAMES:
        first = panels['all'][name]['first']
        search = panels['all'][name]['search']
        top,prior,selected = [],0,0
        for r,rescue in zip(rows,conditional):
            c = r['choices'][name]
            prior += int(c['search']==-1 and r['source']!=OLD)
            selected += int(rescue[c['first']])
            ids = range(448) if name=='all' else c['rank']['indices']
            top.append(max(0.,max(r['gain'][j] for j in ids)))
        summary = dict(forced=first['gain'],search=search['gain'],
                       terminal=first['terminal'],searched_terminal=search['terminal'],
                       regret_with_stop=np.mean(peak)-first['gain'],best_available=np.mean(top))
        if 'mse' in panels['all'][name]:
            summary['prediction_mse'] = panels['all'][name]['mse']
        report[name] = dict({k:round(float(v),8) for k,v in summary.items()},
                            retained_edited_source=prior,forced_joint_rescues=selected)
    alternate = {k:dict(changed=sum(a[k][1] for a in exact),
                        mean=round(float(np.mean([a[k][2] for a in exact])),8))
                 for k in ('independent','linear')}
    return dict(cases=len(rows),histories=len(docs),pair_effects=448*len(rows),
                deployments=sum(len(x['graphs']) for x in rows),programs=charge['programs'],
                terminal_frames=charge['score_steps'],positive_opportunity=sum(y>0 for y in peak),
                mean_best_with_stop=round(float(np.mean(peak)),8),panels=len(panels),
                paired_contrasts=len(published['contrasts']),
                joint_rescue_opportunities=sum(int(s.any()) for s in conditional),
                forced_deltas_by_history=deltas,integer_tie_check=alternate,diagnostics=report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path,nargs='?',default=Path('thermal'))
    parser.add_argument('--cache',type=Path,help='local model and practice directory')
    args = parser.parse_args()
    docs,rows,exact = verify(args.root,args.cache)
    result = summarise(args.root,docs,rows,exact)
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
