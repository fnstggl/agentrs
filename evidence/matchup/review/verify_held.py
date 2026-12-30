"""Deployment and comparison replay, independent of the ordinal learner and VM."""
import argparse
import base64
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
import lzma
import math
from pathlib import Path
import sys
import numpy as np

if __package__:
    from . import verify as pilot
else:
    import verify as pilot

sha,raw = pilot.sha,pilot.canonical
check,same = pilot.require,pilot.same
LINKS,CASES = pilot.L,pilot.KINDS
KINDS = ('same','handoff')
CAPS = (0,1,2,4,8,16,32)
CURVE = ('initial','n100','n1000','rolling')
FULL = CURVE+('rotate','blind','replay')
EXTRA = ('final','single','first','dense','stop','shuffle','cut','sham','restore')
RIVALS = (*pilot.NAMES,'project','compressed')
SITES = np.asarray([pilot.P.index(tuple(sorted(x[:2]))) for x in LINKS])
FLAGS = np.asarray([d for i,j,d in LINKS],dtype='f')[None,:,None]
UNIT = 512
LIMIT = 8191*UNIT


def near(x,y,msg):
    check(np.shape(x)==np.shape(y) and np.allclose(x,y,atol=2e-10,rtol=2e-10),msg)


def integer(v,bias=.5):
    a = np.asarray(v,float)
    size = 80+10*abs(a).sum()+bias
    scale = min(16384,math.floor((LIMIT-421)/size))
    check(a.shape==(84,) and scale>=1 and bias>=0,'lattice')
    return dict(base=scale,edges=np.rint(a*scale).astype(int).tolist(),bias=round(scale*float(bias)))


def weighted_bytes(g):
    """Independent weighted D01 assembler with exact two-digit carry."""
    check(set(g)=={'edges','base','bias'} and len(g['edges'])==84,'weighted shape')
    base,bias = g['base'],g['bias']
    check(all(type(t) is int for t in [*g['edges'],base,bias]) and bias>=0,'integer lattice')
    bound = 80*abs(base)+10*sum(map(abs,g['edges']))+bias
    check(bound<=LIMIT,'weighted bound')
    bits = (np.arange(256)[:,None]>>np.arange(8))&1
    direct = base*bits.sum(1)
    temporal = np.zeros((8,8),np.int64)
    for (i,j,d),v in zip(LINKS,g['edges']):
        if d:
            temporal[i,j] = v
        else:
            direct += v*bits[:,i]*bits[:,j]
    tables = np.vstack((direct,temporal@bits.T))
    state = list(divmod(bias,UNIT))
    ops,index = [],{}
    def node(*expression):
        if expression[0]=='write' or expression not in index:
            index[expression] = len(ops)
            ops.append(expression)
        return index[expression]
    def table(register,values):
        return node('gather',register,tuple(map(int,values)))
    cmd = node('input')
    hi,lo = node('read',0),node('read',1)
    prior,count = None,0
    for source,row in enumerate(tables,-1):
        if not row.any():
            continue
        count += 1
        up,down = divmod(np.r_[row,-row,0],UNIT)
        upper,lower = table(cmd,up),table(cmd,down)
        if source>=0:
            if prior is None:
                state.append(UNIT)
                prior = node('read',2)
                node('write',2,cmd)
            active = table(prior,((mask>>source)&1 for mask in range(513)))
            flag = node('compare',active,node('constant',1))
            zero = node('constant',0)
            upper,lower = node('select',flag,upper,zero),node('select',flag,lower,zero)
        hi,lo = node('combine',hi,upper),node('combine',lo,lower)
    carry,rest = divmod(np.arange(1+511*(count+1)),UNIT)
    result = node('combine',hi,table(lo,carry))
    node('write',0,result)
    node('write',1,table(lo,rest))
    radius = math.ceil(bound/UNIT)
    out = table(node('affine',result,1,radius),[0]*radius+[1]*(radius+1))
    sizes = [len(q[2]) for q in ops if q[0]=='gather']
    check(max(sizes)<=16384 and sum(sizes)+len(ops)<=65536 and len(ops)<=256,'D01 bound')
    return raw(dict(nodes=ops,out=out,initial=state))


def program(spec):
    return weighted_bytes(spec) if type(spec) is dict else pilot.compile_bytes(spec)


def arithmetic(spec,design):
    nominal,x = design
    if type(spec) is dict:
        t = spec['base']*nominal+x@np.array(spec['edges'],np.int64)+spec['bias']
    else:
        t = nominal.copy()
        for i,j,d,s in spec:
            t += s*x[:,LINKS.index((i,j,d))]
    return (t>=0).astype(np.uint8)


class Questions:
    def __init__(self,h):
        self.pairs = [*pilot.stream(h,'goals',512,10),*pilot.stream(h,'balanced-goals',512,10,True)]
        self.design = pilot.features(self.pairs)
        self.words = [pilot.encode(a,b) for a,b in self.pairs]
        check(len(set(map(tuple,self.words)))==1024,'test collision')
        self.cache = {}

    def grade(self,spec,head,answers):
        key = raw(spec)
        if key not in self.cache:
            data = program(spec)
            syntax = json.loads(data)
            values = pilot.run(data,self.words)
            check(np.array_equal(values,arithmetic(spec,self.design)),'VM / arithmetic discrepancy')
            meta = dict(bytes=len(data),nodes=len(syntax['nodes']),cells=len(syntax['initial']),
                        hash=sha(data))
            self.cache[key] = meta,values.astype(np.uint8)
        meta,values = self.cache[key]
        outputs = values^head
        right = outputs==answers
        return dict(meta,head=head,pred=sha(outputs.tobytes()),iid=int(sum(right[:512])),
                    equal=int(sum(right[512:])))


def geometry():
    # For centered independent bits, every product contributes two linear
    # basis vectors and one degree-two vector. No two sites share the latter.
    incidence = np.zeros((84,80))
    for k,(a,b,d) in enumerate(LINKS):
        for t in range(d,10):
            incidence[k,8*(t-d)+a] += 1
            incidence[k,8*t+b] += 1
    gram = incidence@incidence.T
    gram[np.diag_indices(84)] += [10-d for a,b,d in LINKS]
    return gram/8


GRAM = geometry()
X = np.linalg.cholesky(GRAM).T


@lru_cache(None)
def choices(picked,pair):
    unused = np.flatnonzero(~np.isin(SITES,SITES[list(picked)]))
    if not pair:
        return unused,None
    i,j = np.triu_indices(len(unused),1)
    valid = SITES[unused[i]]!=SITES[unused[j]]
    return unused[i[valid]],unused[j[valid]]


def verify_step(record,picked,target,pair):
    i,j = choices(tuple(sorted(picked)),pair)
    suffix = record['terms'][len(picked):]
    check(len(suffix)==(2 if pair else 1) and record['terms']==picked+suffix,'path')
    check(all(type(k) is int and 0<=k<84 for k in suffix),'index')
    valid = i==suffix[0]
    if pair:
        valid &= j==suffix[1]
    check(valid.sum()==1 and len(i)==record['options'],'admissibility')
    check(len(record['weights'])==len(record['terms']) and np.all(np.isfinite(record['weights'])),
          'path coefficients')
    check(len(record['individual'])==len(suffix) and record['loss']>=-1e-9 and
          record['gain']>=-1e-9,'path geometry')
    if target is None:
        return
    # Project onto the orthogonal complement of the previously chosen terms.
    teacher = X@np.asarray(target,float)
    basis = np.linalg.qr(X[:,picked],mode='reduced')[0]
    z = X-basis@(basis.T@X)
    corr = z.T@teacher
    cov = z.T@z
    diagonal = cov.diagonal()
    benefit = corr[i]**2/diagonal[i]
    if pair:
        beta = cov[i,j]/diagonal[i]
        benefit += (corr[j]-beta*corr[i])**2/(diagonal[j]-beta*cov[i,j])
    near(benefit[valid][0],benefit.max(),'suboptimal step')
    near(record['gain'],benefit.max(),'projection gain')
    near(record['individual'],corr[suffix]**2/diagonal[suffix],'single gains')
    all_columns = X[:,record['terms']]
    fit = np.linalg.lstsq(all_columns,teacher,rcond=None)[0]
    near(record['weights'],fit,'weights')
    near(record['loss'],np.linalg.norm(teacher-all_columns@fit)**2,'projection loss')


def sparse(step):
    z = np.zeros(84,float)
    z[step['terms']] = step['weights']
    return z


def path(story,forecasts=None,mode='rolling',bias=.5):
    pair = mode!='single'
    check(len(story)==(3 if pair else 6),'steps')
    previous = []
    for depth,record in enumerate(story):
        target = None if forecasts is None else forecasts[depth if mode=='rolling' else -1]
        verify_step(record,previous,target,pair)
        previous = record['terms']
    return integer(sparse(story[-1]),bias)


def interventions(spec,trace,keep):
    indices = np.flatnonzero(spec['edges'])
    unchanged = [] if keep else spec
    if keep or len(indices)<2:
        check(trace is None,'vacuous cut')
        return unchanged,unchanged,unchanged
    w = spec['edges']
    loss = [(w[k]/spec['base'])**2*GRAM[k,k] for k in indices]
    ordered = sorted(range(len(indices)),key=lambda j:(-loss[j],j))
    a,b = int(indices[ordered[0]]),int(indices[ordered[-1]])
    near(trace['importance'],loss,'edit effects')
    check((a,b)==(trace['target'],trace['small']),'edit targets')
    def remove(k):
        v = w.copy()
        v[k] = 0
        return dict(spec,edges=v)
    cut = remove(a)
    restored = dict(cut,edges=cut['edges'].copy())
    restored['edges'][a] = w[a]
    return cut,remove(b),restored


def shuffled(spec):
    order = np.random.default_rng(512847).permutation(8).tolist()
    result = [0]*84
    for (a,b,d),v in zip(LINKS,spec['edges']):
        i,j = order[a],order[b]
        if not d:
            i,j = sorted((i,j))
        result[LINKS.index((i,j,d))] = v
    return dict(spec,edges=result)


def model_inputs(rows,blind=False):
    nominal,x = pilot.features([p[:2] for p in rows])
    flags = nominal>=0 if blind else np.array([v for a,b,v in rows])^(1-rows[0][2])
    y = (2*flags-1).astype('f')
    return ((nominal.astype('f')+.5)*y)[None],np.asfortranarray(x.astype('f')*y[:,None])[None],FLAGS.copy()


def weights_digest(state):
    entries = []
    for key in sorted(state):
        buf = state[key].detach().numpy()
        entries += [raw([key,buf.dtype.str,buf.shape]),buf.tobytes()]
    return sha(b''.join(entries))


def load(cache,h,train):
    import torch
    from torch import nn
    from copy import deepcopy
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(781212+h)
    init = nn.ModuleDict(dict(initial=nn.Sequential(nn.Linear(1,32),nn.Tanh()),
                              send=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,12)),
                              revise=nn.GRUCell(12,32),rank=nn.Linear(32,1),
                              noise=nn.Sequential(nn.Linear(32,1),nn.Softplus()))).eval()
    same([weights_digest(init.state_dict())]*3,train[0]['initial'],'initial checkpoint')
    models = dict(initial=init)
    for f,label in zip(train,CURVE[1:],strict=True):
        key = cache/f"learn-{h}-{f['size']}.pt"
        check(sha(key.read_bytes())==f['checkpoint'],'checkpoint file')
        params = torch.load(key,map_location='cpu',weights_only=True)
        for j,((w,_),name) in enumerate(zip(params,(label,'rotate','blind'),strict=True)):
            check(weights_digest(w)==f['digests'][j],'weight digest')
            if not j or f['size']==10000:
                net = deepcopy(init)
                net.load_state_dict(w)
                models[name] = net
    return models


def forward(net,arrays):
    import torch
    with torch.inference_mode():
        start,x,desc = [torch.from_numpy(v) for v in arrays]
        n = x.size(1)
        scale0 = x.square().mean(-1).sqrt()
        scale = scale0+1
        columns = x.transpose(1,2)/scale.unsqueeze(1)
        state = net['initial'](desc).repeat_interleave(2,dim=1)[0]
        response = start
        coef = torch.zeros((1,84))
        estimates,uncertainty = [],[]
        for _ in range(3):
            var = x.square()@coef.square().unsqueeze(-1)
            inputs = torch.stack((response/scale,start/scale,(response-start)/scale,
                                  scale0,var[:,:,0],torch.full_like(start,1/math.sqrt(n))),dim=2)
            signal = net['send'](inputs)/math.sqrt(n)
            odd = columns@signal[:,:,:8]
            both = columns.square()@signal[:,:,8:]
            messages = torch.stack([torch.cat((s,both),dim=-1) for s in [odd,-odd]],dim=2)
            state = net['revise'](messages.reshape(168,12),state)
            signed = state.reshape(1,84,2,32)
            result = net['rank'](signed)
            coef = (result[:,:,0,0]-result[:,:,1,0]).tanh()
            response = start+(x@coef.unsqueeze(-1)).squeeze(-1)
            estimates.append(coef[0].numpy())
            uncertainty.append(float((.25+net['noise'](signed.mean((1,2))))[0,0]))
        return estimates,uncertainty


def checked_exports(data,rows,models):
    trace,graphs = data['trace'],data['graphs']
    n = len(rows)
    extended = n>=16
    keep = not n or all(pilot.answer([],1-rows[0][2],a,b)==y for a,b,y in rows)
    check(trace['rows']==sha(rows) and trace['keep']==keep,'observations or safeguard')
    keys = FULL if extended else CURVE
    check(set(graphs)==set(keys+(EXTRA if extended else ()))==set(data['exports']),'policy coverage')
    steps = trace['steps']
    passes = len(keys) if n else 0
    check(trace['passes']==passes,'forward count')
    expected = set(keys) if n else set()
    if extended:
        expected.update(['single','final'])
    check(set(steps)==expected,'step coverage')
    check(trace['proposals']==sum(s['options'] for trajectory in steps.values() for s in trajectory),
          'work')
    for label in keys:
        if not n:
            same(graphs[label],[],'zero queries')
            continue
        info = trace[label]
        arrays = model_inputs(rows,label=='blind')
        same(info['inputs'],[sha(a.tobytes()) for a in arrays],'signed input')
        check(len(info['noise'])==len(info['outputs'])==3 and min(info['noise'])>=.25,'head shape')
        forecasts = None
        if models:
            forecasts,noise = forward(models['rolling' if label=='replay' else label],arrays)
            same(info['outputs'],[sha(a.tobytes()) for a in forecasts],('heads',n,label))
            near(info['noise'],noise,'noise')
        chosen = path(steps[label],forecasts)
        same(graphs[label],[] if keep else chosen,('sparse export',label))
        if label=='rolling' and extended:
            extra = {key:path(steps[key],forecasts,key) for key in ('single','final')}
            extra['stop'] = integer(sparse(steps[label][0]))
            extra['shuffle'] = shuffled(chosen)
            extra['cut'],extra['sham'],extra['restore'] = interventions(chosen,trace['edit'],keep)
            if forecasts:
                extra['first'],extra['dense'] = integer(forecasts[0]),integer(forecasts[-1])
            else:
                for key in ('first','dense'):
                    validate = graphs[key]
                    if keep:
                        same(validate,[],'dense safeguard')
                    else:
                        check(len(validate['edges'])==84 and validate['base']>0 and
                              round(validate['base']/2)==validate['bias'],'dense intercept')
            for key,value in extra.items():
                same(graphs[key],[] if keep else value,('intervention',key))
    if extended:
        same(trace['rolling'],trace['replay'],'replay inference')
        same(steps['rolling'],steps['replay'],'replay path')
        check(graphs['rolling']==graphs['replay']==graphs['restore'],'restoration')
    return graphs


def check_rivals(d,rows,flip):
    graphs,rec = d['graphs'],d['records']
    check(set(graphs)==set(d['exports'])==set(RIVALS),'rival coverage')
    check(d['rows']==sha(rows),'rival prefix')
    kept = all(pilot.answer([],flip,a,b)==y for a,b,y in rows)
    check(graphs['start']==[] and bool(rec['inverse']['old'])==kept,'original model')
    simple = pilot.controls(rows,flip,rec['controls'])
    for k,v in simple.items():
        same(graphs[k],v,('control',k))
    same(graphs['inverse'],[] if kept else graphs['changed'],'inverse safeguard')
    check(all(pilot.answer(graphs['changed'],flip,a,b)==y for a,b,y in rows),'incompatible inverse')
    pred,detail = graphs['project'],rec['project']
    check(detail['spec']==sha(pred) and bool(detail['posterior']['old'])==kept,'posterior projection')
    check(detail['nonzero']==np.count_nonzero(pred['edges']),'projection sparsity')
    if 'validation_hits' in detail:
        scores = detail['validation_hits']
        check(scores[detail['chosen']]==max(scores.values()),'selection loss')
    if detail['nonzero']:
        teacher = np.array(pred['edges'],float)/pred['base']
        z = path(detail['compress'],[teacher]*3,bias=pred['bias']/pred['base'])
    else:
        z = pred
    same(graphs['compressed'],z,'compressed')
    if kept:
        same(pred,dict(base=1,bias=0,edges=[0]*84),'project safeguard')
    return graphs


def check_case(r,h,keys,questions,models):
    group,kind = h['group'],h['kind']
    same(h['rivals'],sha(r),'rival record')
    same(h['policies'],keys,'checkpoint lineage')
    graph,flip = pilot.laws(group)[kind]
    rows,polarity = pilot.transcript(None,r,graph,flip,pilot.public(group),'design',None)
    check(flip==polarity and len(rows)==32,'calibration')
    same(h['lock'],sha(h['data']['16']),'locked export')
    capnames = set(map(str,CAPS))
    check(set(h['scores'])==set(h['data'])==capnames and set(r['cap'])=={'16','32'},'budgets')
    candidates,commits = {},{}
    for n in CAPS:
        key = str(n)
        item = h['data'][key]
        plans = checked_exports(item,rows[:n],models)
        candidates[n] = plans
        commits[n] = item['exports']
        if n>=16:
            opponent = r['cap'][key]
            alts = check_rivals(opponent,rows[:n],flip)
            candidates[n] = dict(alts,**plans)
            commits[n] = dict(opponent['exports'],**commits[n])
    candidates[16] = dict(reference=graph,**candidates[16])
    candidates[32] = dict(candidates[16],**{k+'32':v for k,v in candidates[32].items()})
    labels = np.array([pilot.answer(graph,flip,a,b) for a,b in questions.pairs],np.uint8)
    same(h['goals'],sha(list(zip(questions.words,labels.tolist()))),'terminal goals')
    bills = [set(),set()]
    fits = [0,0]
    for n,arms in candidates.items():
        bucket = int(n==32)
        scores = {k:questions.grade(spec,flip if n else 0,labels) for k,spec in arms.items()}
        check({k:v for k,v in commits[n].items()}==
              {k:scores[k+('32' if bucket else '')]['hash'] for k in commits[n]},'commitment')
        same(scores,h['scores'][str(n)],('grades',group,kind,n))
        fits[bucket] += len(arms)
        bills[bucket].update(v['hash'] for v in scores.values())
    for i,bill in enumerate(h['judge']):
        total = len(bills[i])
        check((bill['programs'],bill['fits'],bill['frames'])==(total,fits[i],22528*total),'judge work')
    check(len(h['judge'])==2,'both caps')


def read(root,label,h):
    path = root/f'{label}-{h}.xz.b64'
    payload = path.read_bytes()
    manifest = (root/f'{label}.sha256').read_text().splitlines()
    check(len(manifest)==8 and manifest[h]==f'{sha(payload)}  matchup/{path.name}','archive digest')
    text = lzma.decompress(base64.b64decode(payload.strip(),validate=True))
    records = list(map(json.loads,text.splitlines()))
    check(text==b''.join(raw(x)+b'\n' for x in records),'canonical archive')
    if label=='training':
        same([(v['history'],v['size'],v['previous']) for v in records],
             [(h,100,0),(h,1000,100),(h,10000,1000)],'training boundaries')
    else:
        same([(v['group'],v['kind']) for v in records],
             [(g,k) for g in range(100+4*h,104+4*h) for k in CASES],'coverage')
    return records


def replay(root,cache=None):
    examined = []
    for h in range(8):
        training,rivals,held = [read(root,label,h) for label in ('training','rivals','held')]
        keys = [training[0]['initial']]+[t['digests'] for t in training]
        models = load(cache,h,training) if cache else None
        for i,(opp,row) in enumerate(zip(rivals,held,strict=True)):
            if i%4==0:
                q = Questions(row['group'])
            try:
                check_case(opp,row,keys,q,models)
            except Exception as e:
                raise ValueError((row['group'],row['kind'],str(e))) from e
        print('Replayed history',h,file=sys.stderr)
        examined.append((training,rivals,held))
    return examined


def interval(counts,m):
    # Eight clusters, each averaging four independent schedule groups.
    mean = sum(counts)/(8*2048)
    alpha = .05/(4*m)
    half = math.sqrt(-math.log(alpha)/4)
    if not any(counts):
        half = min(half,1-alpha**.125)
    limits = [round(100*z,5) for z in (mean,max(-1.,mean-half),min(1.,mean+half))]
    out = None
    if min(counts)!=max(counts):
        base = min(counts)
        shifted = [v-base for v in counts]
        freq = np.ones(1,np.int64)
        for _ in range(8):
            new = np.zeros(len(freq)+max(shifted),np.int64)
            for n in shifted:
                new[n:n+len(freq)] += freq
            freq = new
        check(freq.sum()==8**8,'resampling weights')
        bounds = np.searchsorted(np.cumsum(freq),np.array([.025,.975])*8**8)
        out = [round(100*(8*base+int(v))/(8*2048),5) for v in bounds]
    return [limits,out]


def accounting(records,summary):
    cost,peak = Counter(),Counter()
    learning = {k:[] for k in ('100','1000','10000')}
    for training,rivals,held in records:
        for j,t in enumerate(training):
            if j:
                same(t['initial'],training[j-1]['digests'],'training continuity')
            size = t['size']-t['previous']
            check(len(t['batches'])==len(t['steps'])==size//20,'batches')
            schedule = (16,16,32,8,16,32,4,16,2,32)
            lengths = [schedule[k%10] for k in range(t['previous']//20,t['size']//20)]
            same(lengths,[batch['n'] for batch in t['batches']],'prefixes')
            check(t['queries']==128*size and t['observed']==20*sum(n+96 for n in lengths),
                  'training cost')
            for key in ('cpu','wall','queries','observed'):
                cost['training_'+key] += t[key]
            for label,c in zip(('true','rotate','blind'),t['training'],strict=True):
                cost['fit_'+label] += c
            peak |= Counter(training=t['peak'],checkpoint=t['bytes'],parameters=t['parameters'])
            learning[str(t['size'])].append(np.mean(np.asarray(t['steps'])[:,:,0],0).tolist())
        for r,x in zip(rivals,held,strict=True):
            cost.update(choices=len(r['paid']),assignments=sum(8*(len(a)+len(b)) for a,b,y in r['paid']),
                        rival_cpu=r['cpu'],rival_wall=r['wall'],buy_cpu=r['session']['cpu'],
                        held_cpu=x['cpu'],held_wall=x['wall'])
            peak |= Counter(rivals=r['peak'],held=x['peak'],child=x['child'])
            for entry in r['cap'].values():
                logs = entry['records']
                cost.update(solve=logs['solve_cpu'],project=logs['project_cpu'],controls=logs['cpu'])
                p = logs['project']
                for k in ('teacher_votes','teacher_products','comparison_products','replacement_checks'):
                    cost['project_'+k] += p.get(k,0)
                for label,v in [('medoid',logs['inverse']),('weighted',p['posterior'])]:
                    for k in ('tested_words','design_preds','mask_ands','popcounts','recounts'):
                        cost[label+'_'+k] += v.get(k,0)
            for b in x['judge']:
                cost.update({'judge_'+key:v for key,v in b.items()})
            for entry in x['data'].values():
                t = entry['trace']
                cost.update(network=t['cpu'],forwards=t['passes'],scored=t['proposals'])
            for entry in x['scores'].values():
                for grade in entry.values():
                    peak |= Counter({k:grade[k] for k in ('nodes','cells','bytes')})
    same(learning,summary['learning'],'batch loss summary')
    same(peak,summary['peak'],'peaks')
    same(cost,summary['cost'],'accounting')
    return cost


def summarize(records,summary):
    check(summary['groups']==32 and summary['targets_per_class']==16384,'study sizes')
    same(summary['prefix'],list(map(str,CAPS)),'checkpoints')
    work = accounting(records,summary)
    tables,contrasts,curve = {},{},{}
    for kind in CASES:
        units = [x for _,_,held in records for x in held if x['kind']==kind]
        check(len(units)==32,'coverage')
        for n in ('16','32'):
            label = kind+'/'+n
            suffix = '32' if n=='32' else ''
            data = [item['data'][n]['trace'] for item in units]
            changes = sum(x['scores']['16']['rolling']['hash']!=
                          x['scores'][n]['rolling'+suffix]['hash'] for x in units)
            arms = {}
            for tag in units[0]['scores'][n]:
                stream = [x['scores'][n][tag] for x in units]
                counts = [item['iid'] for item in stream]
                arms[tag] = dict(iid=sum(counts),equal=sum(item['equal'] for item in stream),
                                 achieved=sum(v>=461 for v in counts),
                                 histories=[sum(counts[j:j+4]) for j in range(0,32,4)])
            tables[label] = dict(arms=arms,changed=changes,old=sum(d['keep'] for d in data),
                                 target=sum(d['edit'] is not None for d in data))
            def difference(a,b):
                return [u-v for u,v in zip(arms[a]['histories'],arms[b]['histories'],strict=True)]
            for tag in set(arms)-{'rolling','restore','replay','reference'}:
                contrasts[label+'/rolling-'+tag] = difference('rolling',tag)
            contrasts[label+'/sham-cut'] = difference('sham','cut')
        curve[kind] = {}
        for tag in CURVE:
            vectors = [[x['scores'][str(t)][tag+('32' if t==32 else '')]['iid']
                        for t in CAPS] for x in units]
            reaches = [next((t for t,y in zip(CAPS,vec) if y>=461),33) for vec in vectors]
            count = [sum(y>=461 for y in column) for column in zip(*vectors)]
            scores = list(map(sum,zip(*vectors)))
            curve[kind][tag] = dict(iid=scores,gain=[q-scores[0] for q in scores],first=reaches,
                                    achieved=count,censored=reaches.count(33),
                                    capped=sum(min(32,t) for t in reaches)/32)
    same(tables,summary['tables'],'all grade summaries')
    same(curve,summary['curves'],'curves')
    paired = {k:interval(v,len(contrasts)) for k,v in contrasts.items()}
    same(paired,summary['paired'],'contrasts')
    brief = {}
    for k in KINDS:
        info = tables[k+'/32']['arms']
        methods = ('start','initial','n100','n1000','rolling','rotate','blind','dense','final',
                   'single','cut','sham','inverse','project','compressed','rolling32',
                   'inverse32','project32','compressed32')
        brief[k] = {tag:info[tag]['iid'] for tag in methods}
    return dict(histories=len(records),groups=32,cases=128,deployments=work['judge_fits'],
                programs_by_batch=work['judge_programs'],integer_frames=work['judge_frames'],
                purchases=work['choices'],inferences=work['forwards'],options=work['scored'],
                all_tables=len(tables),all_curves=sum(map(len,curve.values())),
                paired_contrasts=len(paired),denominator=16384,independent_correct=brief,
                changed_safeguards={k:v['old'] for k,v in tables.items() if k.split('/')[0] in KINDS},
                receipt=sha(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',nargs='?',default=Path('matchup'),type=Path)
    parser.add_argument('--cache',type=Path)
    args = parser.parse_args()
    records = replay(args.root,args.cache)
    report = summarize(records,json.loads((args.root/'study.json').read_bytes()))
    print(json.dumps(report,sort_keys=True,indent=2))


if __name__=='__main__':
    main()
