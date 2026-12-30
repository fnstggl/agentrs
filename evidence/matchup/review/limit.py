"""Conditional information limits for the active, changed scheduling transcripts."""
import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import importlib.util
import json
import lzma
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

N = 32768
M = 32768
CAPS = ('16','32')
METHODS = ('inverse','beam','library','logit','random','start')
ALPHA = .05
BITS = np.asarray([n.bit_count() for n in range(256)],np.int16)


def require(cond,label):
    if not cond:
        raise ValueError(label)


def canonical(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def digest(x):
    return sha256(x).hexdigest()


@contextmanager
def posterior(root):
    # The public draw API builds a sibling cache. Isolate it from the records.
    with TemporaryDirectory(prefix='duo-limit-') as tmp:
        for name in ('duo_inverse.py','duo_inverse.cpp'):
            shutil.copyfile(root/name,Path(tmp)/name)
        spec = importlib.util.spec_from_file_location('local_duo',Path(tmp)/'duo_inverse.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module.draw


def read(root,h):
    path = root/f'pilot-{h}.xz.b64'
    data = path.read_bytes()
    require(any(s.split()[0]==digest(data) and Path(s.split()[1]).name==path.name
                for s in (root/'pilot.sha256').read_text().splitlines()),'archive hash')
    lines = lzma.decompress(base64.b64decode(data.strip(),validate=True)).splitlines()
    # Use membership in the changed stratum only. Discard the family name,
    # host graph, test labels, deployment grades and all other buyers.
    records = [json.loads(line) for line in lines]
    paths = [r['paths']['active'] for r in records if r['kind'] in ('same','handoff')]
    require(len(paths)==2,'changed stratum')
    return sorted(paths,key=lambda p:digest(canonical(p['paid'][:16])))


def design(questions):
    a = np.asarray(questions,dtype=np.int32)
    require(a.ndim==3 and a.shape[1]==2 and a.shape[2] in (5,10)
            and a.min()>=0 and a.max()<256,'questions')
    counts = BITS[a].sum(axis=2,dtype=np.int16)
    base = counts[:,0]-counts[:,1]
    bits = ((a[:,:,:,None]>>np.arange(8,dtype=np.int32))&1).astype(np.int16)
    arrays = []
    for delay in (0,1):
        x = bits[:,:,:bits.shape[2]-delay,:]
        y = bits[:,:,delay:,:]
        hits = x.swapaxes(2,3)@y
        arrays.append(hits[:,0]-hits[:,1])
    positive = np.asarray(arrays).transpose(0,2,3,1).reshape(128,-1)
    signed = np.vstack([positive,-positive]).astype(np.int8)
    # Even six interactions each of magnitude ten cannot turn a nominal
    # margin above 60 into a loss, or a margin below -60 into a win.
    return base.clip(-61,61).astype(np.int8),np.ascontiguousarray(signed)


def encode(graphs):
    z = np.asarray(graphs,np.int16)
    require(z.ndim==3 and z.shape[-1]==4 and z.shape[1]<=6,'graph shape')
    i,j,d,s = z.transpose(2,0,1)
    require(np.all((i>=0)&(i<8)&(j>=0)&(j<8)&(i!=j)&(d>=0)&(d<=1)&(abs(s)==1)),
            'link syntax')
    return 8*i+j+64*d+128*(s<0)


def forecast(graph,x):
    base,terms = x
    if not graph:
        return base>=0
    return base+terms[encode([graph])[0]].sum(0,dtype=np.int16)>=0


def tally(codes,x,check_labels=None):
    base,terms = x
    n,q = len(codes),len(base)
    counts = np.zeros(q,dtype=np.int32)
    batch = min(n,max(16,262144//q))
    for start in range(0,n,batch):
        part = codes[start:start+batch]
        margins = np.broadcast_to(base,(len(part),q)).copy()
        for column in part.T:
            margins += terms[column]
        yes = margins>=0
        if check_labels is not None:
            require(np.all(yes==check_labels),'inconsistent posterior graph')
        counts += yes.sum(0,dtype=np.int32)
    return counts


def derive_seed(context,label):
    return int.from_bytes(sha256(b'ordinal-limit/v1/'+context+label.encode()).digest()[:8],'little')


def posterior_sample(rows,draw,n):
    context = canonical(rows)
    codes,work = [],Counter()
    counts = None
    for offset in range(0,n,16384):
        take = min(n-offset,16384)
        graphs,info = draw(rows,size=take,seed=derive_seed(context,f'/models/{offset}'),shortcut=False)
        pair = info['direct'],info['delayed']
        require(counts in (None,pair) and info['count']==len(graphs)==take,'counts')
        require(not info['old'] and not info['flip'],'unexpected original rule')
        counts = pair
        c = encode(graphs)
        require(c.shape==(take,6),'six interactions')
        delayed = ((c&64)>0).sum(1)
        require(np.all((delayed==0)|(delayed==3)) and (delayed==0).sum()==info['kept_direct'],
                'family masks')
        a,b = (c//8)%8,c%8
        ids = np.minimum(a,b)*8+np.maximum(a,b)
        require(np.all(np.diff(np.sort(ids,axis=1),axis=1)>0),'distinct pairs')
        codes.append(c)
        for name in ('mask_ands','tested_words','popcounts','recounts','selectors'):
            work[name] += info[name]
    codes = np.concatenate(codes)
    tally(codes,design([r[:2] for r in rows]),np.array([r[2] for r in rows]))
    return codes,counts,work


def case(rows,candidates,draw,n=N,m=M):
    context = canonical(rows)
    codes,(direct,delayed),work = posterior_sample(rows,draw,n)
    rng = np.random.Generator(np.random.PCG64(derive_seed(context,'/questions')))
    questions = rng.integers(0,256,size=(m,2,10),dtype=np.uint8)
    x = design(questions)
    votes = tally(codes,x)
    minority = np.minimum(votes,n-votes)
    risk = float(minority.sum()/(m*n))
    errors = {method:float(np.where(forecast(g,x),n-votes,votes).sum()/(m*n))
              for method,g in candidates.items()}
    require(risk<=min(errors.values()),'conditional decision envelope')
    discord = float((votes.astype(np.int64)*(n-votes)).sum()*2/(n*(n-1)*m))
    require(risk<=discord+1.e-12 and discord*(n-1)/n<=2*risk+1.e-12,'pair disagreement')
    result = dict(transcript=digest(context),D=direct,H=delayed,
                  immediate_mass=160*direct/(160*direct+delayed),
                  immediate_draws=int(((codes&64)==0).all(1).sum()),
                  bayes=risk,discord=discord,errors=errors)
    work.update(model_frames=n*(m+len(rows)),deployment_frames=m*len(candidates))
    return result,work


def run(root):
    blocks = []
    work = Counter()
    digests = set()
    with posterior(root) as draw:
        for h in range(8):
            paths = read(root,h)
            for j,path in enumerate(paths):
                require(digest(canonical(path['frozen']))==path['lock'],'frozen commitment')
                record = dict(group=h,slot=j)
                for cap,item in zip(CAPS,('frozen','rebuilt')):
                    paid = path['paid'][:int(cap)]
                    pool = path[item]
                    require(pool['changed']==pool['inverse'],'protected arm')
                    graphs = {name:pool[name] for name in METHODS}
                    if cap=='32':
                        graphs['frozen_inverse'] = path['frozen']['inverse']
                    data,charged = case(paid,graphs,draw)
                    stored = path['solves'][cap]['inverse']
                    require([data['D'],data['H']]==[stored['direct'],stored['delayed']],'counts')
                    require(data['transcript'] not in digests,'duplicate conditioning data')
                    digests.add(data['transcript'])
                    work.update(charged)
                    record[cap] = data
                blocks.append(record)
    return blocks,dict(work)


# One simultaneous allocation for at most 384 two-sided comparisons.
INTERVALS = 384


def radius(sensitivity_squared,k=1):
    return math.sqrt(math.log(2*INTERVALS/ALPHA)*sensitivity_squared/(2*k))


def summarize(blocks,work,n=N,m=M):
    require(len(blocks)==16,'case count')
    scale = math.sqrt(n)
    bias = .5/scale
    bayes = 1/n+.25/m
    predictor = 1/n+1/m
    discord = 4/n+(n/(2*(n-1)))**2/m
    outer = dict(methods=METHODS,n_models=n,n_queries=m,cases=16,paired_groups=8,
                 simultaneous_alpha=ALPHA,interval_allocation=INTERVALS,work=work,
                 per_case=dict(bayes_down=radius(bayes),bayes_up=radius(bayes)+bias,
                               discord=radius(discord),conventional=radius(predictor)))
    def avg(values):
        return math.fsum(values)/len(values)
    def estimate(value,sensitivity,down=0.,up=0.,count=16):
        margin = radius(sensitivity,count)
        return [value,value-margin-down,value+margin+up]
    groups = {}
    for cap in CAPS:
        rows = [b[cap] for b in blocks]
        expected = {k:avg([r['errors'][k] for r in rows]) for k in rows[0]['errors']}
        unconstrained = avg([r['bayes'] for r in rows])
        # The empirical minimum among six candidates has downward selection
        # bias. A bounded-difference moment bound controls its expectation.
        oracle = avg([min(r['errors'][k] for k in METHODS) for r in rows])
        opt_bias = math.sqrt(math.log(len(METHODS))*predictor/2)
        risk = dict(bayes=estimate(unconstrained,bayes,up=bias),
                    mismatch=estimate(avg([r['discord'] for r in rows]),discord),
                    offers={k:estimate(v,predictor) for k,v in expected.items()},
                    best_of_six=estimate(oracle,predictor,up=opt_bias),
                    inverse_regret=estimate(expected['inverse']-unconstrained,
                                            4*bayes,down=bias))
        # The optimum over six candidates also cannot exceed any one of them.
        risk['best_of_six'][2] = min(risk['best_of_six'][2],
                                      min(risk['offers'][k][2] for k in METHODS))
        by_group = [avg([b[cap]['bayes'] for b in blocks if b['group']==h]) for h in range(8)]
        observations = np.array(by_group)
        risk['groups'] = dict(paired_marginal_means=by_group,
                              simulation_down=radius(bayes,2),simulation_up=radius(bayes,2)+bias,
                              observed_sd=float(observations.std(ddof=1)),
                              observed_min=min(by_group),observed_max=max(by_group))
        groups[cap] = risk
    v16,v32 = (groups[k]['bayes'][0] for k in CAPS)
    f32 = groups['32']['offers']['frozen_inverse'][0]
    r32 = groups['32']['offers']['inverse'][0]
    outer.update(conditional=groups,contrasts={
        'limit16_minus_limit32':estimate(v16-v32,2*bayes,down=bias,up=bias),
        'limit16_minus_inverse32':estimate(v16-r32,bayes+predictor,up=bias),
        'frozen_minus_rebuilt_given_32':estimate(f32-r32,4*predictor)})
    outer['rows'] = blocks
    return outer


def rounded(value):
    if isinstance(value,dict):
        return {k:rounded(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [rounded(v) for v in value]
    if isinstance(value,float):
        return round(value,10)
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',nargs='?',default=Path('matchup'),type=Path)
    args = parser.parse_args()
    print(json.dumps(rounded(summarize(*run(args.root))),sort_keys=True,indent=2))


if __name__=='__main__':
    main()
