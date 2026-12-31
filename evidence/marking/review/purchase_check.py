"""Recreate entropy and marginal-disagreement acquisitions from paid prefixes."""
from collections import Counter
import math
import os
from pathlib import Path
import numpy as np
if __package__:
    from . import span_read as scan
    from .identify_check import symbols
else:
    import span_read as scan
    from marking.review.identify_check import symbols

check,sha = scan.check,scan.sha
BITS = ((np.arange(256)[:,None]>>np.arange(8))&1)
POW = tuple(k**k for k in range(513))
METHODS = ('ent','disagree')
ARMS = ('first','vote','medoid','static','random','start')
SIZES = (8,16,32)


def preceding():
    # For each pair of start/cancellation bytes emit the old bit before
    # updating. Only the eight positions in one order can interact.
    a = np.arange(256,dtype=np.int32)
    out = np.zeros((256,256),np.uint8)
    state = np.zeros_like(out)
    for i in range(8):
        out |= state<<i
        state = np.where((a[:,None]>>i)&1,1,
                         np.where((a>>i)&1,0,state)).astype(np.uint8)
    return out


PRIOR = preceding()


def responses(ids,static,words):
    cols = (((words[:,:,None]>>np.arange(12))&1).transpose(2,0,1)@(1<<np.arange(8))).astype(np.uint8)
    if static:
        return cols[ids]
    code = ids.astype(np.int64)
    role = ((code[:,None]>>np.arange(32,-1,-4))&15)
    def test(j):
        return cols[role[:,j]]&~cols[role[:,j+1]]
    left = PRIOR[test(0),test(2)]
    right,guard = test(4),test(6)
    con = (code>>36).astype(bool)[:,None]
    joint = PRIOR[np.where(con,right,left&right),guard]
    return np.where(con,joint&left,joint)&cols[role[:,8]]


def proposals(g,i):
    rng = np.random.Generator(np.random.PCG64([428274,g,i]))
    x = rng.integers(4096,size=(128,8))
    return np.vstack((x,np.where(np.arange(8)<6,x[:32],4095),
                       np.where(np.arange(8)%2==0,x[32:64],4095)))


def histogram(pred):
    rows = pred.shape[1]
    index = pred+np.arange(rows)*256
    return np.bincount(index.ravel(),minlength=rows*256).reshape(rows,256)


def full_hist(lib,ids,words,flip):
    # Independent native recurrence from the separate support checker.
    h = np.zeros((len(words),256),np.int64)
    for k in range(0,len(ids),8192):
        sub = ids[k:k+8192]
        for j in (0,96):
            z = scan.masks(lib,sub,words[j:j+96])
            h[j:j+96] += histogram(z^(flip*255))
    return h


def scores(counts,policy):
    size = int(counts[0].sum())
    check(size>0 and (counts.sum(1)==size).all(),'partition size')
    bitcounts = counts@BITS
    means = bitcounts/size
    if policy=='ent':
        prob = counts/size
        nz = prob>0
        terms = np.zeros_like(prob)
        terms[nz] = -prob[nz]*np.log(prob[nz])
        values = terms.sum(1)
        values[values==0] = -0.0
    else:
        # The registered bit matrix is strided. Preserve its left-to-right
        # accumulation for the binary64 commitment and check exact ties separately.
        values = sum(means.T*(1-means.T))
    return values,means,bitcounts


def exact(counts,marginal,method):
    # Entropy ties can be checked using products of integer powers because
    # all menu choices share the same denominator.
    n = int(counts[0].sum())
    if method=='ent':
        quantities = [math.prod(POW[k] for k in row[row>1]) for row in counts]
    else:
        quantities = (-(marginal*(n-marginal)).sum(1)).tolist()
    best = min(quantities)
    return quantities.index(best),quantities.count(best),quantities


def cost(fee,limit=None):
    check(set(fee)=={'kib','cpu','wall'} and type(fee['kib']) is int and fee['kib']>0 and
          all(math.isfinite(v) and v>=0 for v in fee.values()),'charge')
    if limit is not None:
        check(fee['cpu']<=limit and fee['kib']<=524288,'cap')


def pool(lib,x,y):
    # Repetition leaves the noiseless conjunction unchanged. This allows
    # the independent 16/32-order native scanner to evaluate eight.
    sign = int(y[0,0])
    if int(y[1,0])!=sign:
        flags = [k for k in range(12) if np.array_equal((x>>k)&1,y^sign)]
        check(flags,'static support')
        return True,np.array(flags,np.uint64)
    q,u = (np.tile(x,(2,1)),np.tile(y,(2,1))) if len(x)==8 else (x,y)
    first,flip,flags,counts,ids,work = scan.exhaustive(lib,q,u,capacity=262144)
    check(not flags and sign==flip and len(ids)==sum(counts) and np.all(ids[1:]>ids[:-1]),
          'dynamic scan')
    return False,ids


def summary(ids,static,x,y):
    sign = int(y[0,0])
    costs = np.count_nonzero(((x[:,:,None]>>np.arange(12))&1)!=(y[:,:,None]^sign),axis=(0,1))
    by = [0]*24 if static else np.bincount(((ids>>36)*12+(ids&15)).astype(int),minlength=24).tolist()
    classes = [sum(by[:12]),sum(by[12:])]
    return dict(flip=sign,static=ids.tolist() if static else [],columns=costs.tolist(),by_end=by,
                counts=classes,n=len(ids),minimum=int(ids[0]),complete=True,seal=sha(ids.astype('<u8').tobytes()))


def membership(ids,static,truth):
    check(len(ids)>0 and scan.packed(truth) in ids,'truth absent')
    if static:
        check(len(ids)==1,'unresolved static prior')
        # Each admissible signed Rewire weighs 1/120. Keep or Invert
        # contributes an additional 24/120 at zero for the appropriate sign.
        return [0,0,len(ids),int(len(ids)+24*int(0 in ids)),120]
    con = int(np.count_nonzero(ids>>36))
    seq = len(ids)-con
    swapped = (ids&((1<<36)|15))|((ids>>16)&0xffff0)|((ids&0xffff0)<<16)
    check(np.array_equal(np.sort(swapped[seq:]),ids[seq:]),'missing exchange')
    return [seq,con,seq+con//2,len(ids),10*math.perm(12,9)]


def plan(lib,policy,g,i,ids,static,flip,words,labels,counters):
    choices = proposals(g,i)
    size = min(512,len(ids))
    sample = ids[((np.arange(size)*2+1)*len(ids))//(2*size)]
    shown = responses(sample,static,choices)^(255*flip)
    hist = histogram(shown)
    values,means,bitcounts = scores(hist,policy)
    j = int(values.argmax())
    pos,ties,v = exact(hist,bitcounts,policy)
    reflected = int(scores(hist[:,::-1].copy(),policy)[0].argmax())
    counters.update(decisions=1,partitions=len(choices),assignment_orders=size*len(choices),
        sampled=int(len(ids)>512),ties=int(ties>1),exact_other=int(pos!=j),
        not_exact_best=int(v[pos]!=v[j]),one_reply=int(not np.any(values)),
        flip_sensitive=int(reflected!=j),reflected_not_exact=int(v[reflected]!=v[pos]))
    if len(ids)>512:
        all_counts = full_hist(lib,ids,choices,flip)
        check((all_counts>=hist).all(),'sample outside posterior')
        all_scores,_,_ = scores(all_counts,policy)
        counters['max_sample_error'] = max(counters['max_sample_error'],float(np.abs(values-all_scores).max()))
        counters.update(changed_on_full=int(all_scores.argmax()!=j),
            suboptimal_on_full=int(all_scores[j]+1.e-12<all_scores.max()),
            full_loss=float(all_scores.max()-all_scores[j]))
    else:
        all_counts = hist
    selected = choices[j].tolist()
    expected = dict(prefix=sha([words,labels]),count=len(ids),complete=True,menu=sha(choices.tolist()),
                    forecast=means[j].tolist(),selected=j,order=selected,values=values.tolist(),
                    sample=sha(sample.astype('<u8').tobytes()),joint=sha(hist.astype('<i8').tobytes()))
    return expected,all_counts,reflected


def models(lib,fit,n,x,y,ids,static,counters):
    st,numbers = pool(lib,x,y)
    check(st==static and np.array_equal(numbers,ids),'fresh support')
    log = fit['logs'][str(n)]
    expected = summary(ids,static,x,y)
    prefix = sha([x.tolist(),y.tolist()])
    selected = [int(ids[(2*i+1)*len(ids)//(2*min(5,len(ids)))]) for i in range(min(5,len(ids)))]
    decode = (lambda t:['flag',[int(t)]]) if static else scan.decode
    choices = list(map(decode,selected))
    panel = np.random.default_rng(76223).integers(4096,size=(64,24))
    stars = np.array([scan.apply(panel,item) for item in choices])
    losses = [int(np.count_nonzero(stars!=topic)) for topic in stars]
    best = losses.index(min(losses))
    expected.update(prefix=prefix,ids=selected,medoid=dict(j=best,errors=losses))
    for key in ('scan','all','compare','collect'):
        cost(log[key])
        expected[key] = log[key]
    check(expected==log,'fit lock')
    rng = np.random.default_rng(42103+n)
    naive = [scan.LAWS[3+int(rng.integers(2))],rng.permutation(12)[:9].tolist()]
    mistakes = np.array(log['columns'])
    direct = int(np.minimum(mistakes,8*n-mistakes).argmin())
    subjects = dict(first=[decode(ids[0])],vote=choices,medoid=[choices[best]],start=[['flag',[0]]],
                    random=[naive],static=[['flag',[direct]]])
    for key,models in subjects.items():
        row = fit['arms'][key+('-cold' if n==32 else '')]
        code = [scan.syntax(t) for t in models]
        expected_tree = ['vote',*code] if key=='vote' else code[0]
        check(expected_tree==row['tree'],'chosen program')
        z = np.array([scan.apply(x,m) for m in models]).sum(0)*2>len(models)
        errors = int((z!=y).sum())
        check(row['head']==dict(flip=int(2*errors>y.size),errors=min(errors,y.size-errors),
              train=sha(z.astype('u1').tobytes())),'paid head')
        if key in ('first','vote','medoid'):
            check(row['head']['errors']==0 and row['head']['flip']==log['flip'],'compatible')
        cost(row['cost'],5)
        cost(row['release'])
        parts = [row['release']]
        if key in ('first','vote','medoid'):
            parts.insert(0,log['scan'])
        if key in ('vote','medoid'):
            parts.insert(1,log['collect'])
        if key=='medoid':
            parts.insert(2,log['compare'])
        subtotal = dict(cpu=sum(d['cpu'] for d in parts),wall=sum(d['wall'] for d in parts),
                        kib=max(d['kib'] for d in parts))
        check(all(row['cost'][k]>=v-1.e-12 for k,v in subtotal.items()),'minimum fit cost')
        if key in ('vote','medoid','start'):
            check(row['cost']==subtotal,'complete fit cost')
        counters['fit_decisions'] += 1
    counters['endpoints'] += 1


def unit(lib,method,t,reset,fit,counters,initial):
    g,k = t['g'],t['k']
    spec,flip = scan.device(g,k)
    forced = scan.orders(g,'uniform')[:8].tolist()
    observed_x,observed_y,partitions,path = [],[],[],[]
    static,ids = None,None
    polarity,unresolved = [],None
    check(len(t['orders'])==32 and set(fit['arms'])=={m+tag for m in ARMS for tag in ('','-cold')}
          and set(fit['logs'])=={'16','32'},'coverage')
    for i,receipt in enumerate(t['orders']):
        if i<8:
            record = dict(prefix=sha([observed_x,observed_y]),order=forced[i])
        else:
            if i==8:
                x,y = np.asarray(observed_x),np.asarray(observed_y)
                first_hash = sha([observed_x,observed_y])
                if first_hash not in initial:
                    initial[first_hash] = pool(lib,x,y)
                static,ids = initial[first_hash]
                check(0<len(ids)<=262144,'reservoir not covered')
            record,tally,reflected = plan(lib,method,g,i,ids,static,observed_y[0][0],observed_x,observed_y,counters)
            if reflected!=record['selected']:
                polarity.append([i+1,record['selected'],reflected])
            if i==8:
                record['scan'] = summary(ids,static,x,y)
                path.append(membership(ids,static,spec))
        check(receipt['plan']==record and sha(record)==receipt['commit'],('choice',method,g,k,i))
        order = record['order']
        labels = symbols(spec[0],spec[1] if spec[0]!='flag' else [0]*8+spec[1],
                         order,flip)
        check(sha(labels)==receipt['reply'],'measurement')
        observed_x.append(order)
        observed_y.append(labels)
        if i>=8:
            j = record['selected']
            code = sum(y<<h for h,y in enumerate(labels))
            forecast = responses(ids,static,np.asarray([order]))[:,0]^(255*flip)
            if i==16 and path[-1][2]>1:
                check(not static and len(ids)==2 and forecast[0]!=forecast[1],'remaining pair split')
                unresolved = dict(choices=list(map(scan.decode,ids)),ordered_response=forecast.tolist(),
                                  observed=code,order=order)
            counts = np.bincount(forecast,minlength=256)
            check(np.array_equal(counts,tally[j]),'selected complete response partition')
            ids = ids[forecast==code]
            check(len(ids)==receipt['left'] and len(ids)>0,'residual')
            partitions.append(sha(tally.astype('<i8').tobytes()))
            path.append(membership(ids,static,spec))
            counters['all_assignment_orders'] += len(forecast)*len(tally)
        if i+1 in (16,32):
            models(lib,fit,i+1,np.asarray(observed_x),np.asarray(observed_y),ids,static,counters)
    check(t['x']==observed_x and t['y']==observed_y and t['sha']==sha([observed_x,observed_y])==fit['sha'],
          'ordered tape')
    check(t['prices']=={str(n):scan.price(n) for n in (16,32)},'prices')
    cost(t['cost'],10)
    cost(reset['cost'])
    check(reset['actions']==0 and reset['sha']==t['sha'] and
          reset['seal']==sha({key:v for key,v in t.items() if key not in ('cost','g','k')}),'replay identity')
    first_unique = next((8+i for i,z in enumerate(path) if z[2]==1),None)
    return dict(flip_changes=polarity,unresolved=unresolved,ordered=[z[0]+z[1] if not static else z[2] for z in path[:9]],
                at16=path[8],at32=path[-1],first_unique=first_unique,
                partitions=sha(partitions),membership=sha(path))


def run(lib,root):
    overall,initial = {},{}
    for m in METHODS:
        tapes,again,fits = [scan.records(root,stage+'-'+m) for stage in ('tapes','check','fit')]
        counters = Counter()
        rows = {k:[] for k in scan.LAWS}
        for t,replay,f in zip(tapes,again,fits,strict=True):
            rows[t['k']].append(unit(lib,m,t,replay,f,counters,initial))
        summary = {k:[z['first_unique'] for z in v] for k,v in rows.items()}
        members = {k:rows[k] for k in scan.LAWS[-2:]}
        overall[m] = dict(counts=counters,first_unique=summary,dynamic=members,all=sha(rows),
                          paid=sha(tapes),fitted=sha(fits),replay=sha(again),
                          peak_cpu=max(t['cost']['cpu'] for t in tapes),
                          peak_kib=max(t['cost']['kib'] for t in tapes))
    return dict(membership=['Sequence','Concurrent','behaviors','prior_numerator','prior_denominator'],
                methods=overall)


if __name__=='__main__':
    library = scan.open_lib(os.environ.get('SPAN_LIB','work/.cache/marking/span_check.so'))
    print(scan.canonical(run(library,Path('marking'))).decode())
