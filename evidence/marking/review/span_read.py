"""Independent four-index scan and exact conditional diagnostics for marking."""
from functools import lru_cache
from pathlib import Path
import argparse
import ctypes as C
import hashlib
import json
import gzip
import math
import os
import time

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np

FIRST = 527400
LAWS = ('Keep','Invert','Rewire','Sequence','Concurrent')
CODE = ('uniform','persistent','cover')
N = math.perm(12,9)


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def sha(v):
    return hashlib.sha256(v if isinstance(v,bytes) else canonical(v)).hexdigest()


def price(n):
    return dict(actions=26*n,fields=96*n,replies=8*n,resets=n,requests=n,orders=n,values=16*n,commits=8*n)


def persistence(x,seed):
    out = x.copy()
    h,w = out.shape
    changes = np.random.default_rng(seed).random((h,w-1,12))<.4
    for j in range(1,w):
        bits = (changes[:,j-1]*(1<<np.arange(12))).sum(1)
        out[:,j] = (out[:,j-1]&~bits)|(bits&x[:,j])
    return out


def orders(g,schedule):
    raw = np.random.default_rng(g+100000).integers(4096,size=(30,8))
    if schedule=='cover':
        residue = {j*j%11 for j in range(1,11)}
        for i in range(11):
            v = 1+sum(2<<j for j in range(11) if (j-i)%11 in residue)
            raw[i] = [v,4095,v,4095,v^4095,4095,v^4095,4095]
    if schedule=='persistent':
        raw = persistence(raw,g+110000)
    return np.vstack([np.zeros(8,dtype=int),np.full(8,4095,dtype=int),raw])


def goals(g):
    x = np.random.default_rng(g+200000).integers(4096,size=(128,24))
    x[64:] = persistence(x[64:],g+210000)
    return x


def device(g,k):
    r = np.random.default_rng(g)
    flags = r.permutation(12)[:9].tolist()
    sense = int(r.integers(2))
    if k in ('Keep','Invert'):
        return ['flag',[0]],int(k=='Invert')
    if k=='Rewire':
        return ['flag',[flags[-1]]],sense
    return [k,flags],sense


def apply(x,h):
    k,flags = h
    raw = ((x[:,:,None]>>flags)&1).astype(bool)
    if k=='flag':
        return raw[:,:,0]
    a,b,c,d = [raw[:,:,i]&~raw[:,:,i+1] for i in range(0,8,2)]
    word = raw[:,:,8].copy()
    f = s = False
    for j in range(x.shape[1]):
        word[:,j] &= s if k=='Sequence' else (f & s)
        s = (s&~d[:,j]) | (c[:,j] & (f if k=='Sequence' else True))
        f = (f&~b[:,j]) | a[:,j]
    return word


def decode(code):
    code = int(code)
    return [LAWS[3+(code>>36)],[(code>>(4*j))&15 for j in range(8,-1,-1)]]


def packed(spec):
    k,flags = spec
    value = int(k=='Concurrent')
    for f in flags:
        value = value*16+f
    return value


@lru_cache(1)
def open_lib(location):
    lib = C.CDLL(str(Path(location).resolve()))
    lib.marking_scan.argtypes = [C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_void_p]
    lib.marking_scan.restype = C.c_int
    lib.marking_reach.argtypes = [C.c_uint64,C.c_uint64]
    lib.marking_reach.restype = C.c_uint64
    lib.marking_apply.argtypes = [C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_int,C.c_void_p]
    lib.marking_apply.restype = C.c_int
    lib.marking_branches.argtypes = [C.c_void_p,C.c_int,C.c_void_p,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
    lib.marking_branches.restype = C.c_int
    return lib


def exhaustive(lib,x,y,capacity=1<<20):
    n = len(x)
    check(0<capacity<=1<<20 and n in (16,32) and x.shape==y.shape==(n,8) and np.all(x[0]==0)
          and np.all(x[1]==4095) and x.min()>=0 and x.max()<4096 and
          np.isin(y,[0,1]).all(), 'history')
    sign = int(y[0,0])
    target = np.ascontiguousarray(y^sign,np.uint8)
    letters = np.ascontiguousarray(x,np.uint16)
    witnesses = np.empty(capacity,np.uint64)
    work = np.zeros(10,np.uint64)
    code = lib.marking_scan(letters.ctypes.data,target.ctypes.data,n,witnesses.ctypes.data,
                            capacity,work.ctypes.data)
    check(code==0,'native')
    counts = work[:2].tolist()
    size = sum(counts)
    check(size<=capacity,'exact count exceeded diagnostic witness buffer')
    ids = np.sort(witnesses[:size])
    flags = [i for i in range(12) if np.array_equal((x>>i)&1,target)]
    check(flags or size,'no survivors')
    check(not (flags and size),'opening ambiguity')
    if flags:
        first = ['flag',[flags[0]]]
    else:
        first = decode(ids[0])
        check(counts[1]%2==0 and min(work[2:4])==ids[0], 'span symmetry')
    return first,sign,flags,counts,ids,work[4:].tolist()


def masks(lib,ids,x):
    n,w = x.shape
    check(w in (8,24) and 0<n<=128 and ids.ndim==1 and 0<ids.size<=1<<20,'packed dimensions')
    ids = np.ascontiguousarray(ids,np.uint64)
    lines = np.ascontiguousarray(x,np.uint16)
    output = np.empty((len(ids),n),np.uint32)
    check(lib.marking_apply(ids.ctypes.data,len(ids),lines.ctypes.data,n,w,output.ctypes.data)==0,
          'prediction')
    return output


def expand(bits,width=24):
    return ((bits[...,None]>>np.arange(width))&1).astype(np.uint8)


def posterior(lib,ids,paid,goal,late):
    # All assignments have equal prior mass after the two openings here.
    check(goal.shape==(128,24) and paid.ndim==2 and paid.shape[1]==8 and
          late.shape[0]==len(ids) and late.shape[1]-len(paid) in (0,16),'branch geometry')
    truth = np.packbits(paid,axis=1,bitorder='little').ravel()
    check(np.all(late[:,:len(truth)]==truth),'compatibility')
    blocks = late[:,len(truth):].astype(np.uint8)
    if blocks.size:
        _,key,counts = np.unique(blocks.view('V16').ravel(),return_inverse=True,return_counts=True)
        order = np.argsort(key,kind='stable').astype('u4')
        sizes = counts.astype('u4')
    else:
        order = np.arange(len(ids),dtype='u4')
        sizes = np.array([len(ids)],dtype='u4')
    pred = masks(lib,ids,goal)
    votes = np.zeros((128,24),'u4')
    work = np.zeros(7,np.uint64)
    err = lib.marking_branches(pred.ctypes.data,len(ids),order.ctypes.data,sizes.ctypes.data,
                               len(sizes),votes.ctypes.data,work.ctypes.data)
    check(err==0,'branch arithmetic')
    names = ('late_vote','late_first','late_medoid','vote','first','medoid')
    report = dict(zip(names,work[:6].tolist()))
    report.update(den=3072*len(ids),branches=len(sizes),medoid_id=int(ids[work[6]]),
                  count_hash=sha(votes.astype('<u4').tobytes()),ties=int((votes*2==len(ids)).sum()))
    check(report['late_vote']<=report['vote']<=report['medoid']<=report['first']
          and report['late_vote']<=report['late_medoid']<=report['late_first']
          and report['vote']==int(np.minimum(votes,len(ids)-votes).sum()),'risk ordering')
    cert = np.zeros(3,np.uint64)
    lib.marking_sign_check.argtypes = [C.c_void_p,C.c_int,C.c_void_p,C.c_void_p]
    lib.marking_sign_check.restype = None
    lib.marking_sign_check(pred.ctypes.data,len(ids),votes.ctypes.data,cert.ctypes.data)
    report.update(zip(('max_loss','shortfall','signed_floor'),cert.tolist()))
    return report,votes*2>len(ids),expand(pred[work[6]])


def controls(flags,x):
    # Keep or Invert receives prior mass 24 times one matching signed Rewire.
    weights = np.array([25 if i==0 else 1 for i in flags])
    values = (x[None]>>np.array(flags)[:,None,None])&1
    votes = (weights[:,None,None]*values).sum(0)
    return dict(den=int(weights.sum())*3072,vote=int(np.minimum(votes,weights.sum()-votes).sum()),
                weights=weights.tolist(),ties=int((2*votes==weights.sum()).sum())),votes*2>weights.sum()


def panel(specs,x):
    return np.array([apply(x,h) for h in specs])


def shortlist(specs):
    size = min(5,len(specs))
    selected = [specs[(2*j+1)*len(specs)//(2*size)] for j in range(size)]
    proxy = np.random.default_rng(76223).integers(4096,size=(64,24))
    out = panel(selected,proxy)
    errors = np.count_nonzero(out[:,None]!=out,axis=(1,2,3))
    return selected,dict(j=int(errors.argmin()),errors=errors.tolist())


def classify(truth,bits):
    same = truth==bits
    return [int(same[:64].sum()),int(same[64:].sum()),int((~same&(bits==1)).sum()),
            int((~same&(bits==0)).sum())]


@lru_cache(maxsize=2)
def records(root,label):
    data = json.loads(gzip.decompress((root/(label+'.json.gz')).read_bytes()))
    check([(r['g'],r['k']) for r in data]==[(g,k) for g in range(FIRST,FIRST+8) for k in LAWS],
          'archive layout')
    return data


def verify_source(t,g,k,x,y):
    words,answers = x.tolist(),y.tolist()
    check(t['x']==words and t['y']==answers and t['sha']==sha([words,answers]),(g,k,'host'))
    check(t['prices']=={str(n):price(n) for n in (16,32)},'charges')
    events = [dict(commit=sha([words[:i],answers[:i],w]),reply=sha(answers[i]))
              for i,w in enumerate(words)]
    check(t['orders']==events and t['cost']['cpu']<=10 and t['cost']['kib']<=524288,'order')


def score_set(entries,x,y,goal,truth):
    results = {}
    for name,(train,test) in entries.items():
        wrong = int((train!=y).sum())
        sign = int(wrong>y.size//2)
        pred = test.astype(np.uint8)^sign
        results[name] = dict(head=sign,train_error=min(wrong,y.size-wrong),
                             tally=classify(truth,pred),test_hash=sha(test.astype('u1').tobytes()),
                             train=sha(train.astype('u1').tobytes()),pred=sha(pred.astype('u1').tobytes()))
    return results


def summarize(case,info):
    first,sign,flags,counts,ids,work = info
    numbers = np.asarray(flags,np.uint64) if flags else ids
    tail = ([0]*24 if flags else np.bincount(((ids&15)+12*(ids>>36)).astype(int),minlength=24).tolist())
    errors = (((case['x'][:,:,None]>>np.arange(12))&1)!=(case['y']^sign)[:,:,None]).sum((0,1))
    return dict(static=flags,flip=sign,counts=counts,minimum=int(numbers[0]),n=len(numbers),
                by_end=tail,columns=errors.tolist(),seal=sha(numbers.astype('<u8').tobytes()),complete=True)


def solve_case(lib,x,y,gx,gy,spec,orientation,timer):
    history = {}
    for n in (16,32):
        then = time.process_time()
        full = exhaustive(lib,x[:n],y[:n])
        first,flip,flags,counts,ids,work = full
        log = summarize(dict(x=x[:n],y=y[:n]),full)
        check(flip==orientation and np.array_equal(apply(x[:n],first)^flip,y[:n]),'first')
        if flags:
            check(spec[1][0] in flags and not len(ids),'control membership')
            exact,majority = controls(flags,gx)
            committee,proxy = shortlist([['flag',[j]] for j in flags])
            classes = len(flags)
        else:
            check(packed(spec) in ids,'prior membership')
            k = min(len(ids),5)
            committee,proxy = shortlist([decode(ids[(2*j+1)*len(ids)//(2*k)]) for j in range(k)])
            classes = counts[0]+counts[1]//2
        rng = np.random.default_rng(42103+n)
        rand = [LAWS[3+int(rng.integers(2))],rng.permutation(12)[:9].tolist()]
        cost = np.asarray(log['columns'])
        best_flag = ['flag',[int(np.minimum(cost,8*n-cost).argmin())]]
        chosen = dict(first=([first],0),vote=(committee,None),medoid=(committee,proxy['j']),
                      static=([best_flag],0),random=([rand],0),
                      start=([['flag',[0]]],0),oracle=([spec],0))
        tree = {name:(['vote']+[syntax(u) for u in a] if i is None else syntax(a[i]))
                for name,(a,i) in chosen.items()}
        log['prefix'] = sha([x[:n].tolist(),y[:n].tolist()])
        log['medoid'] = proxy
        log['ids'] = [(v[1][0] if flags else packed(v)) for v in committee]
        estimators = {}
        for name,(items,pos) in chosen.items():
            if pos is None:
                def output(words):
                    return panel(items,words).sum(0)*2>len(items)
            else:
                def output(words):
                    return apply(words,items[pos])
            estimators[name] = output(x),output(gx)
        timer['fit'].append(time.process_time()-then)
        then = time.process_time()
        if not flags:
            traces = masks(lib,ids,x)
            exact,majority,medoid_prediction = posterior(lib,ids,y[:n]^flip,gx,traces)
            best = decode(exact['medoid_id'])
            check(np.array_equal(apply(gx,best),medoid_prediction),'best survivor')
            estimators['oracle_input_medoid'] = apply(x,best),medoid_prediction
            if n==16:
                successful = ids[(traces[:,16:]==np.packbits(y[16:]^flip,axis=1,bitorder='little').ravel()).all(1)]
                keep = sha(successful.astype('<u8').tobytes())
            else:
                check(keep==log['seal'],'full conditional leaf')
        exact['test'] = classify(gy,majority.astype(int)^flip)
        grades = {}
        for q in ([16,32] if n==16 else [32]):
            pairs = {name:(t[:q],test) for name,(t,test) in estimators.items()}
            grades[str(q)] = score_set(pairs,x[:q],y[:q],gx,gy)
        history[str(n)] = dict(log=log,classes=classes,work=work,first=first,
                               tree=tree,posterior=exact,grades=grades)
        timer['diagnostic'].append(time.process_time()-then)
    return history


def syntax(h):
    mode,labels = h
    if mode=='flag':
        return labels[0]
    a,b,c,d = [['and',labels[i],['not',labels[i+1]]] for i in range(0,8,2)]
    span = ['hold',a,b]
    q = ['hold',['and',span,c],d] if mode=='Sequence' else ['and',span,['hold',c,d]]
    return ['and',q,labels[8]]


def combined(a,b):
    return dict(cpu=a['cpu']+b['cpu'],wall=a['wall']+b['wall'],kib=max(a['kib'],b['kib']))


def compare_fit(h,data,grade):
    check(data['sha']==grade['sha']==h['32']['log']['prefix'],'joined')
    check(set(grade['extras'])=={'oracle'} and
          set(grade['arms'])==set(data['arms'])|{'oracle'},'roster')
    grades = 0
    for n,s in h.items():
        log = data['logs'][n]
        for k,v in s['log'].items():
            check(v==log[k],('lock',data['g'],data['k'],n,k,v,log[k]))
        for name,tree in s['tree'].items():
            tag = name+('' if n=='16' else '-cold')
            if name=='oracle' and n=='32':
                continue
            fit = (grade['extras'] if name=='oracle' else data['arms'])[tag]
            q = s['grades'][n][name]
            check(tree==fit['tree'] and fit['head']==dict(train=q['train'],flip=q['head'],
                  errors=q['train_error']),('fit',n,name))
            check(fit['cost']['cpu']<=5 and fit['cost']['kib']<=524288,'cost')
            check(fit['cells']<=32 and fit['nodes']<=256 and fit['units']<=65536,'budget')
            scores = grade['arms'][tag]
            check(set(scores)==set(s['grades']),'deadlines')
            for deadline,expected in s['grades'].items():
                z = expected[name]
                rec = scores[deadline]
                charge = fit['cost'] if n==deadline else combined(fit['cost'],rec['readout'])
                check(rec['charge']==charge and rec['ok'] and charge['cpu']<=5 and
                      charge['kib']<=524288,'deadline')
                a,b,fp,fn = z['tally']
                check(rec['artifact']==fit['sha'] and rec['prediction']==z['pred'] and
                      rec['head']==dict(train=z['train'],flip=z['head'],errors=z['train_error'])
                      and rec['uniform']==1536-a and rec['persistent']==1536-b and
                      rec['fp']==fp and rec['fn']==fn and rec['equal']==a+b and
                      rec['q']==(a+b)/3072,('grade',tag,n,deadline))
                grades += 1
    check(len(data['arms'])==12 and grades==20,'complete')


def collision():
    g = 527405
    x = orders(g,'persistent')
    a,s = device(g,'Sequence')
    b,t = device(g,'Concurrent')
    ya,yb = apply(x,a)^s,apply(x,b)^t
    check(s==t and np.array_equal(ya[:16],yb[:16]),'same dynamic history')
    ids = b[1]
    w = [(1<<ids[0])|(1<<ids[4]),4095]+[0]*6
    seq = (apply(np.array([w]),a)^s)[0].tolist()
    con = (apply(np.array([w]),b)^s)[0].tolist()
    check(seq[1]!=con[1],'two-line witness')
    return dict(group=g,words=16,prefix=sha([x[:16].tolist(),ya[:16].tolist()]),
                assignment=ids,flip=s,order=w,sequence=seq,concurrent=con,actions=26,
                actual_first_different=int(np.flatnonzero(np.any(ya!=yb,axis=1))[0])+1)


def compact(h):
    counts = h['log']
    q = h['posterior']
    return dict(counts=counts['counts'],classes=h['classes'],static=counts['static'],
                by_end=counts['by_end'],work=h['work'],first=h['first'],
                minimum=counts['minimum'],seal=counts['seal'],prefix=counts['prefix'],
                errors={n:{k:v['tally'] for k,v in vals.items()} for n,vals in h['grades'].items()},
                posterior=q)


def summary(group):
    result = {}
    for n,q,label in (('16','16','initial'),('16','32','frozen'),('32','32','cold')):
        tags = group[0][n]['grades'][q].keys()
        outcomes = {k:sum(sum(r[n]['grades'][q][k]['tally'][:2]) for r in group) for k in tags}
        post = [r[n]['posterior'] for r in group]
        outcomes['all_vote'] = sum(sum(v['test'][:2]) for v in post)
        if q==n:
            keys = ('first','vote','medoid','late_first','late_vote','late_medoid','signed_floor')
            mean = {k:sum(1-z[k]/z['den'] for z in post)/8 for k in keys if k in post[0]}
            summary = dict(conditional=mean,classes=[v[n]['classes'] for v in group],
                           decisive=sum(v[n]['classes']==1 for v in group))
            if n=='16' and 'late_vote' in post[0]:
                summary['signed_below_expected_late_first'] = sum(z['late_first']<z['signed_floor'] for z in post)
                summary['no_sign_gain'] = sum(z['signed_floor']==z['vote'] for z in post)
                summary['upper_below_expected_late_first'] = sum(z['late_first']<z['vote'] for z in post)
        else:
            summary = {}
            del outcomes['all_vote']
            for name in ('first','medoid','vote'):
                check(all(v['16']['grades']['16'][name]['head']==v['16']['grades']['32'][name]['head']
                          for v in group),'consistent head changed')
        result[label] = dict(hits=outcomes,**summary)
    return result


def run(lib,base,archives=True):
    agenda = {}
    cases = []
    timer = dict(fit=[],diagnostic=[])
    if archives:
        held = records(base,'goals')
    for m in CODE:
        if archives:
            tapes = records(base,'tapes-'+m)
            fit = records(base,'fit-'+m)
            grade = records(base,'grade-'+m)
        groups = {k:[] for k in LAWS}
        for g in range(FIRST,FIRST+8):
            x = orders(g,m)
            gx = goals(g)
            for k in LAWS:
                task,flip = device(g,k)
                y = apply(x,task)^flip
                gy = apply(gx,task)^flip
                h = solve_case(lib,x,y,gx,gy,task,flip,timer)
                if archives:
                    i = 5*(g-FIRST)+LAWS.index(k)
                    verify_source(tapes[i],g,k,x,y)
                    check(held[i]['x']==gx.tolist() and held[i]['y']==gy.tolist(),'new targets')
                    compare_fit(h,fit[i],grade[i])
                groups[k].append(h)
                cases.append([m,g,k,compact(h['16']),compact(h['32'])])
        agenda[m] = {k:summary(v) for k,v in groups.items()}
    dynamics = [a for _,_,k,a,_ in cases if k in LAWS[-2:]]
    bounds = [z['posterior'] for z in dynamics]
    diagnostics = dict(dynamic_rows=len(dynamics),unique_prefixes=len({u['prefix'] for u in dynamics}),
                       supports_total=sum(sum(z['counts']) for z in dynamics),
                       support_max=max(sum(z['counts']) for z in dynamics),
                       branches_total=sum(z['branches'] for z in bounds),
                       shortfalls=sum(z['shortfall']>0 for z in bounds),
                       strict_late_advantage=sum(z['late_first']<z['signed_floor'] for z in bounds),
                       margin_min=min(1-2*(z['max_loss']+z['vote'])/z['den'] for z in bounds))
    return dict(membership='8 groups x 5 laws x 3 schedules',coverage=agenda,
                checked_archives=archives,archived_scores=2400 if archives else 0,
                dynamic_assignments_per_form=N,conditional_sign=diagnostics,
                current_sign_alias=[g for g in range(FIRST,FIRST+8)
                                    if device(g,'Rewire')[0][1][0]==0],
                denominator_per_law=24576,witness=collision(),
                score_order=['uniform_hits','persistent_hits','fp','fn'],
                complete_receipts=sha(cases)),cases,timer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('marking'))
    parser.add_argument('--library',default=os.environ.get('SPAN_LIB','work/.cache/marking/span_check.so'))
    parser.add_argument('--rows',type=Path,help='write all per-prefix records as compressed JSON')
    parser.add_argument('--standalone',action='store_true',help='use only the draw, skipping archive checks')
    args = parser.parse_args()
    report,details,_ = run(open_lib(args.library),args.root,not args.standalone)
    if args.rows:
        args.rows.write_bytes(gzip.compress(canonical(details),compresslevel=9,mtime=0))
    print(json.dumps(report,sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
