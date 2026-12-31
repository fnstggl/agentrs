"""Independent finite Walsh sums and integer diagnostic scoring. Evaluator only."""
import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np

DEN=1<<30
NAMES=('Keep','Invert','Rebind','Through','Staged')
GROUPS=range(692200,692208)


def check(ok,scope):
    if not ok:
        raise ValueError(scope)


def canonical(z):
    return json.dumps(z,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def digest(z):
    return hashlib.sha256(z if isinstance(z,bytes) else canonical(z)).hexdigest()


def read(path):
    raw=gzip.decompress(path.read_bytes())
    rows=json.loads(raw)
    check(raw==canonical(rows) and [(r['g'],r['k']) for r in rows]==
          list(itertools.product(GROUPS,NAMES)),'archive order')
    return rows


def frontier(n,forward):
    # Enumerate every route from a source to the cut or the cut to a sink.
    # Then union track flags at all supersets of each minimal path.
    result=np.zeros(1<<(6*n),np.int64)
    for i in range(3):
        for choices in itertools.product((0,1),repeat=n):
            mask=0
            j=i
            for level,turn in enumerate(choices):
                mask|=1<<(6*level+2*j+turn)
                j=(j+turn)%3
            result[mask]|=1<<(j if forward else i)
    for bit in range(6*n):
        u=result.reshape(-1,2,1<<bit)
        u[:,1]|=u[:,0]
    return result


def transform(state):
    # The high half computes signed differences (bit one minus bit zero).
    fw=(state[:,None]==np.arange(8)).astype(np.int64)
    for bit in range(len(state).bit_length()-1):
        v=fw.reshape(-1,2,1<<bit,8)
        temp=v[:,0].copy()
        v[:,0]+=v[:,1]
        v[:,1]-=temp
    return fw


def exact():
    left=transform(frontier(2,True))
    right=transform(frontier(3,False))
    hit=2*((np.arange(8)[:,None]&np.arange(8))!=0).astype(np.int64)-1
    def sum_for(*indices):
        active=sum(1<<k for k in indices)
        return int(left[active&4095]@hit@right[active>>12])
    main=[sum_for(i) for i in range(30)]
    pair={p:sum_for(*p) for p in itertools.combinations(range(30),2)}
    return sum_for(),main,pair


def draw(g,k):
    r=np.random.Generator(np.random.PCG64(g))
    p=r.permutation(30)
    j=int(r.integers(1,30))
    sign=int(r.integers(2))
    if k in ('Keep','Invert'):
        return np.array([0]),int(k=='Invert')
    return (np.array([j]) if k=='Rebind' else p),sign


def future(g):
    r=np.random.Generator(np.random.PCG64(g+1000000))
    q=r.integers(1<<30,size=(256,16))
    for row,u in zip(q[128:],r.random((128,15))):
        for j,t in enumerate(u):
            if t<.4:
                row[j+1]=row[j]
    return q


def matrix(words):
    bits=(np.asarray(words)[:,:,None]>>np.arange(30))&1
    delayed=np.zeros_like(bits)
    delayed[:,1:]=bits[:,:-1]
    return 2*np.concatenate((bits,delayed),axis=2)-1


def actual(x,channels):
    level=x[:,:,channels]>0
    if len(channels)==1:
        return level[:,:,0].astype(np.uint8)
    # Direct enumeration of 3*32 minimal positive conjunctions.
    truth=np.zeros(level.shape[:2],dtype=bool)
    for start in range(3):
        for steps in itertools.product((0,1),repeat=5):
            j=start
            enabled=True
            for t,bit in enumerate(steps):
                enabled=enabled&level[:,:,6*t+2*j+bit]
                j=(j+bit)%3
            truth|=enabled
    return truth.astype(np.uint8)


def predict(x,bias,mains,terms,reset):
    # Single integer numerator for each score, >=0 includes ties.
    q=x@np.asarray(mains,dtype=np.int64)+bias
    for i,j,v in terms:
        q+=v*x[:,:,i]*x[:,:,j]
    if reset:
        q[:,0]=-1
    return (q>=0).astype(np.uint8)


def release(item,x):
    label,contents=item['spec']
    check(digest(item['raw'].encode())==item['sha'],'byte hash')
    if label==0:
        return (x[:,:,contents[0]]>0).astype(np.uint8)
    reset,b,w,terms,edit=contents
    check(label==5 and edit in ('intact','cut') and len(w)==60 and reset in (0,1),'grammar')
    return predict(x,b,w,terms if edit=='intact' else [],reset)


def score(display,inputs,output,y,gold,n):
    errors=int(np.count_nonzero(inputs[:n]!=y[:n]))
    flip=int(errors>4*n)
    hit=output^flip==gold
    return (dict(fit=flip,hits=int(hit.sum()),known=int(np.sum(output^display==gold))),
            errors,np.packbits(hit).tobytes())


def lookup(p,truth,live,diag):
    b,u,v=truth
    main=np.zeros(60,dtype=np.int64)
    main[p]=u
    terms={tuple(sorted((int(p[i]),int(p[j])))):z for (i,j),z in v.items()}
    # Stable sorting is over physical i,j before relabeling to feature positions.
    largest=sorted(terms,key=lambda pair:-abs(terms[pair]))[:24]
    selected=live['spec'][1][3]
    key_list=[(i,j) for i,j,_ in selected]
    check(len(selected)==len(set(key_list))==24 and
          all(0<=i<j<60 and type(z) is int and z!=0 for i,j,z in selected),'live term list')
    weights=[terms.get(key,0) for key in key_list]
    true_scaled=[v/DEN for v in weights]
    approximation=[z/live['work']['scale'] for _,_,z in selected]
    check(true_scaled==diag['actual'] and approximation==diag['learned'],'coefficient arrays')
    energy=sum(z*z for z in v.values())
    high=sum(terms[key]**2 for key in largest)
    retained=sum(z*z for z in weights)
    sqerr=math.fsum((a-c)**2 for a,c in zip(approximation,true_scaled))
    for key,value in [('retained',retained/DEN**2),('total',energy/DEN**2),
                      ('top_energy',high/DEN**2),('sqerr',sqerr)]:
        check(math.isclose(diag[key],value,abs_tol=1.e-15,rel_tol=1.e-13),key)
    check(diag['nonzero']==sum(t!=0 for t in weights) and
          diag['correct']==sum(u*v>0 for u,v in zip(approximation,weights)) and
          diag['overlap']==len(set(key_list)&set(largest)),'selection totals')
    refs={'main':[],'located':key_list,'best':largest,'dense':list(terms)}
    return {name:(b,main,[(i,j,terms.get((i,j),0)) for i,j in keys]) for name,keys in refs.items()}


def measure(t,fit,grade,diag,truth):
    g,k=t['g'],t['k']
    order=t['x']
    y=np.asarray(t['y'])
    check(t['sha']==digest([order,t['y']]) and all(
        (r['g'],r['k'],r['sha'])==(g,k,t['sha']) for r in (fit,grade)),'tape join')
    p,h=draw(g,k)
    if k=='Staged':
        p[:12]+=30
    words=future(g)
    x,z=matrix(order),matrix(words)
    check(np.array_equal(actual(x,p)^h,y),'paid truth')
    gold=actual(z,p)^h
    check(grade['goal']==digest(words.astype('<i4').tobytes()) and
          grade['gold']==digest(gold.tobytes()),'held truth')
    live=fit['arms']['live']
    cut=fit['arms']['cut']
    check((g,k,live['sha'])==(diag['g'],diag['k'],diag['sha']),'diagnostic join')
    check(diag['active']==(len(p)>1),'active status')
    check(set(diag['cost'])=={'cpu','kib','wall'} and
          all(math.isfinite(v) and v>=0 for v in diag['cost'].values()),'cost')
    result=dict(g=g,k=k,active=diag['active'])
    raw={}
    for name,item in [('live',live),('cut',cut)]:
        check(item['prefix']==digest([order[:16],t['y'][:16]]),'frozen prefix')
        fit_out=release(item,x)
        output=release(item,z)
        raw[name]=output
        records={}
        for n in (16,32):
            est,err,mask=score(h,fit_out,output,y,gold,n)
            row=grade['arms'][name][str(n)]
            check(row['ok'] and row['artifact']==item['sha'] and
                  row['prefix']==digest([order[:n],t['y'][:n]]) and
                  row['hits']==est['hits'] and row['head']==est['fit'] and row['mask']==mask.hex() and
                  row['feature']==digest(output.tobytes()) and
                  row['prediction']==digest((output^est['fit']).tobytes()) and
                  row['q']==est['hits']/4096,'learned held mask')
            records[str(n)]=dict(est,paid_errors_direct=err)
        result[name]=records
    result['switches']=int((raw['live']!=raw['cut']).sum())
    if len(p)==1:
        check(live['spec']==cut['spec']==[0,p.tolist()] and
              set(diag)=={'g','k','cost','active','sha'},'control')
        return result
    check(diag['display']==h and live['spec'][1][:-1]==cut['spec'][1][:-1] and
          [live['spec'][1][-1],cut['spec'][1][-1]]==['intact','cut'],'cut difference')
    result.update({k:diag[k] for k in ('nonzero','correct','retained','overlap','sqerr','display')})
    refs=lookup(p,truth,live,diag)
    check(set(diag['refs'])==set(refs),'reference coverage')
    signals={}
    for name,spec in refs.items():
        fit_out=predict(x,*spec,k=='Staged')
        output=predict(z,*spec,k=='Staged')
        scope={}
        for n in (16,32):
            est,err,mask=score(h,fit_out,output,y,gold,n)
            check(diag['refs'][name][str(n)]==est,('diagnostic counts',g,k,name,n))
            scope[str(n)]=dict(est,mask=digest(mask))
        signals[name]=scope
    result['refs']=signals
    return result


def summaries(units):
    active=[r for r in units if r['active']]
    check(len(active)==16 and len(units)==40,'law counts')
    result={}
    for k in ('Through','Staged'):
        scope=[r for r in active if r['k']==k]
        check([r['g'] for r in scope]==list(GROUPS),'paired scope')
        labels=['main','located','best','dense']
        details={k:sum(t[k] for t in scope) for k in ('correct','overlap','nonzero','switches')}
        details['picked']=8*24
        for key in ('retained','sqerr'):
            details[key+'_mean']=math.fsum(r[key] for r in scope)/8
        for n in ('16','32'):
            total={}
            for name in labels+['live','cut']:
                rows=[(t['refs'] if name in labels else t)[name][n] for t in scope]
                total[name]={field:sum(r[field] for r in rows) for field in ('hits','known')}
                total[name]['wrong_groups']=[t['g'] for row,t in zip(rows,scope) if row['fit']!=t['display']]
            details[n]=total
        result[k]=details
    return result


def decompose(r):
    v=r['live']['32']
    c=r['cut']['32']
    diff=v['known']-c['known']
    changed=r['switches']
    check((changed-diff)%2==0,'mask identity')
    return dict(g=r['g'],k=r['k'],truth=r['display'],live=r['live'],cut=r['cut'],
                direct_votes_differ=changed,known_help=(changed+diff)//2,known_harm=(changed-diff)//2,
                effect_at_truth=diff,reported_gap=v['hits']-c['hits'],
                cut_head_penalty=c['known']-c['hits'])


def report(root):
    truth=exact()
    b,s,pairs=truth
    ranks=sorted(map(abs,pairs.values()),reverse=True)
    check(all(s) and all(pairs.values()) and ranks[23]>ranks[24],'strict pair boundary')
    answer=dict(denominator=DEN,intercept=b,main=s,pairs_physical_lex=list(pairs.values()),
                magnitude24=ranks[23],magnitude25=ranks[24],absolute_top_groups=sorted(
                    Counter(ranks[:24]).items(),reverse=True),main_energy=sum(i*i for i in s)/DEN**2,
                total_pair_energy=sum(i*i for i in ranks)/DEN**2,
                highest24_energy=sum(i*i for i in ranks[:24])/DEN**2)
    exceptions=[]
    for buyer in ('uniform','design'):
        inputs=[read(root/f'{name}-{buyer}.json.gz') for name in
                ('buy','learn','grade-learn','diagnose')]
        units=[measure(*case,truth) for case in zip(*inputs)]
        answer[buyer]=dict(stats=summaries(units),observations=digest(units),
                           historical_cpu=math.fsum(v['cost']['cpu'] for v in inputs[-1]))
        for u in units:
            for n in ('16','32'):
                if u['live'][n]['fit']!=u['cut'][n]['fit']:
                    exceptions.append((buyer,u['g'],u['k'],n))
                    if n=='32':
                        answer['flip_case']=decompose(u)
    check(exceptions==[('design',692206,'Through','32')],'calibration exception')
    return answer


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('conduit'))
    print(canonical(report(p.parse_args().root)).decode())
