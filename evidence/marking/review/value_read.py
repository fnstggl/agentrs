"""Rebuild one-register purchases, edit feature rows, choices and later outcomes."""
import argparse
from collections import Counter
import ctypes as C
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
for env in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np

SPAN=12*11*10*9
PER_DEVICE=dict(orders=32,actions=32*26,fields=32*96,values=32*16,commits=32*8,
                resets=32,requests=32,replies=32*8)
LIBRARY='work/.cache/marking/value_path.so'


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def canonical(z):
    return json.dumps(z,separators=(',',':'),sort_keys=True,allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def library(name):
    obj=C.CDLL(str(Path(name).resolve()))
    P,I=C.c_void_p,C.c_int
    obj.value_parents.argtypes=[P,P,P]
    obj.value_fit.argtypes=[P,P,P,I,P,P,P,P]
    obj.value_score.argtypes=[P,P,I,P,I,P,P,P]
    for f in (obj.value_parents,obj.value_fit,obj.value_score):
        f.restype=I
    return obj


def draw(h,i):
    x=np.zeros((32,8),np.uint16)
    x[1]=4095
    x[2:]=np.random.default_rng([240724,h,i]).integers(4096,size=(30,8))
    rand=np.random.default_rng([240723,h,i])
    slots=rand.permutation(12)[:7]
    site=int(rand.integers(3))
    negative=int(rand.integers(2))
    sign=int(rand.integers(2))
    on,unless,reset,except_,gate,pos,neg=[((x>>int(s))&1)!=0 for s in slots]
    active=on&~unless
    clear=reset&~except_
    factor=(pos&~neg)^bool(negative)
    if site==0:
        gate=gate&factor
    if site==1:
        active=active&factor
    if site==2:
        clear=clear|factor
    # Evaluate before changing the active bit. A simultaneous start wins.
    state=np.zeros(32,bool)
    y=np.empty((32,8),np.uint8)
    for t in range(8):
        y[:,t]=(state&gate[:,t])^sign
        state=active[:,t]|(state&~clear[:,t])
    return x,y


def front(lib,x,y,seed):
    check((x.shape,y.shape)==((16,8),(16,8)) and x.dtype==np.uint16 and
          y.dtype==np.uint8 and x.flags.c_contiguous and y.flags.c_contiguous,'front shape')
    ids=np.empty(12*SPAN,np.int32)
    size=lib.value_parents(x.ctypes.data,y.ctypes.data,ids.ctypes.data)
    check(0<size<=12*SPAN,'parent population')
    rest=min(12,max(0,size-12))
    first=ids[:min(12,size)]
    if rest:
        subsample=np.random.default_rng(seed).choice(size-12,size=rest,replace=False)
        first=np.concatenate((first,ids[12+subsample]))
    n=len(first)
    feats=np.empty((n,80),np.float32)
    edits=np.empty((n,3,3),np.int64)
    ties=np.empty((n,3),np.int32)
    last=np.empty((n,3),np.int64)
    status=lib.value_fit(x.ctypes.data,y.ctypes.data,first.ctypes.data,n,
                         feats.ctypes.data,edits.ctypes.data,ties.ctypes.data,last.ctypes.data)
    check(status==0,'feature selection')
    check(np.array_equal(ties>1,edits[:,:,0]!=last),'alternate tie')
    return first,size,feats,edits,ties,last


def score(lib,x,y,flip,first,edits):
    n=len(first)
    check(x.shape==y.shape==(16,8) and x.dtype==np.uint16 and y.dtype==np.uint8
          and edits.dtype==np.int64 and edits.shape==(n,3,3) and first.dtype==np.int32
          and first.shape==(n,) and all(z.flags.c_contiguous for z in (x,y,first,edits)),'score shape')
    loss=np.empty((n,3),np.int32)
    baseline=np.empty(n,np.int32)
    status=lib.value_score(x.ctypes.data,y.ctypes.data,int(flip),first.ctypes.data,n,
                           edits.ctypes.data,loss.ctypes.data,baseline.ctypes.data)
    check(status==0,'outcome scoring')
    return loss,baseline


def example(lib,x,y,seed):
    check(x.shape==y.shape==(32,8) and x.max()<4096 and y.max()<2
          and not np.any(x[0]) and np.all(x[1]==4095)
          and not (y[:2]^y[0,0]).any(),'openings')
    first,size,features,edits,ties,last=front(lib,x[:16],y[:16],seed)
    choices=np.column_stack(divmod(first,SPAN)).astype(np.int64)
    coverage=np.array([[size,len(first)]],np.int32)
    loss,base=score(lib,x[16:],y[16:],y[0,0],first,edits)
    alternate=edits.copy()
    alternate[:,:,0]=last
    sensitivity,_=score(lib,x[16:],y[16:],y[0,0],first,alternate)
    return dict(features=features,edits=edits,rows=choices,coverage=coverage,loss=loss),ties,base,sensitivity


def checked_cost(v):
    check(set(v)=={'cpu','wall','kib'} and v['kib']>0 and
          all(np.isfinite(q) and q>=0 for q in v.values()),'clock fields')


def validate_npz(path,arrays,receipt):
    with np.load(path,allow_pickle=False) as f:
        check(set(f.files)==set(arrays)|{'record'},'payload keys')
        check(f['record'].item()==canonical(receipt),'header')
        for k,x in arrays.items():
            v=f[k]
            check(x.dtype==v.dtype and x.shape==v.shape and x.tobytes()==v.tobytes(),
                  (path.stem,k,'payload'))


def audit_block(lib,h,b,practice,values,root):
    words,replies=map(np.stack,zip(*(draw(h,100*b+i) for i in range(100))))
    history=sha(words.tobytes()+replies.tobytes())
    checked_cost(practice['cost'])
    checked_cost(values['cost'])
    order=dict(h=h,b=b,n=100,price=PER_DEVICE,sha=history,cost=practice['cost'])
    check(practice==order,('orders',h,b))
    if root:
        validate_npz(root/'practice'/str(h)/f'{b}.npz',dict(x=words,y=replies),order)
    samples,ties,base,alternate=zip(*(example(lib,w,r,[4927,h,b,i]) for i,(w,r) in enumerate(zip(words,replies))))
    all_rows={k:np.concatenate([t[k] for t in samples]) for k in samples[0]}
    seals={k:sha(a.tobytes()) for k,a in all_rows.items()}
    levels=all_rows['coverage']
    losses=all_rows['loss']
    stay=all_rows['edits'][:,:,0]<0
    receipt=dict(h=h,b=b,history=history,cost=values['cost'],seals=seals)
    check(values==dict(receipt,sizes=levels.tolist(),outcomes=losses.sum(0).tolist(),
                        kept=stay.sum(0).tolist()),('outcomes',h,b))
    if root:
        validate_npz(root/'values'/str(h)/f'{b}.npz',all_rows,receipt)
    later_shift=np.vstack(alternate)-losses
    before=np.concatenate(base)
    same=(losses==losses[:,0:1]).all(axis=1)
    unique=(losses==losses.min(axis=1,keepdims=True)).sum(1)==1
    early=all_rows['edits'][:,:,1]
    tie=(np.concatenate(ties)>1)
    labels=replies^replies[:,:1,:1]
    counts=dict(processors=100,parents=int(levels[:,0].sum()),chosen=len(losses),
                single_parent=(levels[:,0]==1).sum(),unfilled=(levels[:,1]<24).sum(),
                blank_first=(labels[:,:16].sum((1,2))==0).sum(),
                blank_later=(labels[:,16:].sum((1,2))==0).sum(),
                all_perfect_early=(early==0).all(1).sum(),
                all_no_edit=stay.all(1).sum(),ties_among_minima=tie.sum(),
                worse_last_tie=(later_shift>0).sum(),better_last_tie=(later_shift<0).sum(),
                absolute_error_shift=np.abs(later_shift).sum(),net_error_shift=later_shift.sum(),
                same_early=(early==early[:,0:1]).all(1).sum(),same_later=same.sum(),
                unique_later=unique.sum(),parent_errors=before.sum(),best_errors=losses.min(1).sum(),
                prefix_best_errors=losses[np.arange(len(losses)),early.argmin(1)].sum(),
                early_leader_also_best=(losses[np.arange(len(losses)),early.argmin(1)]==losses.min(1)).sum(),
                zero_best=(losses.min(1)==0).sum(),harm=(losses>before[:,None]).sum(),
                helped=(losses<before[:,None]).sum(),
                tied_instances=sum(int(np.all(a['loss']==a['loss'][:,:1])) for a in samples))
    for j,tag in enumerate(('read','set','clear')):
        counts[tag+'_errors']=int(losses[:,j].sum())
        counts[tag+'_kept']=int(stay[:,j].sum())
        counts[tag+'_unique_best']=int(((losses[:,j]==losses.min(1))&unique).sum())
    tally=Counter({k:int(v) for k,v in counts.items()})
    exact=all_rows['features']*128
    check(np.array_equal(exact.astype('u1'),exact),'count features')
    return tally,[sha(x.tobytes()) for x in words],[history,seals],list(map(bytes,exact.astype('u1')))


def totals(c):
    e=int(c['chosen'])
    units={k:int(v)*c['processors'] for k,v in PER_DEVICE.items()}
    return dict(counts=dict(c),orders=units,comparisons=dict(fitted_positions=3*e,
                choices_including_unchanged=3*289*e,fresh_error_bits=3*128*e),
                mean_later={name:1-c[name+'_errors']/(128*e)
                            for name in ('parent','read','set','clear','prefix_best','best')})


def audit(lib,data,cache=None):
    def archive(key):
        with gzip.open(data/(key+'.json.gz'),'rt') as f:
            blocks=json.load(f)
        check(len(blocks)==8 and all(len(b)==11 for b in blocks),'full block layout')
        return blocks
    practice,values=map(archive,['practice','values'])
    seals=[]
    words=set()
    descriptors=set()
    budgets={}
    summary=dict(training=Counter(),validation=Counter())
    by_history=[]
    for h in range(8):
        split=[Counter(),Counter()]
        for b in range(11):
            tally,hashes,verified,keys=audit_block(lib,h,b,practice[h][b],values[h][b],cache)
            idx=int(b==10)
            split[idx].update(tally)
            summary['validation' if idx else 'training'].update(tally)
            words.update(hashes)
            descriptors.update(keys)
            seals.append(verified)
        by_history.append([[t[k] for k in ('chosen','parents','best_errors','read_errors','set_errors','clear_errors')]
                           for t in split])
    check(len(words)==8800,'duplicate schedule')
    for name,source in [('generation',practice),('labels',values)]:
        rows=[b['cost'] for block in source for b in block]
        budgets[name]=dict(cpu=sum(r['cpu'] for r in rows),wall_sum=sum(r['wall'] for r in rows),
                           peak_kib=max(r['kib'] for r in rows))
    return dict(seal=sha(canonical(seals)),distinct_schedules=len(words),
                unique_descriptors=len(descriptors),raw_compared=bool(cache),source_cost=budgets,
                by_history=by_history,
                table_columns=['chosen','parents','best_errors','read_errors','set_errors','clear_errors'],
                **{k:totals(v) for k,v in summary.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',default=os.environ.get('VALUE_PATH_LIB',LIBRARY))
    parser.add_argument('--data',type=Path,default=Path('marking'))
    parser.add_argument('--cache',type=Path,help='also compare generated NPZ arrays and record bytes')
    args=parser.parse_args()
    receipt=audit(library(args.library),args.data,args.cache)
    print(canonical(receipt).decode())


if __name__=='__main__':
    main()
