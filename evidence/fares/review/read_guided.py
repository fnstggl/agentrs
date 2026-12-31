"""Reconstruct Guided evidence, exchange trajectories, risk ranking and projection."""
from collections import Counter
import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np
import torch
if __package__:
    from .read_guidance import public,infer
    from .read_world import HERE,FIRST,archive,clean,require,sha
    from .read_pool import native,outputs,simple,unpack,project
else:
    from read_guidance import public,infer
    from read_world import HERE,FIRST,archive,clean,require,sha
    from read_pool import native,outputs,simple,unpack,project


SETTINGS=('guide','disabled','shuffle','zero','hundred','thousand','local','alone','wider')
EXTRA={'guide':'rank','disabled':'rerank','alone':'peak-guide'}


def controls(tag):
    n={'zero':0,'hundred':100,'thousand':1000}.get(tag,10000)
    return [n,tag=='shuffle',0 if tag=='local' else 2,tag!='disabled',tag=='alone',tag=='wider']


def dot(bank,weights):
    # Sum complete 6 by 6 block interactions and undo double counting.
    value=np.zeros(len(bank),'i8')
    for g in range(4):
        group=(bank[:,2:]==g).astype('i8')
        value+=((group@weights)*group).sum(1)
    require(np.all(value%2==0))
    return value//2


def exchange(x,y,hints,chains,end,alone,seed):
    a=np.ascontiguousarray(x,'u1')
    b=np.ascontiguousarray(np.abs(y),'u1')
    q=np.ascontiguousarray(hints,'i4')
    require(0<len(a)<=32 and a.shape==(len(a),8)and b.shape==(len(a),)and a.max()<96 and b.max()<=8)
    require(q.shape==(24,24)and np.max(np.abs(q))<=4096 and np.array_equal(q,q.T))
    require(1<=chains<=80 and 1<=end<=3072)
    lib=native().verify_guided
    lib.argtypes=[ct.c_int]*5+[ct.c_void_p]*6
    lib.restype=None
    assignment=np.empty((chains*2,24),'u1')
    top=np.empty(chains*2,'i4')
    meter=np.zeros(4,'u8')
    lib(len(a),chains,end,seed,int(alone),*(j.ctypes.data for j in (a,b,q,assignment,top,meter)))
    bank=np.zeros((len(top),26),'u1')
    bank[:,0]=np.repeat([2,3],chains)
    for i,u in enumerate(assignment.tolist()):
        remap={}
        bank[i,2:]=[remap.setdefault(t,len(remap))for t in u]
        require(len(remap)==4 and all(u.count(t)==6 for t in remap))
    price=outputs(bank,x)
    err=(price!=b).sum(1)
    score=dot(bank,q)
    if not alone:score+=8192*(len(x)-err)
    require(top.tolist()==score.tolist()and meter[0]==2*chains*end)
    return bank,err,meter.tolist()


def candidates(tag,x,y,q,info,basic,stats):
    n,mix,passes,use,alone,wide=controls(tag)
    require((info['examples'],info['shuffled'],info['passes'])==(n,mix,passes))
    bank,err,choice=basic
    stop=100*int(err[choice])<=16*len(x)
    raw=choice
    count,end,seed=(80,3072,74019) if wide else (48,1536,74018)
    meter=[0]*4
    rank=err.astype('f8')
    if not stop:
        imp=q if use else np.zeros_like(q)
        other,r,meter=exchange(x,y,imp,count,end,alone,seed)
        guidance=dot(other,q)+np.where(other[:,0]==3,info['timing'],-info['timing'])
        raw=24+int(np.argmax(guidance))
        rank=np.concatenate((rank,r+(guidance.max()-guidance)/8192.))
        err=np.r_[err,r]
        bank=np.vstack((bank,other))
    stats['reconstructed']+=1
    stats['simple_stop']+=int(stop)
    stats['trials']+=meter[0]
    stats['equal_pairs']+=meter[1]
    stats['accepted']+=meter[3]
    ticks=np.size(x)*(len(bank)+(0 if alone else meter[0]-meter[1]))
    w=dict(info,stop=stop,config=controls(tag),chains=count,rounds=end,seed=seed,work=meter,
           proposals=bank.tobytes().hex(),errors=err.tolist(),ticks=int(ticks),raw=raw)
    return bank,err,rank,w


def check_projection(bank,loss,w,arm):
    log=w.copy()
    winner=project(bank,loss,log)
    del log['minimum']
    require(winner==arm['s'],'program')
    require(log==arm['work'],str([k for k,v in log.items() if arm['work'].get(k)!=v]))


def check_prefix(root,prior,t,row,n,stats):
    h=t['g']-FIRST
    x,y=t['x'][:n],t['y'][:n]
    suffix='-cold' if n==32 else ''
    arms={k:row['arms'][k+suffix] for k in [*SETTINGS,*EXTRA.values(),'identity']}
    require(all(v['prefix']==sha([x,y]) for v in arms.values()))
    facts=public(x,y)
    basic=simple(x,y)
    matrices={}
    columns={}
    for tag in SETTINGS:
        examples,mix,passes=controls(tag)[:3]
        key=(mix,examples,passes)
        if key not in matrices:
            matrices[key]=infer(root,prior,h,facts,*key)
        q,info=matrices[key]
        b,e,r,w=candidates(tag,x,y,q,info,basic,stats)
        peer=arms[tag]
        require(peer['work']['proposals']==w['proposals'],'chain endpoints')
        check_projection(b,e,w,peer)
        stats['projected']+=1
        if tag in EXTRA:
            alt=arms[EXTRA[tag]]
            if tag=='alone':
                require(alt['s']==unpack(b[w['raw']]) and alt['work']==w)
            else:
                check_projection(b,r,w,alt)
                stats['projected']+=1
            stats[tag+'_new_choice']+=int(peer['s']!=alt['s'])
        if tag=='guide':
            repeat=arms['identity']
            require(dict(repeat,cost=peer['cost'])==peer)
        columns[tag]=w['proposals']
    stats['networks']+=len(matrices)
    stats['different_banks']+=int(columns['guide']!=columns['disabled'])
    stats['different_choices']+=int(arms['guide']['s']!=arms['disabled']['s'])
    stats['prefixes']+=1
    return [n,t['sha'],sha([[name,v['sha'],sha(v['work'])]for name,v in arms.items()])]


def audit(root,prior,buyer):
    t,z=(archive(root,f'{q}-{buyer}') for q in ('buy','guided'))
    stats=Counter()
    stamps=[]
    wanted={m+s for m in [*SETTINGS,*EXTRA.values(),'identity'] for s in ('','-cold')}
    for tape,row in zip(t,z,strict=True):
        require(row['sha']==tape['sha'] and row['audit']=='guide' and set(row['arms'])==wanted)
        for n in (16,32):
            stamps.append(check_prefix(root,prior,tape,row,n,stats))
    return dict(stats=stats,digest=sha(stamps))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=HERE)
    p.add_argument('--prior',type=Path)
    p.add_argument('buyers',nargs='+')
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    prior=a.prior or a.root.parent/'work'/'.cache'/'fares'/'prior'
    print(json.dumps({b:audit(a.root,prior,b)for b in a.buyers},sort_keys=True,indent=2))
