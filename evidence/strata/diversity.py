"""Paired diagnostic at fixed optimizer work. No changes to assessment policies."""
import base64
import json
import lzma
import resource
import sys
from time import process_time
import numpy as np
import torch
from lab.graph import check
from thermal.fit import fingerprint
from work.route import canonical,commit_once,digest
from . import tutor,utility,lessons
from .acquire import ROOT,TMP
from .review import question_replay as copy

NAMES=('replay','refresh','credit')


def refresh(h):
    scratch=np.empty((9,100,48,2),dtype=np.float32)
    block,meta=tutor.read(h,0)
    checks=[]
    bill=0
    pulses=0
    for j in range(100):
        row,log,detail=copy.sample(h,j,True)
        check(np.array_equal(row,block[j]) and meta['lessons'][j]==log)
        words,anchor=detail[5:7]
        w,y=copy.initial(np.random.default_rng([741183,h,j]))
        ids,modes=copy.conditioned(w,y)
        probes=np.vstack([np.full(32,192),anchor,words])
        for b in range(9):
            rng=np.random.default_rng([339956,h,b,j])
            indices=rng.integers(len(ids),size=lessons.CLONES)
            field=copy.support()[:,ids[indices]]
            goals=rng.integers(192,size=(16,48))
            sensor=modes[indices]
            check((copy.measure(field,sensor,w)==y).all())
            a=copy.measure(field,sensor,probes)
            u=copy.measure(field,sensor,goals)
            bill+=128*(len(w)+50+16)
            pulses+=128*(32*(len(w)+50)+48*16)
            one,two=utility.outcomes(a,u,np.ones(128))
            scratch[b,j]=utility.gains(one,two)
            checks.append(copy.digest(goals,a,u))
    return scratch,dict(queries=bill,pulses=pulses,returns=copy.digest(scratch),
                        feedback=digest(canonical(checks)))


def learn(h):
    t=process_time()
    new,record=refresh(h)
    record['measure_cpu']=process_time()-t
    t=process_time()
    early,first=tutor.restore(h,100)
    models=[tutor.restore(h,100)[0][0] for _ in NAMES]
    expected=tutor.restore(h,1000)[1]
    first_block,old=tutor.read(h,0)
    check(first['blocks']==[old['state']])
    trace=[]
    for b in range(1,10):
        data,note=tutor.read(h,b)
        check(note['state']==expected['blocks'][b-1])
        items=[(first_block[:,:,:-4],first_block[:,:,-4:-2]),
               (first_block[:,:,:-4],new[b-1]),(data[:,:,:-4],data[:,:,-4:-2])]
        rng=np.random.default_rng([701499,h,b])
        for _ in range(8):
            for ids in rng.permutation(100).reshape(-1,20):
                stage=[]
                for (net,opt),(x,y) in zip(models,items,strict=True):
                    loss=net.loss(torch.from_numpy(x[ids]),torch.from_numpy(y[ids]))
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    stage.append([float(loss.detach()),float(norm)])
                check(stage[2]==expected['log'][len(trace)][0])
                trace.append(stage)
    nets=dict(early=early[0][0].eval())
    nets.update({name:m.eval() for name,(m,o) in zip(NAMES,models,strict=True)})
    hashes={k:fingerprint(net.state_dict()) for k,net in nets.items()}
    check(hashes['credit']==expected['digests'][0] and hashes['early']==first['digests'][0])
    record.update(weights=hashes,trace=trace,updates=3*len(trace),training_cpu=process_time()-t)
    return nets,record


def assessment(nets,h):
    raw=(ROOT/f'challenge-{h}.xz.b64').read_bytes().strip()
    old=json.loads(lzma.decompress(base64.b64decode(raw,validate=True)))
    results=[]
    for j,r in enumerate(old['rows']):
        sample,log,detail=copy.sample(h,1000+j,True)
        check(log==r['log'])
        x,y=sample[:,:-4],sample[:,-4:-2]
        with torch.no_grad():
            pred={k:m(torch.from_numpy(x.copy())).numpy() for k,m in nets.items()}
        picked={k:v.argmax(0) for k,v in pred.items()}
        union=sorted({int(i) for pair in picked.values() for i in pair})
        # Evaluate only the union of the already fixed offers. No access
        # to complete support during training, proposal or selection.
        goals,words,anchor=detail[3],detail[5],detail[6]
        w,a=copy.initial(np.random.default_rng([741183,h,1000+j]))
        ids,modes=copy.conditioned(w,a)
        field=copy.support()[:,ids]
        q=copy.measure(field,modes,np.vstack([np.full(32,192),anchor,words[union]]))
        u=copy.measure(field,modes,goals)
        score=utility.gains(*utility.outcomes(q,u,np.ones(len(ids))))
        row={}
        for k,choice in picked.items():
            idx=[union.index(int(i)) for i in choice]
            e=dict(pick=choice.tolist(),gain=y[choice,[0,1]].tolist(),
                   mse=((pred[k]-y)**2).mean(0).tolist(),forecast=copy.digest(pred[k]))
            if k in ('early','credit'):
                check(e==r['results'][k])
            row[k]=dict(e,full=score[idx,[0,1]].tolist())
        results.append(row)
    return results


def run(h):
    check(h in tutor.HISTORIES and __debug__)
    tutor.configure()
    p=ROOT/f'diversity-{h}.xz.b64'
    if not p.exists():
        nets,log=learn(h)
        t=process_time()
        rows=assessment(nets,h)
        log.update(h=h,rows=rows,assessment_cpu=process_time()-t,peak=resource.getrusage(0).ru_maxrss)
        commit_once(p,base64.b64encode(lzma.compress(canonical(log)))+b'\n')
    log=json.loads(lzma.decompress(base64.b64decode(p.read_bytes())))
    check(log['h']==h and len(log['rows'])==100 and log['updates']==1080)
    print(h,log['queries'],[round(log[k],2) for k in ('measure_cpu','training_cpu','assessment_cpu')],flush=True)


def summary():
    out={}
    cost={k:0 for k in ('queries','pulses','measure_cpu','training_cpu','assessment_cpu','updates')}
    for h in tutor.HISTORIES:
        raw=(ROOT/f'diversity-{h}.xz.b64').read_bytes()
        log=json.loads(lzma.decompress(base64.b64decode(raw.strip(),validate=True)))
        for k in cost:
            cost[k]+=log[k]
        check(len(log['rows'])==100 and log['h']==h)
        for k in (*NAMES,'early'):
            v=out.setdefault(k,dict())
            for m in ('gain','full','mse'):
                v.setdefault(m,[]).append(np.mean([z[k][m] for z in log['rows']],axis=0).tolist())
    return dict(cost=cost,agents=out)


if __name__=='__main__':
    if sys.argv[1]=='summary':
        print(canonical(summary()).decode())
    else:
        for i in map(int,sys.argv[1:]):
            run(i)
