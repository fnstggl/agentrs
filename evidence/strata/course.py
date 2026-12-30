"""Training record, and out-of-sample calibration using single-band lessons only."""
from collections import Counter
from time import process_time
import base64
import json
import lzma
import sys
import numpy as np
import torch
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import lessons,tutor,utility
from .acquire import TMP,ROOT,sha

def parameters(h):
    nets,hashes={},{}
    for n,names in [(0,['zero']),(100,['early']),(1000,list(tutor.ARMS))]:
        models,meta=tutor.restore(h,n)
        for name,(m,o),sig in zip(names,models,meta['digests']):
            nets[name]=m.eval()
            hashes[name]=sig
    return nets,hashes


def archive(h):
    blocks=[tutor.read(h,b)[1] for b in range(10)]
    logs=[tutor.restore(h,n)[1] for n in tutor.SIZES]
    check(logs[0]['digests']==logs[1]['initial'])
    check(logs[0]['blocks']+logs[1]['blocks']==[d['state'] for d in blocks])
    raw=canonical([blocks,logs])
    commit_once(ROOT/f'lessons-{h}.xz.b64',base64.b64encode(lzma.compress(raw))+b'\n')


def read(h):
    raw=(ROOT/f'lessons-{h}.xz.b64').read_bytes()
    blocks,logs=json.loads(lzma.decompress(base64.b64decode(raw.strip(),validate=True)))
    check(all(d['h']==h for d in blocks+logs))
    check([r['b'] for r in blocks]==list(range(10)) and [z['stop'] for z in logs]==[100,1000])
    check(logs[0]['digests']==logs[1]['initial'])
    check(logs[0]['blocks']+logs[1]['blocks']==[d['state'] for d in blocks])
    return blocks,logs


def validate(h):
    torch.set_num_threads(1)
    nets,hashes=parameters(h)
    start=process_time()
    rows=[]
    for i in range(1000,1100):
        x,y,z,log=lessons.lesson(h,i)
        # Fields of the first and second moments of posterior quality
        # are in the same order for immediate and joint questions.
        j=utility.TEXT
        simple=np.stack([x[:,k+6]-x[:,k+13] for k in (j,j+14)],1)
        scores=dict(plan=simple,entropy=np.stack([x[:,j]]*2,1))
        with torch.no_grad():
            scores.update({k:m(torch.from_numpy(x)).numpy() for k,m in nets.items()})
        fixed={}
        for k,v in scores.items():
            picked=v.argmax(0)
            fixed[k]=dict(pick=picked.tolist(),gain=y[picked,[0,1]].tolist(),
                         mse=((v-y)**2).mean(0).tolist(),forecast=digest(v.tobytes()))
        rows.append(dict(log=log,results=fixed,average=y.mean(0).tolist(),
                      best=y.max(0).tolist(),targets=digest(y.tobytes())))
    return dict(weights=hashes,h=h,rows=rows,cpu=process_time()-start)


def run(h):
    check(h in tutor.HISTORIES)
    tutor.configure()
    archive(h)
    p=TMP/f'challenge-{h}.json'
    if not p.exists():
        commit_once(p,canonical(validate(h)))
    row=json.loads(p.read_bytes())
    check((row['h'],row['weights'])==(h,parameters(h)[1]))
    commit_once(ROOT/f'challenge-{h}.xz.b64',base64.b64encode(lzma.compress(canonical(row)))+b'\n')
    print(h,round(row['cpu'],3),flush=True)


def summary():
    bill=Counter()
    stats={}
    peak=0
    for h in tutor.HISTORIES:
        blocks,logs=read(h)
        for d in blocks:
            bill.update(practice=d['cpu'],practice_wall=d['wall'],questions=d['queries'],pulses=d['pulses'])
            bill.update(prior=sum(x['prior'] for x in d['lessons']),predicted=sum(x['predictions'] for x in d['lessons']))
            peak=max(peak,d['peak'])
        for d in logs:
            bill.update(train=d['cpu'],train_wall=d['wall'],updates=len(d['log'])*3)
            peak=max(peak,d['peak'])
        raw=(ROOT/f'challenge-{h}.xz.b64').read_bytes()
        test=json.loads(lzma.decompress(base64.b64decode(raw.strip(),validate=True)))
        check(test['h']==h and len(test['rows'])==100 and test['weights']['credit']==logs[-1]['digests'][0])
        bill.update(validation=test['cpu'],test_questions=sum(x['log']['queries'] for x in test['rows']),
                   test_pulses=sum(x['log']['pulses'] for x in test['rows']))
        for k in test['rows'][0]['results']:
            vals=[x['results'][k] for x in test['rows']]
            mean=lambda key: np.array([v[key] for v in vals]).mean(0).tolist()
            stats.setdefault(k,[]).append(dict(gain=mean('gain'),mse=mean('mse') if k!='entropy' else None))
        for k in ('average','best'):
            stats.setdefault(k,[]).append(dict(gain=np.mean([r[k] for r in test['rows']],0).tolist()))
    return dict(cost=bill,peak=peak,rows=stats)


if __name__=='__main__':
    if sys.argv[1]=='summary':
        print(canonical(summary()).decode())
    else:
        for h in map(int,sys.argv[1:]):
            run(h)
