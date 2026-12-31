"""Train the 2 x 2 ablation and estimate cross-domain validation loss."""
import gzip
import json
import sys
import torch
from .records import CACHE,ROOT,measure,pack,commit_once,digest,canonical,require,path
from .network import counts,tests,load
from .smooth import soft
from .train import ready,run,evaluate

VARIANTS = ('exceptions','smooth','both','scramble')
LAWS = ('practice','exceptions')


def getrows(h,law):
    lock = json.loads(gzip.decompress(path(law).read_bytes()))
    rows = []
    for i in range(1064):
        item = json.loads((CACHE/law/str(h)/f'{i}.json').read_bytes())
        require((item['h'],item['i'])==(h,i),'example')
        rows.append(item['paid'])
    for j,block in enumerate([rows[:1000],rows[1000:]]):
        require(digest(canonical(block))==lock[2*h+j]['sha'],'practice lock')
    return rows


def inputs(rows,kernel):
    x,y = zip(*rows)
    a = torch.stack([kernel([w[:n] for w in x],[w[:n] for w in y],13) for n in (4,8,12,16)])
    b,c,d = tests(x,y)
    return (a[:,:1000],b[:1000],c[:1000],d[:1000]),(a[-1,1000:],b[1000:],c[1000:],d[1000:])


def prepare(h):
    out = {}
    for law in LAWS:
        rows = getrows(h,law)
        for kernel in (soft,counts):
            out[law,kernel] = inputs(rows,kernel)
    return out


def fit(h):
    directory = CACHE/'smoothed'/str(h)
    directory.mkdir(parents=True,exist_ok=True)
    todo = [name for name in VARIANTS if not (directory/(name+'.json')).exists()]
    if not todo and (directory/'cross.json').exists():
        return
    table,cost = measure(prepare,h)
    commit_once(directory/f'prep-{len(list(directory.glob("prep-*.json")))}.json',canonical(cost))
    for name in todo:
        p = directory/(name+'.json')
        law = 'practice' if name=='smooth' else 'exceptions'
        kernel = counts if name=='exceptions' else soft
        rec = run(h,'shuffle' if name=='scramble' else 'trained',*table[law,kernel])
        rec.update(variant=name,source=law,feature=kernel.__name__)
        score,fee = measure(evaluate,load(rec['theta']),table[LAWS[law=='practice'],kernel][1])
        rec.update(other=score,othercost=fee)
        commit_once(p,canonical(rec))
        print(h,name,'nats',round(rec['score']['joint'],5),'cross',round(score['joint'],5),
              'cpu',round(rec['cost']['cpu'],2),'kib',rec['cost']['kib'],flush=True)
    if not (directory/'cross.json').exists():
        old = json.loads((CACHE/'theta'/str(h)/'trained.json').read_bytes())
        other,fee = measure(evaluate,load(old['theta']),table['exceptions',counts][1])
        cross = dict(old=old['sha'],other=other,cost=fee)
        commit_once(directory/'cross.json',canonical(cross))


def collect():
    rows = []
    for h in range(8):
        folder = CACHE/'smoothed'/str(h)
        prep = [json.loads(p.read_bytes()) for p in sorted(folder.glob('prep-*.json'))]
        models = [json.loads((folder/(name+'.json')).read_bytes()) for name in VARIANTS]
        cross = json.loads((folder/'cross.json').read_bytes())
        for v,item in zip(VARIANTS,models,strict=True):
            require(item['variant']==v and item['h']==h,'membership')
            require(item['sha']==digest(canonical(item['theta'])),'changed tensors')
            require([r['order'] for r in item['work']['epochs']]==
                    [r['order'] for r in models[0]['work']['epochs']],'unmatched batches')
        rows.append(dict(h=h,prep=prep,models=models,cross=cross))
    commit_once(path('smoothed'),pack(rows))


if __name__=='__main__':
    ready()
    if len(sys.argv)==1:
        collect()
    for h in map(int,sys.argv[1:]):
        fit(h)
