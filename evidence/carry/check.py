"""Replay exported operation pairs through a new fit and check the causal arms."""
from pathlib import Path
import hashlib,json,sys
import numpy as np,torch
from run import packet,digest
import NS,CO,E,ST

def load(path):
    return json.loads(path.with_suffix('.json').read_text()),dict(np.load(path.with_suffix('.npz'),allow_pickle=False))

@torch.no_grad()
def check(src,work):
    path=Path(work)
    z,y=packet(src,'public'),packet(src,'replies')['replies']
    W,c,count,bank,nodes=NS.problems(z,y,np.arange(6))
    s=ST.Ledger(**W)
    s.columns,s.count=c,count
    # Only the worker's explicitly open toy development packet. Grade after outputs exist.
    pp=Path(src)/'toy_private.npz'
    raw=pp.read_bytes()
    assert hashlib.sha1(('blob %d\0'%len(raw)).encode()+raw).hexdigest()=='9952895e02bf2119b6d4de754d04869901000880'
    labels=dict(np.load(pp,allow_pickle=False))
    test=torch.as_tensor(labels['yq'].reshape(12,-1),dtype=torch.long)
    mask=s.outside(s.asked)
    assert np.array_equal(mask,np.repeat(labels['away'],2,axis=0))
    def loss(lp,at):
        scored=-lp.gather(-1,test[at,...,None]).squeeze(-1).clamp(min=np.log(1e-4))
        return ((scored*mask[at]).sum(1)/mask[at].sum(1)).tolist()
    records={}
    for d in ('out','repeat'):
        for p in sorted((path/d).glob('*.json')):
            k=p.stem if d=='out' else 'repeat_'+p.stem
            records[k]=load(p.with_suffix(''))
    hot,H=records['warm32']
    assert len(set(r['root'] for r,v in records.values()))==1
    recap={'root':hot['root'],'runs':{},'grade':{},'scores_checked':0}
    def same(a,b):
        t,x=records[a]
        u,y=records[b]
        assert t['events']==u['events'] and t['decisions']==u['decisions']
        assert x.keys()==y.keys() and all(np.array_equal(x[k],y[k]) for k in x)
    same('warm32','repeat_warm32')
    same('cold32','repeat_erase32')
    assert [e['state'] for e in hot['events'][:2]]==[e['state'] for e in records['warm16'][0]['events']]
    crossed,C=records['cross32']
    assert hot['events'][:3]==crossed['events'][:3] and hot['decisions']==crossed['decisions']
    assert hot['events'][3]['state']!=crossed['events'][3]['state']
    assert hot['events'][1]['state']!=records['cold32'][0]['events'][1]['state']
    for name,(r,x) in records.items():
        released=np.array(r['released'])>0
        paid=np.array(r['fitted'])
        assert np.array_equal(released,paid) and all(r['closed'])
        if name!='ragged32':
            assert (released.sum(1)==r['cap']-8).all()
        else:
            assert np.array_equal(released.sum(1),np.arange(12)%4*8)
        assert np.array_equal(r['decisions'][0]['worth'][::2],r['decisions'][0]['worth'][1::2])
        recap['runs'][name]=dict(work=np.mean(r['end_work']),cpu=r['all_seconds'])
        for key,a in r['outputs'].items():
            at=torch.tensor(a['at'])
            n=int(key.removeprefix('outside').removeprefix('full'))
            t=s.only(at)
            g=torch.tensor(x[key+'_fields'])
            assert digest([g])==a['graph'] and g.shape[1]==8454
            art=CO.Composed(g[:,4:4229].reshape(-1,65,65),g[:,4229:].reshape(-1,65,65),
                            g[:,:4].long(),t.tables,t.slots)
            for size,which in [(n,'scores')]+([(32,'late')] if 'fit32' in a else []):
                rows=np.array(a['fit32']) if which=='late' else np.array([np.flatnonzero(q) for q in paid[at.numpy()]])
                assert rows.shape==(len(at),size-8) and np.array_equal(rows,np.tile(np.arange(size-8),(len(at),1)))
                b=torch.arange(len(at))[:,None]
                fit=t.fitted(t.open[b,rows],t._true[b,rows])
                lp=E.deploy(art,fit,None,None,None,donor=False)
                assert np.array_equal(lp.numpy(),x[key+'_'+which])
                recap['scores_checked']+=len(at)
                v=loss(lp,at)
                recap['grade'][name+'_'+key+'_'+which]=dict(mean=np.mean(v),each=v)
        if name!='ragged32':
            changes={}
            for kind in ['warm32','cold32','cross32','batch32','warm16','batch16']:
                f=records[kind][1]
                n=kind[-2:]
                changes[kind]=int((f['outside'+n+'_fields']!=f['full'+n+'_fields']).any(1).sum())
            recap['rerank_changes']=changes
    recap['last_lot_graph_changes']={k:int((H[k]!=C[k]).any(1).sum()) for k in H if k.endswith('fields')}
    return recap

if __name__=='__main__':
    print(json.dumps(check(*sys.argv[1:]),indent=1))
