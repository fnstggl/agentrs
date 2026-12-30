"""Fixed passive tapes. No access to the grade until every arm has exported."""
from grammar import *
from induction import Search
from tables import load
from fit import fit,ALL,decide
import hashlib,sys,resource
from time import process_time_ns

schedules={'live':[8,10,12,14,16],'neighbor':[9,10,12,14,16],'pool':[16]*5,
           'reverse':[8,10,12,14,16],'late':[32]*5,'half':[8,8,16,16,16],
           'plain':[8,10,12,14,16],'random':[8,10,12,14,16],
           'no_splice':[8,10,12,14,16],'uniform':[8,10,12,14,16]}
def h(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def reconstruct():
    model,motifs,buyers,stats=fit()
    old=json.load(open('train.json'))
    assert old['editor']==json.loads(json.dumps(stats['editor']))
    assert old['buyer']==json.loads(json.dumps(stats['buyer']))
    return model,motifs,buyers,stats['ns']

def run(x,labels,seed,model,motifs,name):
    start=process_time_ns()
    if name=='raw':
        c=original(x.shape[1])
        rows=np.arange(16)
        return dict(g=export(c,embed(c,x),rows,labels[:16],x.shape[1]),ns=process_time_ns()-start)
    if name=='late_raw':
        c=original(x.shape[1])
        rows=np.arange(32)
        return dict(g=export(c,embed(c,x),rows,labels[:32],x.shape[1]),ns=process_time_ns()-start)
    s=Search(x,seed,model,name if name in ('plain','random') else 'learned',
             () if name=='no_splice' else ALL if name=='uniform' else motifs)
    timeline=[]
    for n in schedules[name]:
        idx=np.arange(16-n,16) if name=='reverse' else np.arange(n)
        pred=s.advance(idx,labels[idx])
        timeline.append(h(pred.tolist()))
    g=s.graph(idx,labels[idx])
    return dict(g=g,bill=s.cost,logs=s.logs,commits=timeline,ns=process_time_ns()-start)

def grade(g,x,y,q,t,idx):
    start=process_time_ns()
    slots=apply(g,x)
    f=head(slots,idx,y[idx])
    p=compile_graph(g,f)
    dump=p.dump()
    elapsed=process_time_ns()-start
    test=apply(g,q)
    pred=f[test]
    tab=np.bincount(test*3+t,minlength=9).reshape(3,3)
    return dict(hits=int(sum(pred==t)),bound=int(tab.max(1).sum()),confusion=tab.tolist(),
                predictions=h(pred.tolist()),program=h(dump),labels=f.tolist(),bytes=len(dump),
                ns=elapsed,fit=int(sum(f[slots[idx]]==y[idx])))

def experiment(name,seed,model,motifs):
    x,y,q,t=load(name,seed)
    outputs={}
    for a in [*schedules,'raw','late_raw']:
        outputs[a]=run(x,y[:32 if a.startswith('late') else 16],seed,model,motifs,a)
    check=run(x,y[:16],seed,model,motifs,'live')
    assert all(check[k]==outputs['live'][k] for k in ['g','commits','logs','bill'])
    for a,r in outputs.items():
        for n in ([32] if a.startswith('late') else [16,32]):
            r[str(n)]=grade(r['g'],x,y,q,t,np.arange(n))
    return dict(name=name,seed=seed,total=len(t),outputs=outputs,identity_ns=check['ns'],
                peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    model,motifs,buyers,ns=reconstruct()
    print(json.dumps(dict(practice=ns,version=1)),flush=True)
    for name in ['iris','wine']:
        for seed in range(700,704):
            print(json.dumps(experiment(name,seed,model,motifs),separators=(',',':')),flush=True)
