"""Check all terminal costs and fixed-budget replay without C++ or learner calls."""
from regrade import unpack,host,check,Counter,defaultdict,np,hashlib,json

def audit():
    trials=unpack('terminal')
    records=unpack('grades')
    stats=defaultdict(Counter)
    keys=[]
    for r,row in zip(trials,records,strict=True):
        h,k=r['h'],r['k']
        keys.append((h,k))
        check((h,k)==(row['h'],row['kind']))
        replay=r['arms']['eight']
        if k=='dose':left=replay
        if k=='recovery':
            check(all(left[f]==replay[f] for f in left if f not in ('wallNS','graphScore','alternateGraphScore')))
        w=host.goals(h)
        spec,pol=host.group(h)[k]
        y=np.array([host.read(spec,pol,q) for q in w])
        for name,a in r['arms'].items():
            n={'eight':8,'carry':16,'restart':16,'fresh':32}[name]
            m=int(k=='recovery' and n>8)
            t=np.array(a['terminal'])
            check(t.shape==(128,33))
            paths=t[:,:-1].reshape(128,2,16)
            check(np.all((paths>=0)&(paths<12)) and np.abs(np.diff(paths)).max()<=1)
            spatial=np.arange(192)
            fields=np.pad((np.abs(paths[:,:,spatial//12]-spatial%12)<2).any(1),((0,0),(0,1)))
            paid=row['receipt'][:n]
            def counts(mask):
                v=mask.sum(-1)
                if m:v-=(mask[...,1:]&mask[...,:-1]).sum(-1)
                return 64-v if pol else v
            loss=np.sum((counts(fields[:,[q['question'] for q in paid]])-
                          np.asarray([q['raw'] for q in paid]))**2,axis=1)
            check(np.array_equal(loss,t[:,32]) and a['fit']==int(loss.min()))
            winners=fields[loss==loss.min(),:192]
            check(a['solutions']==len(np.unique(winners,axis=0)))
            for key in ['raw','alternate']:check(any(np.array_equal(v,a[key]) for v in winners))
            dist=sum(i!=j for i,j in zip(a['raw'],a['alternate'],strict=True))
            check(a['diameterFromLock']==dist)
            v=stats[k,name]
            v.update(cases=1,exact=int(a['fit']==0),ambiguous=int(a['fit']==0 and dist>0),
                     certifiedSites=dist if a['fit']==0 else 0,forecasts=a['forecasts'],
                     proposals=128*4096,rejected=a['rejected'],unchanged=a['unchanged'])
            for graph in ['graph','alternateGraph']:
                mask=np.asarray(json.loads(a[graph])['nodes'][1][2],dtype=bool)
                pred=counts(mask[np.asarray(w)])
                err=np.abs(pred-y).reshape(2,512)
                check(a[graph+'Score']==[(err==0).sum(1).tolist(),err.sum(1).tolist(),
                    hashlib.sha256(pred.astype('<i2').tobytes()).hexdigest()])
                if graph=='graph':v.update(uniform=int((err[0]==0).sum()),walk=int((err[1]==0).sum()),maeSum=int(err[0].sum()))
                else:v.update(alternate=int((err[0]==0).sum()))
    check(keys==[(h,k) for h in range(83101,83109) for k in host.KINDS])
    for key,v in stats.items():print(*key,dict(v))
if __name__=='__main__':audit()
