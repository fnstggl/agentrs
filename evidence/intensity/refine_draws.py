"""Reproduce the paid diagnostic and a disjoint synthetic check on ordinary inputs."""
from collections import defaultdict
import gzip,hashlib,json,resource
from pathlib import Path
from time import process_time
import numpy as np
from intensity import rival_draws as source
from intensity.test_rival import reference,exact_box
if __package__:
    from . import refine
else:
    import refine

LOSS = ('original_loss','single_loss','joint_loss','quantized_loss','peak_loss','chosen_loss')


def canonical(v):
    return json.dumps(v,separators=(',',':'),sort_keys=True,allow_nan=False)


def tag(v):
    return hashlib.sha256(canonical(v).encode()).hexdigest()


def fit(x,y):
    start=process_time()
    ans=refine.solve_both(x,y)
    cpu=process_time()-start
    w=ans['work']
    obs=w['sign']*np.ravel(y)
    for method,key in (('peak','peak_loss'),('distilled','chosen_loss')):
        exact=exact_box(reference(x,ans[method]),obs)
        if abs(w[key]-exact)>1.e-6:
            raise ValueError('projection')
    return ans,cpu


def paid():
    def records(key):
        return json.loads(gzip.decompress((Path('intensity')/(key+'-design.json.gz')).read_bytes()))
    rows=defaultdict(list)
    times=[]
    for tape,old,continuous in zip(*(records(k) for k in ('buy','rival','fit')),strict=True):
        if tape['k'] not in ('Motion','Window'):
            continue
        for n,suffix in [(16,''),(32,'-cold')]:
            x,y=tape['x'][:n],tape['y'][:n]
            answer,cpu=fit(x,y)
            times.append(cpu)
            w=answer['work']
            previous=old['logs'][str(n)]
            if (w['original_loss']!=previous['work']['peak_loss'] or
                tag([x,y])!=previous['prefix'] or tag([x,y])!=continuous['logs'][str(n)]['prefix']):
                raise ValueError('prior')
            def lag(v):
                return [row[:2] for row in v]
            l=lag(old['arms']['peak'+suffix]['sp'])
            c=lag(continuous['arms']['best'+suffix]['sp'])
            p=lag(answer['peak'])
            row=[tape['g'],[w[k] for k in LOSS],l==c,l==p,w['effective'],tag(answer)]
            rows[tape['k']+'/'+str(n)].append(row)
    means={}
    for k,r in rows.items():
        if len(r)!=8:
            raise ValueError('coverage')
        values=np.asarray([u[1] for u in r])
        means[k]=dict(mean=values.mean(0).tolist(),lower_single=int((values[:,1]<values[:,0]).sum()),
                      lower_block=int((values[:,2]<values[:,0]).sum()),lower_total=int((values[:,4]<values[:,0]).sum()),
                      same_continuous_lags=sum(u[2] for u in r),same_repair_lags=sum(u[3] for u in r),
                      effective=np.mean([u[4] for u in r]).item())
    return dict(columns=LOSS,summary=means,results=tag(rows)),times


def examples():
    trace,values,times=[],defaultdict(list),[]
    for j in range(6):
        for k,label in ((1,'Window'),(2,'Motion')):
            p,x,y,u,target=source.draw(923810+j,'dense',k)
            for n in (16,32):
                a,b=x[:n],y[:n]
                before=process_time()
                first=source.rival.solve_both(a,b)
                oldfee=process_time()-before
                after,cpu=fit(a.tolist(),b.tolist())
                times.append(cpu)
                if first['work']['peak_loss']!=after['work']['original_loss']:
                    raise ValueError('pair')
                specs=[v[key] for v in (first,after) for key in ('peak','distilled')]+[p]
                scores=[source.score(s,a,b,u,target)[0] for s in specs]
                values[label+'/'+str(n)].append([*scores,oldfee,cpu])
                trace.append([j,k,n,tag(a.tolist()),scores,first,after])
    columns=['original_peak','original_distilled','new_peak','new_distilled','real_axes','old_cpu','new_cpu']
    return dict(columns=columns,results=tag(trace),means={k:np.mean(v,0).tolist() for k,v in values.items()}),times


def run():
    trial,times=paid()
    tests,more=examples()
    return dict(design_fit=trial,synthetic=tests,solver_fits=len(times)+len(more),max_cpu=max(times+more),
                sum_cpu=sum(times+more),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    print(canonical(run()))
