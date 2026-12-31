"""Sensitivity to complete, per-release initialization of the shared ranking table."""
import gzip,json
from .records import digest,canonical,measure,total,path,pack,commit_once,require,eligible,read,DESIGNS,ROOT
from .learn import grammar


def cold():
    grammar.cache_clear()
    a,t=grammar()
    return dict(ranks=digest(a.tobytes()),winners=digest(t.tobytes()),storage=a.nbytes+t.nbytes)


def measure_start():
    p=path('cold')
    if not p.exists():
        runs=[measure(cold) for _ in range(8)]
        require(all(q==runs[0][0] for q,c in runs),'ranking predictions')
        commit_once(p,pack(runs))
    runs=json.loads(gzip.decompress(p.read_bytes()))
    return {k:max(c[k] for _,c in runs) for k in ('cpu','kib','wall')}


def sensitivity(stages):
    extra=measure_start()
    costs={}
    for stage in stages:
        for b in DESIGNS:
            fits=read(stage+'-'+b)
            count=billed=flips=0
            peak=0.
            largest=0
            for i,z in read('grade-'+stage+'-'+b).items():
                for m,scores in z['arms'].items():
                    v=fits[i]['arms'][m]
                    for result in scores.values():
                        c=total(v['cost'],result['fee'])
                        count+=1
                        if not v['work']['common']:
                            c=total(c,extra)
                            billed+=1
                        peak=max(peak,c['cpu'])
                        largest=max(largest,c['kib'])
                        flips+=result['ok'] and not eligible(c)
            costs[stage+'-'+b]=dict(grades=count,recharged=billed,changes=flips,
                                   upper_cpu=peak,peak_recorded_kib=largest)
    return dict(cold=extra,costs=costs)


if __name__=='__main__':
    import sys
    if len(sys.argv)==1:
        print(measure_start())
    else:
        print(canonical(sensitivity(sys.argv[1:])).decode())
