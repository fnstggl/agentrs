"""Match the learned projection to the acquisition history and competing inference."""
import base64
from collections import Counter
import json
import lzma
from lab.graph import check
from work.route import canonical
from rheology.report import inference
from .report import read,ROOT,GROUPS,BUYERS,host,sha


def compiled(h):
    z=(ROOT/f'compiled-{h}.xz.b64').read_bytes().strip()
    logs,rows=json.loads(lzma.decompress(base64.b64decode(z,validate=True)))
    check([(r['group'],r['kind']) for r in rows]==[(h,k) for k in host.KINDS])
    check([v['stop'] for v in logs]==[32,160,500] and all(r['h']==h for r in logs))
    check(all(a['digests']==b['initial'] for a,b in zip(logs,logs[1:])))
    expected={k:v['digests'][0] for k,v in zip(('early','middle','learned'),logs)}
    expected.update(scramble=logs[-1]['digests'][1],initial=logs[0]['initial'][0])
    for row in rows:
        check(row['weights']==expected)
    return logs,rows


def summarize():
    pairs=[]
    work=Counter()
    peak=Counter()
    stats={}
    for h in GROUPS:
        logs,rows=compiled(h)
        for v in logs:
            work.update(dict(training_cpu=v['cpu'],training_wall=v['wall'],episodes=v['episodes'],
                        queries=v['queries'],updates=2*len(v['log'])))
            peak|=Counter(peak=v['peak'],checkpoint=v['bytes'])
        for a,b in zip(rows,read(h),strict=True):
            check((a['kind'],a['goals'])==(b['kind'],b['goals']))
            pairs.append((a,b))
            peak|=Counter(peak=a['peak'],child=a['child'])
            work.update(dict(cpu=a['cpu'],wall=a['wall']))
            for meter in a['judge'].values():
                work.update({'judge_'+k:v for k,v in meter.items()})
            for choice,d in a['paths'].items():
                check(d['seal']==sha(d['fits']['16']))
                for n,fit in d['fits'].items():
                    prior=b['paths'][choice]['fits'][n]
                    check(fit['paid']==prior['paid'] and fit['info']['protected']==prior['keep'])
                    work.update(dict(fit_cpu=fit['cpu'],regenerate=fit['info'].get('regenerate',0.)))
                    for score in d['scores'][n].values():
                        peak|=Counter({k:score.get(k,0) for k in ('cells','size','nodes')})
    gaps={}
    for k in host.KINDS:
        for b in BUYERS:
            data=[(x['paths'][b],r['paths'][b]) for x,r in pairs if x['kind']==k]
            check(len(data)==8)
            for n,suffix in [('16',''),('32','32')]:
                cell='/'.join([k,b,n])
                group=stats[cell]=dict(arms={},classes=[],paid_wrong=[])
                rows=[]
                for live,prior in data:
                    o=live['scores'][n].copy()
                    check(all(o[m]==v for m,v in live['scores']['16'].items()))
                    check(o['cut']['pred']==o['static']['pred'])
                    check(o['learned']==o['restore'] and o['learned']['pred']==o['sham']['pred'])
                    o.update({'pilot_'+m:v for m,v in prior['scores'][n].items()})
                    z=live['fits'][n]
                    group['classes'].append(z['info'].get('slots',{}).get('learned',{}).get('classes',0))
                    group['paid_wrong'].append(z['wrong'].get('learned',0))
                    rows.append(o)
                for name in rows[0]:
                    vals=[r[name] for r in rows]
                    target=group['arms'][name]=dict(missing=sum(bool(z.get('missing')) for z in vals))
                    for key in ('iid','smooth'):
                        target[key]=[v[key][0] for v in vals]
                        target[key+'_abs']=sum(v[key][1] for v in vals)
                # Locked learner versus each fresh or locked rival on these
                # same public replies. Partial-support diagnostics are separate.
                for rival in rows[0]:
                    if rival.startswith(('complete','pilot_reference','pilot_raw','pilot_unprotected')) or rival=='learned':
                        continue
                    gaps[cell+'/'+rival]=[(d['learned']['iid'][0]-d[rival]['iid'][0])/512 for d in rows]
    return dict(cost=work,peak=peak,cells=stats,paired=inference(gaps))


if __name__=='__main__':
    print(canonical(summarize()).decode())
