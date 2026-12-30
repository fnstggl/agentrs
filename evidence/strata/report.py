"""Reconstruct acquisition, predictive quality and calibration from all cases."""
from collections import Counter
import base64
import json
import lzma
from math import log2
from lab.graph import check
from rheology.report import inference
from work.route import canonical
from .buyer import sha,BUYERS
from .acquire import ROOT,GROUPS,host
from .compile import key


def read(h):
    raw=base64.b64decode((ROOT/f'pilot-{h}.xz.b64').read_bytes().strip(),validate=True)
    records=list(map(json.loads,lzma.decompress(raw).splitlines()))
    check([(r['group'],r['kind']) for r in records]==[(h,k) for k in host.KINDS])
    return records


def bill(data):
    cost=Counter()
    peak=Counter()
    def add(prefix,v):
        cost.update({prefix+k:x for k,x in v.items() if type(x) in (bool,int,float)})
    for r in data:
        peak|=Counter(peak=r['peak'],child=r['child'])
        cost.update(dict(grade_cpu=r['cpu'],grade_wall=r['wall']))
        for v in r['judge'].values():
            add('vm_',v)
        for d in r['paths'].values():
            peak|=Counter(peak=max(d[x]['peak'] for x in ('soft','exact')))
            peak|=Counter(peak=d['peak'])
            cost.update(dict(acquire_cpu=d['cpu'],acquire_wall=d['wall'],buy_cpu=d['session']['cpu'],
                     exact_cpu=d['exact']['cpu'],soft_cpu=d['soft']['cpu'],exact_wall=d['exact']['wall'],
                     soft_wall=d['soft']['wall'],resets=len(d['paid']),symbols=sum(len(w) for w,y in d['paid'])))
            for v in d['session']['log']:
                info=v['decision']
                add('buy_',info['stats'])
                cost.update(dict(questions=info['count'],forecasts=info['evaluated']))
            for n,t in d['fits'].items():
                check(sha(d['paid'][:int(n)])==t['paid'])
                ex=d['exact']['fits'][n]['stats']
                cost.update(dict(local_cpu=t['controls_cpu'],proposals=t['control']['candidates'],
                      particle_cpu=t['solver_cpu'],complete=int(ex['complete']),
                      missing=int(ex['selected'] is None),classes=ex['count'],trials=ex['trials'],
                      accepted=ex['accepted'],z3_units=ex['z3_units']))
                add('particle_',t['solver'])
                add('field_',d['soft']['fits'][n]['stats'])
                for q in d['scores'][n].values():
                    peak|=Counter({k:q.get(k,0) for k in ('nodes','cells','size')})
    return cost,peak


def report(data):
    cost,peak=bill(data)
    cells={}
    contrasts={}
    for k in host.KINDS:
        cases=[r for r in data if r['kind']==k]
        check([v['group'] for v in cases]==list(GROUPS))
        for b in BUYERS:
            paths=[r['paths'][b] for r in cases]
            for cap,suffix in [('16',''),('32','32')]:
                label='/'.join([k,b,cap])
                out=[p['scores'][cap] for p in paths]
                check(all(set(s)==set(out[0]) for s in out))
                bank=[p['exact']['fits'][cap]['stats'] for p in paths]
                pooled=[p['fits'][cap]['solver'] for p in paths]
                records=cells[label]=dict(support=[z['count'] for z in bank],complete=[z['complete'] for z in bank],
                    models=[z['unique'] for z in pooled],selection=[v['agreement'] for v in pooled],
                    particle_sse=[v['minimum'] for v in pooled],
                    field_sse=[p['soft']['fits'][cap]['errors'] for p in paths],
                    safeguarded=sum(p['fits'][cap]['keep'] for p in paths),arms={})
                for r,d,z in zip(cases,paths,bank):
                    if z['complete']:
                        check(key(r['ref']) in {key(g) for g in z['witnesses']})
                    check(not d['scores']['16']['reference']['iid'][1])
                    check(all(s==d['scores']['32'][m] for m,s in d['scores']['16'].items()))
                for method in out[0]:
                    a=[s[method] for s in out]
                    entry=records['arms'][method]=dict(missing=sum(z.get('missing',False) for z in a),
                        exact=sum(z.get('equivalent',False) for z in a) if 'soft' not in method else None)
                    for tag in ('iid','smooth'):
                        entry[tag]=[z[tag][0] for z in a]
                        entry[tag+'_abs']=sum(z[tag][1] for z in a)
                if cap=='16':
                    logs=[v for p in paths for v in p['session']['log']]
                    records['surprises']=sum(v['prob']==0 for v in logs)
                    records['forecast_bits_floor_1e-8']=round(-sum(log2(max(v['prob'],1.e-8)) for v in logs)/len(logs),6)
                for m in ('start','library','local','random','exact','soft'):
                    contrasts[label+'/pooled-'+m]=[
                        (s['pooled'+suffix]['iid'][0]-s[m+suffix]['iid'][0])/512 for s in out]
                for m in ('pooled','exact','soft'):
                    if suffix:
                        contrasts[label+'/'+m+'-rebuild']=[
                            (s[m+suffix]['iid'][0]-s[m]['iid'][0])/512 for s in out]
                    if b!='active':
                        contrasts[label+'/'+m+'-active']=[
                            (r['paths']['active']['scores'][cap][m+suffix]['iid'][0]-s[m+suffix]['iid'][0])/512
                              for r,s in zip(cases,out)]
    return dict(cost=cost,peak=peak,cells=cells,paired=inference(contrasts))


if __name__=='__main__':
    print(canonical(report([r for h in GROUPS for r in read(h)])).decode())
