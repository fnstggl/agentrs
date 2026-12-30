"""Re-evaluate descriptive routing comparisons on paired generator groups."""
from collections import Counter
import base64
import json
import lzma
from lab.graph import check
from work.route import canonical
from rheology.report import inference
from .acquire import ROOT,BUYERS,GROUPS
from .host import KINDS
from .buyer import sha


def read(h):
    content=base64.b64decode((ROOT/f'pilot-{h}.xz.b64').read_bytes().strip(),validate=True)
    rows=list(map(json.loads,lzma.decompress(content).splitlines()))
    check([(r['group'],r['kind']) for r in rows]==[(h,k) for k in KINDS])
    return rows


def meter(data):
    cost=Counter()
    peak=Counter()
    for r in data:
        cost.update(dict(evaluation_cpu=r['cpu'],evaluation_wall=r['wall']))
        peak|=Counter({k:r[k] for k in ('peak','child')})
        for m in r['judge'].values():
            cost.update({'judge_'+k:v for k,v in m.items()})
        check(set(r['paths'])==set(BUYERS))
        for d in r['paths'].values():
            check(len(d['paid'])==32 and d['lock']==sha(d['cap']['16']))
            s=d['session']
            n=len(d['paid'])
            cost.update(dict(resets=n,waves=n*2,inputs=n*16,readings=n*8,
                        acquire_cpu=d['cpu'],acquire_wall=d['wall'],buy_cpu=s['cpu'],
                        revision_cpu=d['revision']['cpu'],offers=sum(x['decision']['count'] for x in s['log'])))
            peak|=Counter(peak=d['peak'])
            banks=[s['initial']] if s['initial'] is not None else []
            for cap,v in d['cap'].items():
                check(v['paid']==sha(d['paid'][:int(cap)])==d['functional'][cap]['paid'])
                banks.append(v['structural'])
                a=v['controls']
                cost.update(dict(stage_candidates=a['raw'],random=a['random_draws'],
                    local_cpu=v['local_cpu'],search_cpu=v['search_cpu'],
                    rank_samples=int(not v['rank']['ranking_exact']),
                    cold_cpu=d['functional'][cap]['cpu']))
                info=d['functional'][cap]['stats']
                cost.update({'cold_'+k:int(m) for k,m in info.items() if m is not None})
                for score in d['scores'][cap].values():
                    peak|=Counter({k:score.get(k,0) for k in ('cells','nodes','bytes')})
            for m in banks:
                cost.update(dict(search=1,incomplete=int(not m['complete'])))
                cost.update({k:m[k] for k in ('joins','local_rows','pair_rows','completions','triples')})
    return cost,peak


def count(out,method):
    scores=[s[method] for s in out]
    result={}
    for tag in ('iid','ties'):
        result[tag]=[s[tag][0] for s in scores]
        result[tag+'_lanes']=sum(s[tag][1] for s in scores)
        result[tag+'_abs']=sum(s[tag][2] for s in scores)
        result[tag+'_perfect']=sum(s.get('exact',{}).get(tag,[1])[0]==0 for s in scores)
        if all('exact' in s for s in scores):
            values=[s['exact'][tag] for s in scores]
            result[tag+'_exact_errors']=[sum(a for a,b in values),sum(b for a,b in values)]
    return result


def tally(data):
    cost,peak=meter(data)
    cells={}
    paired={}
    for k in KINDS:
        rows=[r for r in data if r['kind']==k]
        check([r['group'] for r in rows]==list(GROUPS))
        for b in BUYERS:
            paths=[r['paths'][b] for r in rows]
            for cap,suffix in (('16',''),('32','32')):
                name='/'.join((k,b,cap))
                solves=[d['cap'][cap] for d in paths]
                out=[d['scores'][cap] for d in paths]
                check(all(set(s)==set(out[0]) for s in out))
                stats=[v['structural'] for v in solves]
                cells[name]=dict(classes=[v['classes'] for v in stats],
                        programs=[[v['direct'],v['delayed']] for v in stats],
                        permutation=[v['rank']['primary_classes'] for v in solves],
                        old=sum(v['keep'] for v in solves),
                        comparator={m:count(out,m) for m in out[0]})
                if b=='active' and cap=='16':
                    cells[name]['trajectory']=[[p['decision'].get('classes') for p in d['session']['log']]
                                                 for d in paths]
                for rival in ('start','library','local','random','functional','unprotected'):
                    paired[name+'/search-'+rival]=[
                        (s['structural'+suffix]['iid'][0]-s[rival+suffix]['iid'][0])/512 for s in out]
                if suffix:
                    paired[name+'/rebuilt-frozen']=[
                        (s['structural32']['iid'][0]-s['structural']['iid'][0])/512 for s in out]
                if b!='active':
                    paired[name+'/active-buyer']=[
                        (r['paths']['active']['scores'][cap]['structural'+suffix]['iid'][0]-
                         s['structural'+suffix]['iid'][0])/512 for r,s in zip(rows,out)]
    return dict(cost=cost,peak=peak,cells=cells,paired=inference(paired))


if __name__=='__main__':
    print(canonical(tally([r for i in GROUPS for r in read(i)])).decode())
