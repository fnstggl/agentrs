"""Account for every buyer, assignment and frozen/refreshed fit on the screen."""
from collections import Counter,defaultdict
from math import log,sqrt
from pathlib import Path
import json,sys
from lab.graph import check
from work.route import commit_once,canonical
from .archive import cases
from .host import charges,source
from .rival import outcomes,BASE

STAGES = [('16','16'),('16','32'),('32','32')]


def totals():
    scores = defaultdict(list)
    item = defaultdict(Counter)
    usage = defaultdict(Counter)
    def booked(name,r):
        c = usage[name]
        c.update(cpu=r['cpu'],wall=r['wall'],count=1)
        c['peak'] = max(c['peak'],r['peak'])
        c['longest'] = max(c['longest'],r['cpu'])
    def record(ix,tag,model,stage,hits,loss,gain):
        g,k,p = ix
        key = '/'.join((p,k,tag,*stage))
        scores[key].append(hits)
        c = item[key]
        c.update(hits=hits,absolute=loss,solved=int(hits>=116),gain_error=abs(gain-source(g,k)[3]))
        if model and k in ('Direct','Transit'):
            law,cap,pairs = model
            _,true,links,_ = source(g,k)
            ok = sum(edge in links for edge in pairs)
            c.update(law=int(law==k),links=ok,both=int(law==k and ok==4),
                     capacity=sum(x==y for x,y in zip(true,cap)),
                     perfect=int(law==k and ok==4 and cap==true))
    def add(ix,chosen,grade,oracle=True):
        for stage in STAGES:
            h,n = stage
            for tag,r in grade['steps'][h].items():
                if not oracle and tag=='oracle':
                    continue
                model = chosen[h]['models'].get(tag)
                fit = r['fits'][n]
                record(ix,tag,model,stage,*fit['score'],fit['gain'])
    local = {}
    for a,b,c in cases():
        ix = a['ix']
        buyer = ix[2]
        for part,r in zip(('buy','lock','grade'),(a,b,c)):
            booked(buyer+'/'+part,r)
        usage[buyer+'/paid'].update(a['data']['bill'])
        for event in a['data']['events']:
            usage[buyer+'/operations']['probes'] += event['tested']
        for e,d in enumerate(a['data']['events']):
            y = a['data']['y'][10+2*e:12+2*e]
            pre = [sum(t)/len(t) for t in zip(*d['selected'])]
            usage[buyer+'/operations'].update(predictions=2,squared=sum((f-r)**2 for f,r in zip(pre,y)))
        for h,t in b['data'].items():
            usage[buyer+'/operations']['selection'] += t['bill']['tested']
            local[tuple(ix)+(h,)] = min(t['bill']['selected_cost'])
        add(ix,b['data'],c['data'])
    flood = json.loads((BASE/'review/flood_grade.json').read_bytes())['rows']
    for ix,tape,rows in outcomes():
        g,k,p = ix
        if p=='flood':
            usage[p+'/paid'].update(charges(tape['x']))
            r = flood.pop(0)
            check(r['key']==g and r['kind']==k and r['mean']==rows[-1]['data']['truth'])
            for stage in STAGES:
                h,n = stage
                a = r['graphs'][h]['grades'][n]
                record(ix,'particle',tape['choices'][h],stage,a['hits'],a['absolute'],a['slope'])
        for h,r in zip(('16','32'),rows):
            t = r['data']['bill']
            booked('strong/'+p,r)
            c = usage['native']
            hits = min(t['profile_sse'])
            if p!='flood':
                l = local[tuple(ix)+(h,)]
                check(hits<=l+1.e-7)
                c.update(comparisons=1,improvements=int(hits<l-1.e-7),margin=l-hits)
            for key in ('expanded_structures','bounded_cells','cells','posterior_draws','proposals',
                        'rounded_cdf_additions','decision_forecasts','unique_evaluations','duplicates','sampling_cap'):
                c[key] += t[key]
            c.update(frontier=int(r['cpu']>3),profile_ns=r['timing']['enumeration_cpu_ns'],
                     fallback=int(t.get('profile_fallback',False)))
        booked('strong/grade',rows[-1])
        add(ix,{'16':rows[0]['data'],'32':rows[1]['data']},rows[2]['data'],p=='flood')
    check(not flood and all(len(v)==8 for v in scores.values()))
    # Simultaneous for every within-law, within-deadline comparison, even cross-buyer.
    families = Counter()
    for key,values in scores.items():
        p,k,arm,h,n = key.split('/')
        families[k,n] += 1
        if h==n=='16':
            late = scores['/'.join((p,k,arm,'16','32'))]
            first = [16 if a>=116 else 32 if b>=116 else 33 for a,b in zip(values,late)]
            item[key]['first'] = dict(sixteen=first.count(16),later=first.count(32),
                                      censored=first.count(33),capped=sum(min(i,32) for i in first))
    m = sum(v*(v-1)//2 for v in families.values())
    radius = sqrt(2*log(2*m/.05)/8)
    return dict(usage=usage,metrics=item,scores=scores,intervals=dict(groups=8,tests=m,radius=radius))


if __name__=='__main__':
    table = totals()
    if len(sys.argv)>1:
        commit_once(Path(sys.argv[1]),canonical(table)+b'\n')
    print(json.dumps(table['usage'],indent=2),table['intervals'])
    for p in ('uniform','coverage','variance','flood'):
        for k in ('Keep','Flip','Local','Direct','Transit'):
            tags = [a.split('/')[2] for a in table['scores'] if a.startswith(p+'/'+k+'/') and a.endswith('/16/16')]
            for t in tags:
                r = [table['metrics']['/'.join((p,k,t,*stage))] for stage in STAGES]
                if t in ('pooled','profile','posterior','oracle','particle','mass'):
                    print(p,k,t,[c['hits'] for c in r],[c.get('links') for c in r[::2]],
                          [c.get('perfect') for c in r[::2]])
