"""Out-of-sample question selection versus same-transcript structure recovery."""
import base64
from collections import Counter,defaultdict
import json
import lzma
from math import log2
from pathlib import Path
from lab.graph import check
from rheology.report import inference
from work.route import canonical,digest
from . import host,compile as graph
from .buyer import sha

ROOT=Path(__file__).parent
PANEL=range(100,108)


def read(h):
    raw=(ROOT/f'market-{h}.xz.b64').read_bytes().strip()
    rows=json.loads(lzma.decompress(base64.b64decode(raw,validate=True)))
    check([(r['group'],r['kind']) for r in rows]==[(h,k) for k in host.KINDS])
    return rows


def validate(r,b,d):
    a,z=d['before'],d['after']
    check(len(a['paid'])==16 and a['paid']==z['paid'][:16] and len(z['paid'])==32)
    check(z['seal']==sha(a) and a['buyer']==z['buyer']==b and len(a['log'])==8)
    check(z['paid'][16:]==[[w,host.read(r['ref'],r['head'],w)] for w in host.public(r['group'])[2]])
    check(all(host.read(r['ref'],r['head'],w)==y for w,y in z['paid']))
    for j,item in enumerate(a['log'],8):
        c=item['decision']
        w,y=a['paid'][j]
        check(item['seal']==sha(c) and c['question']==w and c['head']==r['head'])
        check(c['prefix']==sha(a['paid'][:j]) and item['prob']==c['expected'][64-y if r['head'] else y])
    for rec,key,n,suffix in [(a,'lock','16',''),(z,'late','32','32')]:
        v=rec[key]
        check(sha(rec['paid'])==v['paid'])
        f=r['fits'][v['paid']]
        check(v['seal']==sha(f) and f['paid']==v['paid'] and f['head']==r['head'])
        for name,value in f['hashes'].items():
            check(value==d['scores'][n][name+suffix]['hash'])
    check(all(d['scores']['32'][k]==v for k,v in d['scores']['16'].items()))


def assess_bank(f,truth):
    target=graph.key(truth)
    support={graph.key(s) for s,w in zip(f['programs'],f['mass'],strict=True) if w>0}
    choice=f['raw']['pooled']
    identified=(graph.key(choice)==target)
    exact=f['exact']['stats']
    certified=exact['complete']
    physical={graph.key(p) for p in exact['witnesses']}
    if certified:
        check(target in physical)
    return dict(in_bank=int(target in support),selected=int(identified),
          witnesses=exact['count'],complete=int(certified),ambiguous=int(len(physical)>1),
          unique=int(certified and len(physical)==1),missing=int(not physical),
          mixed=int(len({m for m,a in support})>1),exact_present=int(target in physical),
          exact_chosen=int(f['exact']['spec'] is not None and graph.key(f['exact']['spec'])==target),
          training_error=f['solver']['minimum'],solver_cap=int(f['solver']['capped']))


def market_summary(rows):
    bill=Counter()
    peak=Counter()
    cells={}
    actions={}
    work=defaultdict(Counter)
    for r in rows:
        h,k=r['group'],r['kind']
        bill.update(cases=1,grade_cpu=r['cpu'],grade_wall=r['wall'],unique_fits=len(r['fits']))
        peak|=Counter(grade=r['peak'],child=r['child'])
        for m in r['judge'].values():
            bill.update({'judge_'+name:x for name,x in m.items()})
        for f in r['fits'].values():
            bill.update({'cpu_'+name:x for name,x in f['times'].items()})
            bill.update(solver_scored=f['solver']['scored'],solver_readings=f['solver']['readings_scored'],
              control=f['control']['candidates'],exact_trials=f['exact']['stats']['trials'],
              z3_units=f['exact']['stats']['z3_units'])
        for b,d in sorted(r['paths'].items()):
            validate(r,b,d)
            a,z=d['before'],d['after']
            peak|=Counter(purchase=z['peak'])
            out=actions.setdefault(k+'/'+b,Counter())
            out.update(paths=1)
            tc=work[b]
            tc.update(cpu=a['cpu']+z['cpu'],wall=a['wall']+z['wall'],buyer=a['buyer_cpu'],
                      paths=1,queries=32,pulses=1024,choice_cpu=sum(i['cpu'] for i in a['log']))
            for i,item in enumerate(a['log']):
                c=item['decision']
                g=c.get('native',{})
                tc.update(evaluations=c.get('evaluated',c.get('predictions',0))+g.get('evaluated',0),
                          verified=g.get('check_predictions',0),fast_scored=c['stats'].get('scored',0),
                          designs=c['count'],synthesized=g.get('generated',0),synthesis_cap=g.get('cap_hit',0))
                p=item['prob']
                out.update(questions=1,zero=int(p==0),finite_bits=-log2(p) if p>0 else 0,
                           probability=p,entropy=-sum(v*log2(v) for v in c['expected'] if v>0),
                           native_gain=g.get('gain',0.),extra=int('first' in c and c['first']!=c['question']),
                           brier=1-2*p+sum(x*x for x in c['expected']),
                           from_credit=int(c['question']!=r['paths']['credit']['before']['paid'][i+8][0]))
            for n,suffix,rec,key in [('16','',a,'lock'),('32','32',z,'late')]:
                f=r['fits'][rec[key]['paid']]
                tc.update(shared=int(rec[key]['owner']!=b),fit_cpu_unshared=f['cpu'])
                name='/'.join([k,b,n])
                cell=cells.setdefault(name,dict(truth=[],arms={}))
                cell['truth'].append(assess_bank(f,r['ref']))
                for m in f['hashes']:
                    v=d['scores'][n][m+suffix]
                    arm=cell['arms'].setdefault(m,dict(iid=[],smooth=[],absolute=0,structured_absolute=0,missing=0))
                    arm['iid'].append(v['iid'][0])
                    arm['smooth'].append(v['smooth'][0])
                    arm['absolute']+=v['iid'][1]
                    arm['structured_absolute']+=v['smooth'][1]
                    arm['missing']+=int(bool(v.get('missing')))
    return dict(bill=bill,peak=peak,cells=cells,work=work,actions=actions)


def paired(data):
    cells=data['cells']
    pairs={}
    for key,cell in cells.items():
        k,b,n=key.split('/')
        def add(name,left,right):
            pairs[name]=[(x-y)/512 for x,y in zip(left,right,strict=True)]
        if b!='credit':
            add('buyer/'+key,cells[k+'/credit/'+n]['arms']['pooled']['iid'],cell['arms']['pooled']['iid'])
        else:
            for m,d in cell['arms'].items():
                # Compare the same 16 lock to all the later cold fits.
                if not m.startswith('raw_') and (m!='pooled' or n=='32'):
                    add('lock/'+key+'/'+m,cells[k+'/credit/16']['arms']['pooled']['iid'],d['iid'])
    return inference(pairs)


if __name__=='__main__':
    out=market_summary(r for h in PANEL for r in read(h))
    out['paired']=paired(out)
    print(canonical(out).decode())
