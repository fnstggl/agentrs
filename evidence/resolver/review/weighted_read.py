"""Verify fractional comparisons, estimator charges and held quantization effect."""
from collections import Counter
from math import comb,log,sqrt
from pathlib import Path
import json
import sys
if __package__:
    from . import quantized_read as q
else:
    import quantized_read as q
a=q.a
m=q.m
check=m.check
BUYERS=(*a.r.BUYERS,*a.ARMS)
HERE=Path(__file__).parent


def fees(record):
    branches=record['sums']
    columns=[stats for c in branches.values() for arms in c.values() for stats in arms.values()]
    slots=sum(z['terms'] for z in columns)
    zero=slots-sum(z['positive'] for z in columns)
    work=record['work']
    logs={key:work[key] for key in ('offers','pairs','replacements')}
    logs['warm_init']=work['initializer']
    count=dict(**record['fit'],counts=logs,learned_triples=work['fits']*12*comb(122,3),
               conventional_triples=work['fits']*2*comb(122,3),bytes=work['bytes'],slots=slots,
               zero=zero,max_cells=record['max_graph']['cells'],max_ops=record['max_graph']['nodes'],
               exports=work['programs'],placements=sum(logs.values()))
    return dict(fit=count,grade=record['judge'])


def diagnostic(receipt,k,n):
    output={}
    for name in ('weighted','six','width','warm','broad','known','all_initial','same_initial','wcut'):
        z=receipt['sums'][k][name][str(n)]
        den=z['denominator']
        before=1-z['continuous_ss']/den
        after=1-400*z['ss']/den
        check(abs(receipt['summary'][name][k]['q'][0 if n==16 else 2]-after)<1e-11,'signed loss')
        output[name]=[before,after,z['ties']]
    return output


def study(folder):
    main=(folder/'weighted.json').read_bytes()
    baseline=(folder/'acquisition.json').read_bytes()
    previous=json.loads(baseline)
    result=json.loads(main)
    prior=json.loads((HERE/'acquisition_read.json').read_bytes())
    check(prior['raw']==m.sha(baseline),'prior sources')
    sources={'acquisition.json':m.sha(baseline)}
    summary={}
    names=set()
    totals=Counter()
    for buyer in BUYERS:
        receipt=json.loads((HERE/f'quant_{buyer}.json').read_bytes())
        totals.update(receipt['work'])
        check(fees(receipt)==result['bills'][buyer],'fee report')
        for stage in ('distill','grade-distill'):
            path=folder/f'{stage}-{buyer}.json.gz'
            sources[path.name]=m.sha(path.read_bytes())
        fits,grades=[m.archive(folder,q,buyer) for q in ('distill','grade-distill')]
        check([m.sha(fits),m.sha(grades)]==[receipt['archives'][i] for i in (1,4)],'inputs')
        for arm in q.NAMES:
            tag=buyer+'-distill_'+arm
            check(tag not in previous['table'] and tag not in names,'tags')
            names.add(tag)
            for k in m.LAWS:
                seq=[[d['caps'][z][arm] for z in m.STAGES] for d in grades if d['k']==k]
                line,quality=a.r.metric(seq)
                ref=result['table'][tag][k]
                check({c:v for c,v in ref.items() if c!='q'}==line,'metrics')
                a.u.close(ref['q'],quality)
                a.u.close(receipt['summary'][arm][k]['q'],quality)
        for i,f in enumerate(fits):
            saved=result['relaxed_mse'][buyer][f['k']][i//5]
            observed={n:{name:d['loss'] for name,d in v['bill']['programs'].items()}
                      for n,v in f['caps'].items()}
            check(saved==observed,'pre-rounding risks')
        for k in m.LAWS:
            target=receipt['summary']['weighted'][k]['q']
            choices={name[len(buyer)+1:]:value[k]['q']
                     for name,value in (result['table']|previous['table']).items()
                     if name.startswith(buyer+'-')}
            comp=result['points'][buyer][k]
            check(set(comp)==set(choices)|{'frozen_vs_cold'} and
                  set(comp['frozen_vs_cold'])==set(choices),'contrasts')
            for name,old in choices.items():
                a.u.close(comp[name],[100*(x-y) for x,y in zip(target,old,strict=True)])
                a.u.close(comp['frozen_vs_cold'][name],100*(target[1]-old[2]))
        summary[buyer]={k:{n:diagnostic(receipt,k,n) for n in (16,32)} for k in m.LAWS[3:]}
    total=len(names)+len(previous['table'])
    paired=5*(comb(total,2)+comb(total*2,2))
    radius=sqrt(log(40*paired)/2)
    check(set(result['table'])==names and result['sources']==sources,'sources')
    check((total,paired,radius,4)==tuple(result[q] for q in ('methods','comparisons','radius','clusters')),
          'family')
    return dict(raw=m.sha(main),methods=total,contrasts=paired,radius=radius,aggregate=totals,
                tests=len(names)*len(m.LAWS),example_quality=summary)


if __name__=='__main__':
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else Path('resolver')
    print(m.canonical(study(folder)).decode())
