"""Independent aggregation of the coating pilot receipts and grade archives."""
from collections import Counter,defaultdict
from pathlib import Path
import json
import math
import sys

if __package__:
    from . import check_pilot as p
else:
    import check_pilot as p

w=p.w
check=w.check
HERE=Path(__file__).parent
STAGES=[(str(i),str(j)) for i,j in p.STAGES]


def orbit(spec,model):
    k,t=spec[:2]
    law,s=model
    if k in w.KINDS[:2]:
        return int(law in w.KINDS[:2]),0
    if k!=law:
        return 0,0
    if k=='Offset':
        return 1,0
    reference=w.pieces(tuple(t))
    exact=w.pieces(tuple(s))[0] in reference
    reflected=w.pieces(tuple(map(w.negate,s)))[0] in reference
    return int(exact),int(reflected and not exact)


def facts(row,grades,spec,arm):
    cells=[grades[t][arm]['fit'][n] for t,n in STAGES]
    models=[spec[:2] if arm=='oracle' else row['plans'][t][arm] for t,n in STAGES]
    equal,reflected=zip(*(orbit(spec,v) for v in models))
    return dict(q=[h['q'] for h in cells],full=[int(h['rank']==2) for h in cells],
                solved=[int(h['q'][0]>=116) for h in cells],equal=equal,reflected=reflected,
                changed=int(cells[0]['pred']!=cells[1]['pred']),
                perfect=[int(h['bill'][1]==int(n)) for h,(_,n) in zip(cells,STAGES,strict=True)])


def combine(values):
    if type(values[0]) is int:
        return sum(values)
    return [combine(a) for a in zip(*values,strict=True)]


def verify(root,isolated):
    if isolated:
        archive,readback,stem='isolated_coating','check_isolated','stamps'
    else:
        archive,readback,stem='paired','check_pilot','exposed'
    rec=json.loads((HERE/(readback+'.json')).read_bytes())
    sha,data=p.read(root/archive)
    check(sha==rec['input_archive'] and rec['isolated']==isolated,'verified source')
    bill=Counter()
    groups=defaultdict(list)
    for j in range(120):
        head,grade=(data[f'{j:03}.{s}'] for s in ('infer','assess'))
        row=head['record']
        g,k,buyer=head['ix']
        spec=(k,*w.stamp(g,k))
        for name,item in [('search',head),('judge',grade)]:
            for i,unit in enumerate(('cpu','wall')):
                bill[name+'_'+unit]+=item['time'][i]
            label=name+'_maxrss_kib'
            bill[label]=max(bill[label],item['peak'])
        bill.update(w.bill(row['x']))
        bill['forecasts']+=128*sum(len(event['short']) for event in row['buy'])
        for event in row['buy']+list(row['checks'].values()):
            for _,_,_,method,work,num in event['logs']:
                bill[method]+=work
                bill['accepted']+=num
            bill['calls']+=1
        scores=grade['record']['scores']
        got={arm:facts(row,scores,spec,arm) for arm in p.ARMS+('oracle',)}
        bill['fits']+=len(got)*len(STAGES)
        groups[buyer,k].append(got)
    check(bill['fits']==rec['verified']['heads'] and bill['forecasts']==rec['verified']['forecast_values'],
          'counter reconciliation')
    expected={}
    count=0
    for (buyer,k),records in groups.items():
        check(len(records)==8,'coverage')
        total={}
        for arm in records[0]:
            total[arm]={f:combine([x[arm][f] for x in records]) for f in records[0][arm]}
        for arm in total:
            if arm!='pooled':
                count+=len(STAGES)
                diffs=[100*(a[0]-b[0])/(8*128) for a,b in zip(total['pooled']['q'],total[arm]['q'],strict=True)]
                total[arm]['pooled_difference_pp']=diffs
        expected.setdefault(buyer,{})[k]=total
    half=100*math.sqrt(2*math.log(2*count/.05)/8)
    report=dict(bill=dict(bill),scores=expected,contrasts=count,half_pp=half,exposed=not isolated)
    check(w.canonical(report)+b'\n'==(root/(stem+'_report.json')).read_bytes(),'pilot summary')
    return dict(archive=sha,report=w.sha(report),contrasts=count,half_pp=half,bill=bill)


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('coating')
    print(w.canonical({k:verify(root,s) for k,s in (('exposed',False),('isolated',True))}).decode())
