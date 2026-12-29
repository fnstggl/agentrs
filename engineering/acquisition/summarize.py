"""Rebuild the learning study from per-stream summaries. Python 3 with NumPy."""
import csv, json, sys
from pathlib import Path
import numpy as np
SPECS={'binding':(31700,12),'decision':(51100,8),'continual':(41200,8),'abstraction':(62000,12)}
TRACKS=['A','B','return_A','C','independent']
def write_evidence():
    for k,(base,count) in SPECS.items():
        with open(k+'.tsv','w') as f:
            w=csv.writer(f,delimiter='\t',lineterminator='\n')
            w.writerow(['seed','condition','method','nll_curve','terminal_accuracy','pair_recovery','trust','cpu_seconds'])
            for seed in range(base,base+count):
                o=json.loads(Path(f'results/{k}_{seed}.json').read_text())
                assert o['seed']==seed
                w.writerow([seed,'clock','total','','','','',round(o['cpu'],6)])
                if k=='continual':
                    assert len(o['rows'])==210
                    for n in TRACKS:
                        for start,part in [('early',slice(0,8)),('late',slice(-16,None)),('all',slice(None))]:
                            rows=[r for r in o['rows'] if r['phase']==n][part]
                            for arm in ('none','first','recent','flat','stream'):
                                w.writerow([seed,n+'_'+start,arm,round(np.mean([v[arm] for v in rows]),7),'','','',''])
                    continue
                w.writerow([seed,'clock','fit','','','','',round(o['cpu_fit'],6)])
                for name,item in o.get('training',{}).items():
                    if 'groups_for_audit' in item:
                        true=np.asarray(o['true_groups_for_audit'])
                        est=np.asarray(item['groups_for_audit'])
                        eq=lambda x:x[None]==x[:,None]
                        hit=any(np.array_equal(eq(z),eq(est)) for z in (true,true.reshape(5,5).T.flatten()))
                        w.writerow([seed,'recovered',name,int(hit),'','','',round(item['cpu'],6)])
                    else: w.writerow([seed,'clock',name,'','','','',round(item['cpu'],6)])
                for d,arms in o['sets'].items():
                    for a,v in arms.items():
                        j=-1 if k=='decision' else (4 if k=='binding' else 5)
                        w.writerow([seed,d,a,','.join(map(str,v['nll'])),v['accuracy'][j],
                                    v['located'][j] if 'located' in v else '',v['trust'][j] if 'trust' in v else '',round(v['cpu'],6)])

def read(k):
    data={}
    with open(k+'.tsv') as f:
        for r in list(csv.reader(f,delimiter='\t'))[1:]:
            z=(r[1],r[2])
            data.setdefault(z,[]).append([float(t) if t else np.nan for t in r[3].split(',')+r[4:]])
    assert all(len(v)==SPECS[k][1] for v in data.values())
    return {z:np.array(v) for z,v in data.items()}

def ci(x):
    m=x.mean()
    h=x.std(ddof=1)*{8:2.364624,12:2.200985}[len(x)]/np.sqrt(len(x))
    return f'{m:+.4f} [{m-h:+.4f}, {m+h:+.4f}]'

def report():
    lines=['# Experiments on binding unknown inputs to learned operations','',
           'All results are exploratory. Each stream has its own hidden maps, histories and targets. All means weight streams equally. Lower held-out negative log likelihood in nats is better. Improvements are control minus candidate. Intervals are descriptive paired 95% t intervals over streams. Multiple comparisons are unadjusted. CPU seconds cover simulation, training, scoring and competing arms inside the experiment timer. They omit development trials, process launch and external work.','']
    for k in SPECS:
        a=read(k)
        lines.extend([f'## {k}','',f"{SPECS[k][1]} independent streams. {sum(a['clock','total'][:,-1]):.2f} CPU seconds across reported arms.",''])
        if k=='continual':
            lines+=['Each evaluation gets eight replies. Early means first eight tasks of a regime and late means last sixteen. The learner receives no change markers. The storage budget grows. All alternatives use the same underlying proposals as applicable.','',
                    '| Regime | Fresh | First map | Latest map | Flat archive | Online | Online gain over flat |','|---|---:|---:|---:|---:|---:|---:|']
            for name in TRACKS:
                for phase in ['early','late','all']:
                    d=name+'_'+phase
                    vals=[a[d,q][:,0] for q in ('none','first','recent','flat','stream')]
                    lines+=['| '+d+' | '+' | '.join(f'{v.mean():.4f}' for v in vals)+' | '+ci(vals[-2]-vals[-1])+' |']
            lines.append('')
            continue
        pos={'binding':4,'decision':8,'abstraction':5}[k]
        j=[0,1,2,4,8,16,32] if k!='decision' else list(range(9))
        n=j[pos]
        if k=='abstraction':
            lines+=['Exact match of the discovered partition to the true one, allowing transposition and arbitrary group names. '+', '.join(f'{name} → {int(v[:,0].sum())}/12' for (d,name),v in a.items() if d=='recovered')+'.','']
        lines+=[f"Costs for all training variants and preparation together {a['clock','fit'][:,-1].sum():.2f} CPU seconds. Arm times below exclude fit. Accuracy and pair recovery use {n} observations. The fresh component averages over assignments of cell labels. All target pairs were held out from practice.",'']
        for d in dict.fromkeys(d for d,m in a if d not in ('clock','recovered')):
            lines+=['### '+d,'','| Arm | '+' | '.join(str(i) for i in j)+f' | Acc at {n} | Pair at {n} | CPU s |','|---|'+'---:|'*(len(j)+3)]
            for (dom,m),v in a.items():
                if dom==d:
                    r=v.mean(0)
                    lines+=['| '+m+' | '+' | '.join('·' if np.isnan(q) else f'{q:.4f}' for q in r[:-2])+f' | {v[:,-1].sum():.2f} |']
            lines+=['',f'Paired reduction in loss at {n} observations','']
            comparisons={'binding':[('128','fresh'),('128','16'),('128','shuffled'),('128','erase'),('active','128'),('active','yoked')],
                         'decision':[('answer','input'),('answer','random'),('answer','entropy'),('answer','wrong'),('entropy','random'),('answer','no_transfer')],
                         'abstraction':[('64','scratch'),('64','template'),('64','16'),('64','shuffled'),('64','permuted'),('hedge','scratch')]}
            for candidate,control in comparisons[k]:
                lines+=['- '+candidate+' over '+control+' '+ci(a[d,control][:,pos]-a[d,candidate][:,pos])]
            lines+=['']
    return '\n'.join(lines)
if __name__=='__main__':
    if '--verify' not in sys.argv:
        write_evidence()
        Path('DISCOVERY.md').write_text(report())
    assert Path('DISCOVERY.md').read_text()==report()
    print('Discovery tables verified')
