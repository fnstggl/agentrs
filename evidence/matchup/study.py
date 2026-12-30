"""Independent histories are the analysis units. Keep all paired cases and grades."""
from collections import Counter
import json
import numpy as np
from lab.graph import check
from rheology.report import inference
from work.route import canonical,digest
from .archive import read
from .experience import HISTORIES
from .host import KINDS

NAMES=('initial','n100','n1000','rolling')
PREFIX=('0','1','2','4','8','16','32')


def vector(cases,cap,key,attr='iid'):
    return np.array([a['scores'][cap][key][attr] for a in cases])


def grouped(x):
    check(len(x)==32)
    return x.reshape(8,4).mean(1)/512


def summarize():
    cost=Counter()
    peak=Counter()
    table={}
    curve={}
    pairs={}
    allrows=[]
    training={}
    for h in HISTORIES:
        train=read('training',h)
        check([r['size'] for r in train]==[100,1000,10000])
        check(train[1]['initial']==train[0]['digests'] and train[2]['initial']==train[1]['digests'])
        check([len(r['steps']) for r in train]==[5,45,450])
        keys=[train[0]['initial']]+[v['digests'] for v in train]
        for r in train:
            check(r['history']==h)
            for tag in ('cpu','wall','queries','observed'):
                cost['training_'+tag]+=r[tag]
            for tag,t in zip(('true','rotate','blind'),r['training']):
                cost['fit_'+tag]+=t
            peak|=Counter(training=r['peak'],checkpoint=r['bytes'],parameters=r['parameters'])
            loss=np.array(r['steps'])[:,:,0].mean(0)
            training.setdefault(str(r['size']),[]).append(loss.tolist())
        rivals=read('rivals',h)
        cases=read('held',h)
        check([(r['group'],r['kind']) for r in cases]==[
            (g,k) for g in range(100+4*h,104+4*h) for k in KINDS])
        for r,a in zip(rivals,cases,strict=True):
            check(a['rivals']==digest(canonical(r)) and a['policies']==keys)
            check(len(r['paid'])==32 and a['lock']==digest(canonical(a['data']['16'])))
            cost.update(rival_cpu=r['cpu'],rival_wall=r['wall'],buy_cpu=r['session']['cpu'],
                      held_cpu=a['cpu'],held_wall=a['wall'],choices=32,assignments=2560)
            peak|=Counter(rivals=r['peak'],held=a['peak'],child=a['child'])
            for cap,d in r['cap'].items():
                z=d['records']
                cost.update(solve=z['solve_cpu'],project=z['project_cpu'],controls=z['cpu'])
                cost.update({'project_'+t:z['project'].get(t,0) for t in
                           ('teacher_votes','teacher_products','comparison_products','replacement_checks')})
                for label,stat in [('medoid',z['inverse']),('weighted',z['project']['posterior'])]:
                    cost.update({label+'_'+t:stat.get(t,0) for t in
                            ('tested_words','design_preds','mask_ands','popcounts','recounts')})
            for z in a['judge']:
                cost.update({'judge_'+k:v for k,v in z.items()})
            for cap,item in a['data'].items():
                z=item['trace']
                check(z['rows']==digest(canonical(r['paid'][:int(cap)])))
                cost.update(network=z['cpu'],forwards=z['passes'],scored=z['proposals'])
                for t in a['scores'][cap].values():
                    peak|=Counter({k:t[k] for k in ('nodes','cells','bytes')})
        allrows.extend(cases)
    for k in KINDS:
        cases=[a for a in allrows if a['kind']==k]
        for cap in ['16','32']:
            name=k+'/'+cap
            methods=list(cases[0]['scores'][cap])
            check(all(set(z['scores'][cap])==set(methods) for z in cases))
            suffix='32' if cap=='32' else ''
            for z in cases:
                s=z['scores'][cap]
                check(s['rolling']==s['replay']==s['restore']==z['scores']['16']['rolling'])
                check(s['rolling'+suffix]==s['replay'+suffix]==s['restore'+suffix])
            results=table[name]=dict(old=sum(a['data'][cap]['trace']['keep'] for a in cases),
                 target=sum(a['data'][cap]['trace']['edit'] is not None for a in cases),
                 changed=sum(a['scores']['16']['rolling']['hash']!=a['scores'][cap]['rolling'+suffix]['hash']
                             for a in cases),arms={})
            live=vector(cases,cap,'rolling')
            for tag in methods:
                values=vector(cases,cap,tag)
                q=vector(cases,cap,tag,'equal')
                results['arms'][tag]=dict(iid=int(values.sum()),equal=int(q.sum()),
                     histories=values.reshape(8,4).sum(1).tolist(),achieved=int((10*values>=9*512).sum()))
                if tag not in ['rolling','replay','reference','restore']:
                    pairs[name+'/rolling-'+tag]=grouped(live-values)
            pairs[name+'/sham-cut']=grouped(vector(cases,cap,'sham')-vector(cases,cap,'cut'))
        curve[k]={}
        for tag in NAMES:
            x=np.stack([vector(cases,c,tag+('32' if c=='32' else '')) for c in PREFIX],1)
            achieved=10*x>=9*512
            first=np.where(achieved,np.asarray(PREFIX,int),33).min(1)
            curve[k][tag]=dict(iid=x.sum(0).tolist(),first=first.tolist(),
              achieved=achieved.sum(0).tolist(),censored=int((first>32).sum()),
              capped=float(np.minimum(first,32).mean()),gain=(x-x[:,0:1]).sum(0).tolist())
    return dict(cost=cost,peak=peak,prefix=PREFIX,groups=32,targets_per_class=32*512,
                learning=training,curves=curve,tables=table,paired=inference(pairs))


if __name__=='__main__':
    print(json.dumps(summarize(),sort_keys=True,separators=(',',':')))
