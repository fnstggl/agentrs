"""Paired effects of retaining alternatives versus choosing what to send."""
from collections import Counter
from itertools import product
import json
import numpy as np
from lab.graph import check
from work.route import canonical,digest
from rheology.report import inference
from .archive import read,HISTORIES


def report():
    costs=Counter()
    peak=Counter()
    results={}
    pairs={}
    allrows=[]
    previous=set()
    for h in HISTORIES:
        training=read('portable',h)
        check([r['size'] for r in training]==[100,1000,10000])
        for r in training:
            costs.update(training_cpu=r['cpu'],training_wall=r['wall'],practice=r['questions'],
                         intact=r['fitting'][0],rotated=r['fitting'][1],batches=len(r['batches']))
            peak|=Counter(train=r['peak'],parameters=r['parameters'],checkpoint=r['bytes'])
        earlier=read('transfer',h)
        data=read('uncertain',h)
        check(len(earlier)==len(data)==16)
        for first,r in zip(earlier,data,strict=True):
            check(digest(canonical(first))==r['target'] and digest(canonical(r['graphs']))==r['lock'])
            k=r['kind']
            d=r['detail']
            if (r['group'],k) not in previous:
                a=r['sender']['meta']
                check(a['networks']['learned']==training[-1]['digests'][0])
                check(a['networks']['rotated']==training[-1]['digests'][1])
                costs.update(sender_cpu=a['cpu'],sender_samples=a['draw']['size'],
                        network=a['network_cpu'],source_choices=16)
                previous.add((r['group'],k))
            else:
                check(r['sender']==allrows[-1]['sender'])
            for mode in ('hard_','soft_'):
                s=r['score']
                check(s[mode+'restore']==s[mode+'learned'])
                check(s[mode+'delete']==s[mode+'none'])
            for one,two in [('old','transfer'),('compressed','posterior'),('delete','delete')]:
                check(s['hard_'+one]==first['score'][two])
            costs.update(receiver_cpu=r['cpu'],draw_cpu=d['draw_cpu'],grade_cpu=r['judge']['all_cpu'],
                    recipient_samples=d['recipient']['size'],recipient_choices=8,frames=r['judge']['frames'],
                    fits=r['judge']['fits'],wire_bytes=d['fit']['learned']['hard']['payload_bytes'])
            peak|=Counter(held=r['peak'])
            allrows.append(r)
    check(len(previous)==64)
    for kind,side in product(('same','handoff'),('aligned','misleading')):
        rows=[r for r in allrows if (r['kind'],r['condition'])==(kind,side)]
        check(len(rows)==32)
        key=kind+'/'+side
        table=results[key]=dict(protected=sum(r['detail']['keep'] for r in rows),arms={},payload={})
        for method in rows[0]['sender']['payload']:
            table['payload'][method]=dict(terms=sum(len(r['sender']['payload'][method]) for r in rows),
                same_as_learned=sum(r['sender']['payload']['learned']==r['sender']['payload'][method] for r in rows))
        grouped={}
        for tag in rows[0]['score']:
            grades=table['arms'][tag]={}
            for metric in ('iid','equal'):
                v=np.array([r['score'][tag][metric] for r in rows])
                grades[metric]=int(v.sum())
                if metric=='iid':
                    grouped[tag]=v.reshape(8,4).sum(1)
                    grades['histories']=grouped[tag].tolist()
        def compare(a,b):
            pairs[key+'/'+a+'-'+b]=(grouped[a]-grouped[b])/2048
        for mode in ('hard_','soft_'):
            for method in table['payload']:
                if method not in ('restore','none','learned'):
                    compare(mode+'learned',mode+method)
            if side=='misleading':
                compare(mode+'delete',mode+'learned')
        for tag in ('learned','old','delete','inclusion'):
            compare('soft_'+tag,'hard_'+tag)
    return dict(cost=costs,peak=peak,table=results,paired=inference(pairs))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
