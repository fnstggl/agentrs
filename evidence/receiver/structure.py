"""Retain all selection, readout, relevance and conditional contrasts by generator."""
from collections import Counter
import math,json
from statistics import mean
import numpy as np
from work.route import canonical,digest
from .host import KINDS,goals,reference,answers
from .screen import check
from .archive import read,HOME,paths
from .pair_data import BUYERS,dataset


def report(records):
    r,tests,expenses,witnesses = {},{}, {},{}
    for b in BUYERS:
        meter = Counter()
        for k in KINDS:
            rows = {}
            effects = {}
            for g in range(16):
                file = f'{b}/{g}-{k}.json'
                choices,bill = records['construct/'+file]
                model,sign = reference(g,k)
                meter.update(build=bill['total'][0],build_wall=bill['total'][1])
                meter['peak_build'] = max(meter['peak_build'],bill['peak'])
                for n in (16,32):
                    data,bill = records[f'execute{n}/'+file]
                    base = records[f'{n}/'+file][0]
                    check(data['source']==digest(canonical(choices)))
                    check(all(data[j]==base[j] for j in ('truth','split')))
                    meter.update(execute=bill['time'][0],execute_wall=bill['time'][1])
                    meter['peak_execute'] = max(meter['peak_execute'],bill['peak'])
                    outputs = data['scores']
                    ref = outputs['live-16']
                    for label,value in outputs.items():
                        out = rows.setdefault(f'{n}-{label}',Counter())
                        out.update({j:value[j] for j in ('hits','focus','lost','gained') if j in value})
                        out.update({f'part{i+1}':v for i,v in enumerate(value['parts'])})
                        out.update(paid_errors=min(value['paid']),wrong_sign=value['sign']!=sign,
                                   size=value['size'],perfect=value['hits']==256)
                        if 'ranks' in value:
                            plan = choices[label]
                            out.update({a:value[a] for a in ('approval','eligibility','law')})
                            out.update(candidates=len(plan['pool']),nodes=plan['graph']['nodes'])
                            out.update(any_approval=any(m[1]==model[1] for _,m in plan['pool']))
                            for key,ids in value['ranks'].items():
                                out[key+'_retained'] += bool(ids)
                                out[key+'_chosen'] += 1 in ids
                            if n==int(label.split('-')[1]):
                                meter.update(plan.get('work',{}))
                        else:
                            out['byte_change'] += value['size']-ref['size']
                            out['edited'] += value['edit'] is not None
                            if label!='cut-16':
                                check(ref['answers']==value['answers'])
                            if label=='restored-16':
                                check(ref['sha']==value['sha'])
                        if n==32 and label.endswith('-16'):
                            early = records['execute16/'+file][0]['scores'][label]
                            check(early['sha']==value['sha'])
                            out['sign_change'] += early['sign']!=value['sign']
                    for label,value in (outputs|base['scores']).items():
                        if label=='live-16':
                            continue
                        effects.setdefault(f'{n}-{label}',[]).append(ref['hits']-value['hits'])
                    for name in ('live-16','extended-16'):
                        actual = (outputs|base['scores'])[name]
                        if n==16 and actual['hits']<256:
                            y = answers(g,k,goals(g))
                            i = next(j for j,u in enumerate(actual['answers']) if u!=y[j])
                            tag = f'{b}-{k}-{name}'
                            w = goals(g)[i]
                            if tag not in witnesses or (len(w),g,i)<(len(witnesses[tag]['word']),witnesses[tag]['group'],witnesses[tag]['index']):
                                witnesses[tag] = dict(group=g,index=i,word=w,target=y[i],choice=actual['answers'][i],
                                                      sha=actual['sha'],sign=actual['sign'])
            r[f'{b}-{k}'] = rows
            for label,values in effects.items():
                check(len(values)==16)
                tests[f'{b}-{k}-{label}'] = dict(delta=values,points=mean(values)*100/256)
        expenses[b] = meter
    half = 100*math.sqrt(2*math.log(2*len(tests)/.05)/16)
    for row in tests.values():
        row.update(lo=max(-100,row['points']-half),hi=min(100,row['points']+half))
    return dict(cells=r,contrasts=tests,half_width=half,work=expenses,first_errors=witnesses)


if __name__=='__main__':
    rows = {**read(HOME,paths),**dataset('adaptive'),**dataset('programs')}
    print(json.dumps(report(rows),sort_keys=True,separators=(',',':')))
