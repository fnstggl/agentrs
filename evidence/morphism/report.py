"""Recompute all diagnostic contrasts, keeping time and acquisition separate."""
import json
from collections import Counter
import numpy as np
from lab.graph import check
from rheology.report import inference
from .diagnose import read
from .summary import work

KINDS=('compound','nested','keep','relabel')
BUYERS=('original','active','zero','public')


def data(key):
    if key=='completion':
        rows=[r for m in read('complete') for r in m['cases']]
    elif key=='transfer':
        rows=read('transfer')
    else:
        rows=[r for h in range(8) for r in read(f'probe-{h}-{key}')]
        check(all(r['buyer']==key for r in rows))
    check([(r['group'],r['case'],r['kind']) for r in rows]==
           [(h,i,k) for h in range(8) for i in range(16) for k in KINDS])
    return rows


def calibration(panel):
    e=[e for r in panel for e in r['purchase']['events']]
    check(len(e)==512)
    count=Counter()
    for entry in e:
        f=entry['forecast']
        y=Counter(f['reply'])
        den=f['retained']
        prob=entry['match']/den
        top=max(y.values())/den
        count.update(fallback=int(f['short']==0),truncated=int(den<f['unique']),
                     excluded=int(prob==0),modal=int(prob==top),
                     purchase_probability=prob/len(e),confidence=top/len(e),
                     brier=(1.-2*prob+sum((c/den)**2 for c in y.values()))/len(e))
    return count


def delta(a,b):
    return ((a-b)/4**9).reshape(8,16).mean(1)


def vote_stats(name,panel):
    if name=='transfer':
        return {k:sum(r['routes'][k]['matched']>0 for r in panel)
                for k in panel[0]['routes']}
    if name=='completion':
        return dict(covered=sum(bool(r['hits']['live']) for r in panel))
    return calibration(panel) if name!='original' else {}


def shared():
    from lab import dialogue
    out=[]
    for h in range(8):
        for row in read(f'panel-{h}'):
            counts=Counter()
            advances=[]
            used=set()
            for turn,event in enumerate(row['buyer']['events']):
                if turn%2==0:
                    models,visits=dialogue.explain(row['base'],row['paid'][:8+turn],counts)
                tape=row['tape']*100+turn
                dialogue.offers(models,visits,used,tape,counts)
                if event['j']==-1:
                    counts['probe_steps']+=144
                used.add(tuple(event['w']))
                if turn in (3,7):
                    advances.append(counts['steps']+counts['pair_edges']+counts['probe_steps'])
            out.append(advances)
    return out


def bills(key,rows,common):
    cpu=sum(r['cpu'] for r in rows)
    if key=='completion':
        return dict(cpu=cpu,prior=sum(h['stats']['cpu'] for h in read('complete')))
    wall=sum(r['wall'] for r in rows)
    if key=='transfer':
        return dict(cpu=cpu,wall=wall,recipient_steps=sum(r['bill']['steps'] for r in rows),
                    vote={mode:sum(sum(r['routes'][mode]['vote']['cost'].values()) for r in rows)
                          for mode in rows[0]['routes']},
                    tests={m:sum(r['routes'][m]['tested'] for r in rows) for m in rows[0]['routes']},
                    discovery='active purchases plus live interpreter',bytes_per_template=9,
                    commands=sum(sum(len(w) for w,y in r['paid']) for r in rows),
                    readings=sum(sum(len(y) for w,y in r['paid']) for r in rows))
    bill=[work(r) for r in rows]
    for record in bill:
        for suffix in ('','32'):
            if 'wide_vote'+suffix in record:
                record['wide_vote'+suffix]+=record['wide'+suffix]
        for tag in ('reopen','repeat','omit'):
            if tag in record:
                record[tag]+=record['live']
    peak={k:max(j[k] for j in bill) for k in bill[0]}
    choices=[(part+r['purchase']['steps'] if r['purchase'] else all_turns)
             for (part,all_turns),r in zip(common,rows,strict=True)]
    screen=[c+s['live'] for c,s in zip(choices,bill,strict=True)]
    return dict(cpu=cpu,wall=wall,peak=max(r['peak'] for r in rows),peaks=peak,
             buyer_cpu=sum(r['buying_cpu'] or 0 for r in rows),
             replay=sum(r['audit']['cpu'] for r in rows if r['audit']),
             peak_purchase=max(choices,default=0),total_purchase=sum(choices),
             total_live=sum(r['bills']['live']['cpu'] for r in rows),
             limited_screen=max(screen),excess=sum(j>10**7 for j in screen),
             commands_per_panel=512*200,lights_per_panel=512*232)


def report():
    table,forecasts,paired,measures={},{},{},{}
    results={}
    common=shared()
    for name in (*BUYERS,'completion','transfer'):
        records=data(name)
        measures[name]=bills(name,records,common)
        for k in KINDS:
            panel=[r for r in records if r['kind']==k]
            forecasts[name+'/'+k]=vote_stats(name,panel)
            for cap in (['12'] if name=='transfer' else ['16','32']):
                def endpoint(r):
                    if name=='completion':
                        return r['caps'][cap]
                    if name=='transfer':
                        return r['results']
                    return r['results'][cap]
                cols=endpoint(panel[0]).keys()
                check(all(endpoint(r).keys()==cols for r in panel))
                root='/'.join((name,k,cap))
                values={a:np.array([endpoint(r)[a]['correct'] for r in panel]) for a in cols}
                results[name,k,cap]=values
                table[root]={a:[round(100*v.mean().item()/4**9,6),
                              sum(endpoint(r)[a]['exact'] for r in panel)] for a,v in values.items()}
                live=dict(transfer='intact',completion='live_learned').get(name,'live')
                for a,v in values.items():
                    if a not in (live,'identity','restore','restored','reference'):
                        paired[root+'/'+a]=delta(values[live],v)
                if name=='transfer':
                    paired[root+'/misleading-deleted']=delta(values['misleading'],values['deleted'])
                if name in BUYERS:
                    paired[root+'/sham-cut']=delta(values['sham'],values['cut'])
    for k in KINDS:
        for cap in ('16','32'):
            a=results['active',k,cap]
            for b in ('original','zero','public'):
                c=results[b,k,cap]
                for arm in sorted(a.keys()&c.keys()-{'identity','restore','reference','sham'}):
                    paired['/'.join(['buyers',k,cap,b,arm])]=delta(a[arm],c[arm])
    return dict(tables=table,costs=measures,calibration=forecasts,contrasts=len(paired),
                bounds=inference(paired))


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,separators=(',',':')))
