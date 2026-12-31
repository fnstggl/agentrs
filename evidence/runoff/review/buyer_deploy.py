"""Reconstruct locked proposals and executable deployments on the five buyer schedules."""
from collections import Counter,defaultdict
from pathlib import Path
import json,sys
import numpy as np
import torch
from runoff.review import check_flows as f,check_panel as p
from runoff.review import writer_check as writer,writer_infer as net
from runoff.review.practice_check import plan

check=f.check
BUYERS=('delayed','short','blind','scramble','entropy')
DEADLINES=('16','32')


def read(directory,i,key,part):
    name=f'{i:03}.{part}'
    raw=(directory/name).read_bytes()
    record=json.loads(raw)
    check(raw==f.canonical(record)+b'\n','record encoding')
    return p.member({name:record},i,key,part)


def rank(words,menu):
    check(words[:10]==menu[:10] and len(words)==len(menu)==32,'public calibration')
    order=[menu.index(w) for w in words]
    check(sorted(order)==list(range(32)) and order[16:]==sorted(order[16:]),'menu permutation')
    return order


def forecast(tape,choices,order,params,menu_table,total):
    # The model consumes the paid prefix. Only the output mixing table is permuted.
    records=choices['16']['records']
    x,y=tape['x'],tape['y']
    q=records['live']['proposal']
    predictions=q['estimate']
    mapped=[predictions[i] for i in order]
    if params:
        alternate=menu_table.index_select(1,torch.tensor(order))
        for h in (16,32):
            out=net.forward(params['live'],x[:h],y[:h])
            reported=choices[str(h)]['records']['live']['proposal']['estimate']
            chronological=net.estimate(out,alternate)
            discrepancy=max(abs(chronological[i]-reported[j]) for i,j in enumerate(order))
            check(discrepancy<1e-4,'chronological table mismatch')
            total['max_forecast_discrepancy']=max(total['max_forecast_discrepancy'],discrepancy)
            total['reordered_forecasts']+=len(reported)
    wrong=sum((a-b)**2 for a,b in zip(predictions[16:],y[16:],strict=True))
    correct=sum((a-b)**2 for a,b in zip(mapped[16:],y[16:],strict=True))
    return dict(cases=1,unseen=16,correct=correct,unpermuted=wrong,
                displaced=sum(i!=order[i] for i in range(16,32)),
                numerically_changed=sum(i!=j for i,j in zip(mapped[16:],predictions[16:])))


def primary(tape,choices,params,block,base,table,total):
    """Live-only version of the independent review for the four other buyers."""
    x,y=tape['x'],tape['y']
    for h in DEADLINES:
        n=int(h)
        entry=choices[h]
        check(set(entry['records'])=={'live'},'live arm')
        data=entry['records']['live']
        prop=data['proposal']
        writer.candidates('live',params,table,x[:n],y[:n],prop,total)
        choice=writer.selected(data,block[:3200,:n],base[:,:n],y[:n],total)
        expected={'live_'+k:v for k,v in choice.items()}
        for kind in ('first','tuned'):
            for change,new in writer.rewrites(choice[kind]).items():
                expected['live_'+kind+'_'+change]=new
        check(expected==entry['models'],'live choice or exchange')


def profile_frontier(saved,x,y,total):
    # Verify each measured law minimum against its represented program.
    # This does not prove global optimality or rerun the posterior sampler.
    info=saved['bill']
    losses=info['profile_sse']
    minima=info['profile_minima']
    check(len(losses)==len(minima)==4 and minima[0][0] in f.KINDS[:2] and
          [m[0] for m in minima[1:]]==list(f.KINDS[2:]),'profile laws')
    best=int(np.argmin(losses))
    champion=minima[best]
    if champion[0]=='Flip':
        champion=writer.CONTROLS[0]
    check(saved['models']['profile']==champion,'profile choice')
    responses,_=p.paths(minima,x)
    for row,loss,gain in zip(responses,losses,info['profile_coefficients'],strict=True):
        values=row.astype(float)
        beta=(values@y)/max(values@values,1)
        clipped=float(np.clip(abs(beta),.85,1.15))*np.sign(beta)
        check(abs(gain-clipped)<1.e-9 and abs(p.profile(row.tolist(),y)-loss)<1.e-7,'represented profile')
        total['frontier_models']+=1
    if 'decision_head' in info:
        r=p.paths([saved['models']['posterior']],x)[0][0].tolist()
        f.near(f.fit(r,y),info['decision_head'])
        total['posterior_heads']+=1


def rivals(directory,i,key,tape,total):
    local=read(directory,i,key,'local')
    result=read(directory,i,key,'compare')
    joint={}
    for h in DEADLINES:
        n=int(h)
        chosen=read(directory,i,key,h)['chosen']
        check(set(chosen['models'])=={'profile','posterior'} and
              set(local[h]['models'])==set(p.TAGS)|{'pooled'},'conventional controls')
        check(local[h]['prefix']==chosen['prefix'],'same rival prefix')
        profile_frontier(chosen,tape['x'][:n],tape['y'][:n],total)
        merged={k:dict(local[h][k],**chosen[k]) for k in ('models','sha')}
        joint[h]=dict(merged,prefix=chosen['prefix'])
    return local,(joint,result)


def live_checks(receipt,models,total):
    for base in ('live_first','live_tuned'):
        raw,cut,sham,restore=(receipt[base+t] for t in ('','_cut','_sham','_restored'))
        active=bool(models[base][2])
        check(raw==restore and raw['counts']==sham['counts'] and raw['fits']==sham['fits'],'intervention')
        if active:
            check(len({k['sha'] for k in (raw,cut,sham)})==3,'distinct cut and sham bytes')
            total['changed_cut_counts']+=int(raw['counts']!=cut['counts'])
            total['cuts']+=1
        else:
            check(cut==sham==raw,'unlinked controls')
            total['control_noops']+=1


def grade(key,tape,groups,local,truth,gain,total,rows,stats):
    g,law,buyer=key
    x,y=tape['x'],tape['y']
    future=f.goals(g)
    mean=[gain*f.trace(truth,w)[-1] for w in future]
    words=x+future
    unique={}
    deployed=[]
    for j,(locks,receipt) in enumerate(groups):
        check(receipt['truth']==f.sha(mean) and
              set(receipt['steps'])==set(locks)==set(DEADLINES),'goals and stages')
        for h in DEADLINES:
            lock=locks[h]
            check(lock['prefix']==f.sha([x[:int(h)],y[:int(h)]]),'paid lock')
            records=receipt['steps'][h]
            check(set(records)==set(lock['models'])|{'oracle'} and set(lock['sha'])==set(lock['models']),'arms')
            if not j:
                live_checks(records,lock['models'],total)
            for tag,m in dict(lock['models'],oracle=f.topology(truth)).items():
                data=f.assemble(m)
                idx=f.sha(data)
                record=records[tag]
                check(len(data)==record['size'] and record['sha']==idx,'deployment')
                if tag=='oracle':
                    check(record==groups[0][1]['steps'][h]['oracle'],'same oracle')
                else:
                    check(idx==lock['sha'][tag],'locked bytes')
                unique[idx]=(data,m)
                deployed.append((j,h,tag,m,record))
    z,trajectories=p.paths([m for data,m in unique.values()],words)
    paid=np.asarray(list(map(len,words)))[:,None]
    valid=np.arange(trajectories.shape[2])<paid
    features={}
    for t,(idx,(data,m)) in enumerate(unique.items()):
        vm=p.machine(data,words)
        check(np.array_equal(vm[valid],trajectories[t][valid]),'D01 state trace')
        features[idx]=z[t].tolist()
        total.update(distinct_case_graphs=1,ticks=int(valid.sum()))
    for j,h,tag,m,rec in deployed:
        values=features[rec['sha']]
        check(rec['counts']==f.sha(values) and
              set(rec['fits'])==(set(DEADLINES) if h=='16' else {'32'}),'terminal counts')
        total['deployed']+=1
        for n,fit in rec['fits'].items():
            p.grade_one(fit,values,y,int(n),gain,mean,total)
            if j and tag=='oracle':
                continue
            name='/'.join((buyer,law,tag,h,n))
            hits,loss=fit['score']
            rows[name].append(hits)
            s=stats[name]
            s.update(cases=1,hits=hits,absolute=loss,solved=int(hits>=116),bytes=rec['size'],
                     gain_error=abs(gain-fit['gain']))
            if law in f.KINDS[3:] and tag!='oracle':
                correct=sum(pair in truth[2] for pair in m[2])
                timed=int(m[0]==law)
                s.update(timing=timed,links=correct,correct_link=timed*correct,complete=int(timed and correct==4),
                         perfect=int(timed and correct==4 and truth[1]==m[1]),
                         same_capacity=sum(a==b for a,b in zip(truth[1],m[1])))
    if local:
        for h in DEADLINES:
            series={tag:features[idx] for tag,idx in local[h]['sha'].items()}
            p.selection(local[h],series,x,y,int(h),total)


def audit(directory,checkpoints,limit=400):
    weights,params=net.load(writer.ROOT,checkpoints)
    menu=plan()
    block,base=writer.panels(menu)
    fixed=torch.tensor(block,dtype=torch.float32)
    counters=Counter()
    rows=defaultdict(list)
    stats=defaultdict(Counter)
    forecast_stats=defaultdict(Counter)
    for i in range(limit):
        buyer=BUYERS[i//80]
        key=[83100+(i%80)//5,f.KINDS[i%5],buyer]
        tape=read(directory,i,key,'paid')
        choices=read(directory,i,key,'learn')
        check(read(directory,i,key,'reset')==dict(paid=f.sha(tape),learn=f.sha(choices)),'replay identity')
        x,y=tape['x'],tape['y']
        order=rank(x,menu)
        check(tape['bill']==f.bill(x) and len(y)==32 and np.isfinite(y).all(),'paid records')
        counters.update(tape['bill'])
        actual=block[:,order]
        controls=base[:,order]
        if i<80:
            writer.writer(dict(weights=weights,choices=choices),weights,params,actual,controls,fixed,x,y,counters)
        else:
            primary(tape,choices,params,actual,controls,fixed,counters)
        report=forecast(tape,choices,order,params,fixed,counters)
        forecast_stats[buyer+'/'+key[1]].update(report)
        groups=[(choices,read(directory,i,key,'score'))]
        local=None
        if i<80:
            local,rival=rivals(directory,i,key,tape,counters)
            groups.append(rival)
        truth,gain=f.draw(*key[:2])
        grade(key,tape,groups,local,truth,gain,counters,rows,stats)
        counters[buyer]+=1
    return counters,rows,stats,forecast_stats


def normalized(row):
    result={name:row[name] for name in ('hits','solved','absolute','gain_error','cases')}
    if 'frozen_curve' in row:
        result['frozen_curve']=row['frozen_curve']
    if 'correct_link' in row:
        result.update(links=row['correct_link'],all_links=row['complete'],exact=row['perfect'],
                      capacities=row['same_capacity'])
    elif 'links' in row:
        result.update({k:row[k] for k in ('links','all_links','exact','capacities')})
    return result


def summary(counters,rows,stats,forecast_stats):
    report=json.loads((writer.ROOT/'buyer_results.json').read_bytes())
    previous=json.loads((writer.ROOT/'writer_results.json').read_bytes())
    for key,points in rows.items():
        check(len(points)==16,'unit coverage')
        if key.endswith('/16'):
            frozen=rows[key[:-2]+'32']
            first=sum(x>=116 for x in points)
            later=sum(x<116<=y for x,y in zip(points,frozen))
            stats[key]['frozen_curve']=dict(first=first,later=later,capped=512-16*first,censored=16-first-later)
    timing_mismatch=0
    for key,record in previous['totals'].items():
        if not key.startswith('fresh/'):
            continue
        new=key.replace('fresh/','coverage/')
        rows[new]=previous['scores'][key]
        stats[new]=record
        check(report['totals'][new]==record,'original coverage fields')
        timing_mismatch+=int('correct_link' in record and record['correct_link']!=record['links'])
    check(rows==report['scores'],'every score trajectory')
    comparable={k:normalized(v) for k,v in stats.items()}
    for k,v in report['totals'].items():
        if not k.startswith('coverage/'):
            check(comparable[k]==v,'new buyer fields')
    check(comparable=={k:normalized(v) for k,v in report['totals'].items()},'all comparable grades')
    covered={k:{name:v[name] for name in ('links','all_links','exact','capacities')}
             for k,v in comparable.items() if k.startswith('coverage/') and 'links' in v}
    essential={}
    for key,t in comparable.items():
        buyer,law,tag,source,deadline=key.split('/')
        if law not in ('Direct','Transit'):
            continue
        if tag not in ('live_first','live_tuned','live_tuned_cut','profile','posterior','pooled','solo_tuned'):
            continue
        essential.setdefault('/'.join((buyer,law,tag)),{})[source+'/'+deadline]=[t['hits'],t['links'],t['all_links']]
    return dict(coverage_structural=len(covered),coverage_normalized=f.sha(covered),
                work=counters,weights='independent_forward' in counters,histories=len(rows),
                raw_vs_timed_coverage=timing_mismatch,hit_hash=f.sha(rows),result_hash=f.sha(comparable),
                forecast={k:v for k,v in forecast_stats.items() if k.split('/')[1] in f.KINDS[3:]},
                focus=essential)


if __name__=='__main__':
    output=audit(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else None)
    print(f.canonical(summary(*output)).decode())
