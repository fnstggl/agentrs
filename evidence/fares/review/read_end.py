"""Final recipient choices, joint votes and union diagnostics on development records."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from fares.review import read_world as W
from fares.review.read_guidance import infer,public
from fares.review.read_guided import candidates
from fares.review.read_pool import simple,project,outputs
from fares.review.read_reuse import setup,receive,workload,anchor,CASES
from fares.review.read import score
from fares.review.read_machine import inspect
if __package__:
    from .read_plan import tables,plans,votes,incentive,BUYERS,VOTES
else:
    from read_plan import tables,plans,votes,incentive,BUYERS,VOTES
sha,require=W.sha,W.require


def merge(*fees):
    W.eligible(*fees)
    return dict(cpu=sum(v['cpu'] for v in fees),wall=sum(v['wall'] for v in fees),
                kib=max(v['kib'] for v in fees))


def body(artifact,spec,w,tape,mark,env,stats,*fees):
    require(artifact['prefix']==sha([tape['x'],tape['y']]))
    require(artifact['s']==spec and artifact['work']==w,'projection or source mismatch')
    partial=merge(*fees)
    require(all(artifact['cost'][j]>=v for j,v in partial.items()),'cost floor')
    paths,target=env
    _,p,r=inspect(artifact,tape['x'],paths)
    _,q,_=score(tape,artifact,mark,16,p,r,target,stats)
    return q


def project_check(bank,cost,w):
    model=project(bank,cost,w)
    del w['minimum']
    return model


def pooling(old,row,tape,env,s,tag,stats):
    a,b=[old['arms'][k]['program']for k in ('empty','intact')]
    payload=bytes.fromhex(a['work']['proposals']+b['work']['proposals'])
    proposals=np.frombuffer(payload,'u1').reshape(-1,26)
    x,y=tape['x'],tape['y']
    loss=np.count_nonzero(outputs(proposals,x)!=np.abs(y),axis=1)
    require(loss.tolist()==a['work']['errors']+b['work']['errors'])
    w=dict(proposals=sha(payload),errors=loss.tolist(),ticks=int(np.size(x)*len(proposals)))
    model=project_check(proposals,loss,w)
    chosen=anchor(b['s'][2],tag)
    actual=anchor(s[2],tag)
    sent=set(b['work']['bound'])
    require(row==dict(overlap=len(sent.intersection(actual)),empty=not sent,used=bool(chosen and set(chosen)==sent),
                   missing=not chosen,cold_error=min(a['work']['errors']),biased_error=min(b['work']['errors']),
                   body=row['body'],mark=row['mark']))
    stats.update(union_entries=len(proposals),union_distinct=len(w['subset']),union_ticks=w['ticks'])
    return body(row['body'],model,w,tape,row['mark'],env,stats,a['cost'],b['cost'])


def question(g,h,old,row,state,slot,packet,root,prior,stats):
    result=row['buy']
    original=old['purchase']
    x,y=original['x'][:15],original['y'][:15]
    table=tables(root,prior,h,x,y,slot,packet)
    require(result['table']==table['intact'],'public activation and checkpoint')
    choices=plans(table['intact'],x,y,slot,original['x'][15])
    require(result['choices']==choices,'buyer decisions')
    require(set(choices)==set(result['tapes'])==set(row['programs']))
    W.eligible(result['replay'])
    stats['recipient_pairs']+=1
    stats['base_buy_cpu']+=original['cost']['cpu']
    stats['plan_cpu']+=result['cost']['cpu']
    stats['replay_cpu']+=result['replay']['cpu']
    if packet:
        stats['paired_group_buy']+=1
        stats['same_group_word']+=int(choices['learned']['word']==choices['empty']['word'])
        tested=[r[1]//4 for r in x[3:11]]
        stats['repeat_learned_group']+=int(choices['learned']['route']in tested)
    stats['same_final_word']+=int(choices['learned']['word']==choices['empty']['word'])
    stats['unique_actions']+=len({tuple(c['word'])for c in choices.values()})
    for name,c in choices.items():
        z=result['tapes'][name]
        X=x+[c['word']]
        Y=W.displayed(g,*state,X).tolist()
        cost=merge(original['cost'],result['cost'],z['fee'])
        require(z==dict(x=X,y=Y,fee=z['fee'],cost=cost,ok=W.eligible(cost),orders=16,
                        moves=416,sha=sha([X,Y])),'recipient bill or prefix')
        if name=='fixed':require(X==original['x']and Y==original['y'])
        stats['bought']+=1
        stats['final_cpu']+=z['fee']['cpu']
        stats['max_buy_cpu']=max(stats['max_buy_cpu'],cost['cpu'])
        stats['max_buy_kib']=max(stats['max_buy_kib'],cost['kib'])
        stats['forecast_exact']+=int(c['forecast']==Y[-1])
        stats['purchase_over']+=int(not z['ok'])
        if name!='fixed':
            again=c['route']in {r[1]//4 for r in X[3:11]}
            stats['repeat_'+name]+=int(again)
    return table


def fits(root,prior,h,case,env,old,table,slot,stats):
    dedup={}
    outcomes={}
    anchor0=slot[0]
    for buyer in BUYERS:
        t=case['buy']['tapes'][buyer]
        result=case['programs'][buyer]
        x,y=t['x'],t['y']
        if t['sha'] not in dedup:
            matrix,z=infer(root,prior,h,public(x,y),False,10000,2)
            dedup[t['sha']]=candidates('guide',x,y,matrix,z,simple(x,y),stats)
        bank,cost,_,details=dedup[t['sha']]
        require(result['bank']==details,'guided bank')
        stats['bank_cpu']+=result['make']['cpu']
        stats.update(draws=1,chain_slots=details['work'][0],draw_ticks=details['ticks'])
        names=VOTES if buyer=='learned' else ('cold',)
        require(set(names)==set(result['arms']))
        products={}
        for name in names:
            arm=result['arms'][name]
            weights,info=votes(table,anchor0,name)
            reward=incentive(bank,weights,anchor0)
            w=dict(ticks=0,reward=reward.tolist())
            model=project_check(bank,cost-reward,w)
            work=dict(info=info,weight=weights.tolist(),vote=w)
            value=body(arm['body'],model,work,t,arm['score'],env,stats,
                       result['make'],arm['price'],arm['vote'])
            key=name if buyer=='learned' else buyer
            outcomes[key]=value
            products[name]=arm['body']['sha']
            stats.update(vote_ticks=w['ticks'])
            stats['independent_fit_cpu']+=arm['body']['cost']['cpu']
            stats['head_cpu']+=arm['score']['fee']['cpu']
            stats['goal_cpu']+=arm['score']['execution']['cpu']
            stats['binding_cpu']+=arm['price']['cpu']
            stats['projection_cpu']+=arm['vote']['cpu']
            if name=='intact' and table['intact']['packet']:
                uu=[i for i in range(24) if i not in info['slots']]
                stats['dense_link_effect']+=int(np.any(weights[uu]!=0))
                stats['changed_choice']+=int(products[name]!=products['cold'])
                stats['changed_grade']+=int(value!=outcomes['cold'])
        if buyer=='learned':
            for aa,bb in [('delete','cold'),('restore','intact')]:
                require(products[aa]==products[bb] and outcomes[aa]==outcomes[bb])
        if buyer=='fixed':
            ref=old['arms']['empty']
            require(products['cold']==ref['program']['sha']and value==ref['mark']['q'])
    return outcomes


def stats_by_group(records):
    grouped=defaultdict(list)
    for g,k,mode,result in records:
        grouped[k+' '+mode].append(result)
    summary={}
    for label,items in grouped.items():
        require(len(items)==8)
        names=sorted(items[0])
        data={k:np.array([r[k]for r in items])for k in names}
        effects={}
        contrasts=[('cold','empty'),('cold','fixed'),('cold','uncertain'),('cold','blind'),
                   ('cold','shuffle'),('intact','cold'),('intact','wrong'),('intact','boost'),
                   ('intact','shuffled'),('intact','union')]
        for l,r in contrasts:
            d=data[l]-data[r]
            effects[l+'-'+r]=[int((d>0).sum()),int((d<0).sum()),int((d<-.02).sum())]
        summary[label]=dict(means={k:float(q.mean())for k,q in data.items()},effects=effects)
    return summary


@torch.inference_mode()
def check(root,prior):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tables0=[]
    for name in ('reuse','isolate','question'):
        z=json.loads(gzip.decompress((root/f'{name}.json.gz').read_bytes()))
        require([(r['g']-1000,r['k'])for r in z]==W.CASES)
        tables0.append(z)
    send=W.archive(root,'guided-rival')
    stats=Counter()
    measured=[]
    for old,joined,case,device in zip(*tables0,send,strict=True):
        g,k=case['g'],case['k']
        h=g-W.FIRST-1000
        require(all(set(r['cases'])==set(CASES)for r in (old,joined,case)))
        source=device['arms']['guide']
        packet=bytes(anchor(source['s'][2],0))
        require(case['sender']==old['sender']==source['sha'])
        require(case['predicate']==packet.hex()==old['packet'])
        stats['packet_bytes']+=len(packet)
        require(old['discovery']==source['cost'] and old['bytes']==len(packet))
        for q in ('transfer','acquisition','discovery'):
            W.eligible(old[q])
            stats['sender_'+q+'_cpu']+=old[q]['cpu']
        for mode in CASES:
            record=case['cases'][mode]
            parent=old['cases'][mode]
            slot,s,sign=setup(g,W.world(g-1000,k),mode=='aligned')
            require(slot==parent['binding'])
            receive(parent['purchase'],h,slot,s,sign)
            x,y,gd=workload(g,s,sign)
            require(gd==record['goals']==parent['goals'])
            union=pooling(parent,joined['cases'][mode],parent['purchase'],(x,y),s,slot[0],stats)
            table=question(g,h,parent,record,(s,sign),slot,packet,root,prior,stats)
            q=fits(root,prior,h,record,(x,y),parent,table,slot,stats)
            measured.append([g,k,mode,dict(q,union=union)])
    return dict(stats=stats,summary=stats_by_group(measured),digest=sha(measured))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('fares'))
    p.add_argument('--prior',type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.root,a.prior or a.root.parent/'work'/'.cache'/'fares'/'prior'),
                     separators=(',',':'),sort_keys=True))
