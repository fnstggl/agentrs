"""Independent closing-diagnostic audit using the recorded neural proposals."""
import base64
from collections import Counter,defaultdict
from itertools import combinations,product
import json
import lzma
from math import log,sqrt
from pathlib import Path
from random import Random
import sys

import numpy as np

from runoff.review import check_flows as f
from runoff.review import check_panel as p

check=f.check
LAWS=('Direct','Transit')
PHASES=('buy','choose','grade')
REV=('early','frozen','revision','rebuild','replay','neutral')
TRANS=('intact','wrong','restored','deleted','empty')
CONTROLS=[['Keep',[],[]],['Local',[],[]]]
ORDER=[*product(range(84100,84116),LAWS,(0,1)),
       *product(range(85100,85116),LAWS,('related','misleading'))]


def archive(root):
    m=json.loads((root/'manifest.json').read_bytes())
    pieces=[]
    for i,d in enumerate(m['pieces']):
        raw=(root/f'{i}.xz.b64').read_bytes()
        check(f.sha(raw)==d,'piece')
        pieces.append(base64.b64decode(raw))
    data=lzma.decompress(b''.join(pieces))
    rows=json.loads(data)
    check(len(data)==m['size'] and f.sha(data)==m['sha'] and m['files']==len(rows)
          and f.canonical(rows)==data,'archive identity')
    return rows,m['sha']


def member(rows,index,phase,ix):
    r=rows[f'{index:03}.{phase}']
    check(r['ix']==list(ix) and f.sha(r['data'])==r['sha'],'record identity')
    check(r['cpu']>=0 and r['wall']>=0 and r['peak']>0,'resources')
    return r['data']


def schedule():
    lines=[[4],[22]]+[[18*i+17]*6 for i in range(8)]
    for j in range(7):
        p=[0]+[1+(i-j)%7 for i in range(7)]
        for a,b in zip(p[:4],p[::-1][:4]):
            lines.append([18*a+17,18*b+17]*3)
    return lines[:32]


def edge_table():
    # Conservation on homogeneous dry solos and alternating full inputs.
    e=np.arange(3200)
    pair,sub=np.divmod(e,25)
    k,uv=np.divmod(pair,64)
    a,b=np.divmod(uv,8)
    h,t=2+sub//5,2+sub%5
    lines=schedule()
    z=np.zeros((3200,32))
    for j,w in enumerate(lines[2:],2):
        u,v=w[0]//18,w[1]//18
        if u==v:
            z[:,j]=(38-6*k-h-t)*(a==u)+(43-t)*(b==u)
        else:
            first=(a==u)|(a==v)
            second=(b==u)|(b==v)
            z[:,j]=(16-h-t-4*k*(a==v))*first+(20-t)*second
            z[:,j]+=(t+3+k*np.where(a==u,1,-1))*first*second
    return z,np.array([[2,2]+[48]*30,[0,0]+[39]*8+[32]*22],float)


def identify(ix):
    g,k,r=ix
    if g<85100:
        model,sign=f.draw(g,k)
        early={frozenset((w[0]//18,w[1]//18)) for w in schedule()[10:16]}
        late={frozenset((w[0]//18,w[1]//18)) for w in schedule()[16:]}
        rng=Random(g+1000000)
        while True:
            a,b,x,y,u,v,i,j=rng.sample(range(8),8)
            cross={frozenset(t) for t in product((a,b),(x,y))}
            if not early.intersection(cross) and late.intersection(cross):
                break
        model[1][y]=model[1][x]
        model[2]=[[a,(x,y)[r]],[b,(y,x)[r]],[u,v],[i,j]]
        return model,sign
    donor,original=f.draw(g-2000,k)
    actual=k if r=='related' else LAWS[1-LAWS.index(k)]
    m,s=f.draw(g,actual)
    if r=='related':
        for i,j in zip(m[2][0],min(donor[2])):
            m[1][i]=donor[1][j]
    return m,(-abs(s) if original>0 else abs(s))


def validate_tapes(ix,rows,spec,rate,charges):
    g,_,arm=ix
    revision=g<85100
    plans={'main':schedule() if revision else schedule()[:12]}
    if revision:
        plans['neutral']=schedule()[:16]+[[0]*6 for _ in range(16)]
    check(set(plans)==set(rows),'replica set')
    for tag,x in plans.items():
        expected=f.measurements(spec,rate,g,x)
        r=rows[tag]
        check(x==r['x'] and f.canonical(expected)==f.canonical(r['y']),'observed history')
        check(f.bill(x)==r['bill'],'paid charges')
        charges['revision' if revision else arm].update(r['bill'])


def decode(codes,ordered=False):
    check(len(codes)==4 and all(type(q) is int and 0<=q<3200 for q in codes),'codes')
    law=codes[0]//1600
    cap=[0]*8
    pairs=[]
    for r in codes:
        check(r//1600==law,'coherent timing')
        x,t=divmod(r%1600,25)
        i,j=divmod(x,8)
        pairs.append([i,j])
        cap[i],cap[j]=2+t//5,2+t%5
    check(not ordered or sorted(pairs)==pairs,'source order')
    return f.topology([LAWS[law],cap,pairs])


def validate_codes(codes):
    check(len(codes)==len(set(map(tuple,codes)))==32,'beam cardinality')
    for q in codes:
        decode(q,True)


def profile(z,y):
    # The stored selection hashes include every last binary64 bit.
    # Independently check the expanded quadratic against explicit residuals.
    xy=z@y
    h=np.einsum('...i,...i->...',z,z)
    gain=np.where(xy<0,-1.,1.)*np.clip(abs(xy)/np.maximum(h,1),.85,1.15)
    expanded=y@y-2*gain*xy+gain*gain*h
    residual=((gain[...,None]*z-y)**2).sum(axis=-1)
    check(np.max(abs(expanded-residual))<1.e-8,'cost identity')
    return expanded


def replay_sweeps(codes,edge,y,fixed):
    slots=np.array(codes,copy=True)
    # Score the full legal grid for each *recorded* coordinate sweep.
    for _ in range(3):
        for j in range(int(fixed),4):
            candidates=25*(slots[:,j,None]//25)+np.arange(25)
            rest=edge[np.delete(slots,j,axis=1)].sum(axis=1)
            v=profile(edge[candidates]+rest[:,None,:],y)
            best=v.argmin(axis=1)
            slots[:,j]=candidates[np.arange(32),best]
    return slots,profile(edge[slots].sum(axis=1),y)


def selected(lock,edge,base,replies,bills):
    codes=lock['codes']
    validate_codes(codes)
    y=np.asarray(replies)
    old=profile(edge[np.array(codes)].sum(axis=1),y)
    controls=profile(base,y)
    changed,final=replay_sweeps(codes,edge,y,False)
    verify=int(np.argmin(np.r_[controls,final]))
    picks=dict(guard=int(np.argmin(np.r_[controls,old[:1]])),
               best=int(np.argmin(np.r_[controls,old])),tuned=verify)
    count=32*(2+4*3*25)+2
    witness=dict(tested=count,selections=picks,initial=old.tolist(),control=controls.tolist(),
                 after=changed.tolist(),final=final.tolist())
    chosen=CONTROLS[verify] if verify<2 else decode(changed[verify-2].tolist())
    check(lock['choice']==verify and lock['model']==chosen and lock['work']==count,'sweep')
    check(f.sha(witness)==lock['trace'],'sweep digest')
    bills['revision_tested']+=count


def revision(record,chosen,edge,base,bills,stats):
    x,y=record['main']['x'],record['main']['y']
    saved=chosen['checkpoint']
    early=saved['early']
    check(saved['prefix']==f.sha([x[:16],y[:16]]) and len(bytes.fromhex(saved['state']))==32,'16 lock')
    locks=chosen['locks']
    check(set(locks)==set(REV[1:]),'late arms')
    check(locks['frozen']=={k:early[k] for k in ('model','sha')},'frozen bytes')
    old=early['codes']
    new=locks['rebuild']['codes']
    selected(early,edge[:,:16],base[:,:16],y[:16],bills)
    check(old==locks['neutral']['codes']==locks['replay']['codes'],'negative beams')
    for name in ('rebuild','revision'):
        selected(locks[name],edge,base,y,bills)
    for name,replies,aux in [('neutral',record['neutral']['y'],np.zeros_like),
                             ('replay',y[:16]*2,np.copy)]:
        def duplicate(a):
            return np.hstack((a[:,:16],aux(a[:,:16])))
        selected(locks[name],duplicate(edge),duplicate(base),replies,bills)
    appended=[r for r in new if r not in old[:16]][:16]
    item=locks['revision']
    check(item['codes']==old[:16]+appended,'split')
    def wiring(row):
        return tuple(t//25 for t in row)
    stats['tentative_repeats']+=sum(v in old for v in appended)
    stats['wiring_repeats']+=sum(wiring(v) in set(map(wiring,old)) for v in appended)
    stats['same_as_rebuild']+=item['sha']==locks['rebuild']['sha']
    stats['same_as_early']+=item['sha']==early['sha']
    stats['old_wins']+=2<=item['choice']<18
    stats['added_wins']+=item['choice']>=18
    def edge_signature(model):
        if model[0] not in LAWS:
            return None
        return tuple(64*LAWS.index(model[0])+8*u+v for u,v in model[2])
    for tag in ('revision','rebuild'):
        stats[tag+'_wiring_already_in_16']+=edge_signature(locks[tag]['model']) in set(map(wiring,old))
    if item['choice']>=18:
        v=item['codes'][item['choice']-2]
        stats['selected_unseen_wiring']+=wiring(v) not in set(map(wiring,old))
    for key in ('neutral','replay'):
        stats[key+'_changed']+=locks[key]['sha']!=early['sha']
    return dict(locks,early=early)


def packet_of(m):
    check(m[0] in LAWS,'packet donor grammar')
    count=17 if m[0]=='Direct' else 19
    ops=json.loads(f.assemble(m))['nodes'][3:3+count]
    slots=0
    for op in ops:
        if op[:2]==['gather',0]:
            op[2]={'slot':slots}
            slots+=1
    check(slots==2 and len(f.canonical(ops))<=768,'slot count and packet length')
    return f.canonical(ops).ljust(768,b' ')


def payload(m):
    i,j=m[2][0]
    return m[0],m[1][i],m[1][j]


def packet_control(m):
    k,c,pairs=m
    cap=c[:]
    for i in pairs[0]:
        cap[i]=2+((cap[i]-2)+1)%5
    return [k,cap,pairs]


def donor(composition,g,k):
    ix=[g-2000,k,'coverage']
    i=5*(g-85100)+f.KINDS.index(k)
    rec=member(composition,i,'export',ix)['choices']['16']
    tape=member(composition,i,'paid',ix)
    src,a=f.draw(*ix[:2])
    check(tape['x']==schedule() and tape['y']==f.measurements(src,a,ix[0],schedule()),'donor data')
    check(rec['prefix']==f.sha([tape['x'][:16],tape['y'][:16]]),'donor prefix')
    m=rec['models']['live_tuned']
    check(m==f.topology(m) and sorted(m[2])==m[2] and
          f.sha(f.assemble(m))==rec['sha']['live_tuned'],'donor execution')
    return m,src


def transport(lock,codes,edge,base,y,packet,fragment,bills):
    uses=packet is not None
    control=profile(base,y)
    losses=control.tolist()
    models=CONTROLS.copy()
    for first in range(4):
        v=np.asarray(codes)[:,[first]+[j for j in range(4) if j!=first]].copy()
        if uses:
            law,a,b=payload(fragment)
            v=1600*LAWS.index(law)+v%1600
            v[:,0]=v[:,0]//25*25+(a-2)*5+(b-2)
        after,cost=replay_sweeps(v,edge,y,uses)
        models.extend(decode(q) for q in after.tolist())
        losses.extend(cost.tolist())
    best=int(np.argmin(losses))
    tested=2+32*4*(1+3*25*(4-int(uses)))
    check(lock['which']==best and models[best]==lock['model'] and
          lock['tested']==tested and lock['choices']==len(models)==130,'placement')
    check(f.sha([models,losses])==lock['assignment'] and lock['score']==losses[best],'ranking')
    check(lock['fragment']==(f.sha(packet) if uses else None)
          and lock['sent']==768*int(uses) and lock['active']==(uses and best>=2),'transport receipt')
    if lock['active']:
        check(packet_of(models[best])==packet and payload(models[best])==payload(fragment),'materialized nodes')
    bills['transfer_tested']+=tested
    bills['transfer_bytes']+=lock['sent']


def alternative_bindings(spec,x):
    # A change of destinations coupled to source capacity adjustments
    # can preserve all source and sink solo means. Check the three
    # destination swaps against the existing recipient measurements.
    k,c,links=spec
    ref=[f.trace(spec,w)[-1] for w in x]
    i,j=links[0]
    alternatives=[]
    for b in range(1,4):
        a=0
        next_links=[v[:] for v in links]
        next_links[a][1],next_links[b][1]=next_links[b][1],next_links[a][1]
        cap=c[:]
        for (u,v),(_,t) in zip(links,next_links):
            cap[u]=c[u]+c[v]-c[t]
        if min(cap)<2 or max(cap)>6:
            continue
        possible=[p for p in next_links if p!=[i,j] and [cap[t] for t in p]==[c[i],c[j]]]
        if possible and [f.trace([k,cap,next_links],w)[-1] for w in x]==ref:
            first=possible[0]
            alternatives.append(dict(cap=cap,links=[first]+[q for q in next_links if q!=first],
                                     location=first))
    return alternatives


def transmission(ix,spec,record,chosen,edge,base,composition,bills,stats):
    g,k,arm=ix
    x,y=record['main']['x'],record['main']['y']
    m,src=donor(composition,g,k)
    new=packet_control(m)
    intact,wrong=map(packet_of,(m,new))
    check(intact!=wrong and chosen['packet'].encode()==intact.rstrip(),'donor fragment')
    check(len(json.loads(intact))==len(json.loads(wrong)),'matched graph work')
    prop=chosen['proposal']
    check(prop['prefix']==f.sha([x,y]) and len(bytes.fromhex(prop['state']))==32,'transfer prefix')
    check(prop['score']==sorted(prop['score'],reverse=True) and prop['timings']==64 and
          [(r['tested'],r['survived']) for r in prop['binding']]==
          [(14,14),(140,32),(192,32),(64,32)],'beam')
    validate_codes(prop['codes'])
    locks=chosen['locks']
    check(set(locks)==set(TRANS) and locks['restored']==locks['intact']
          and locks['deleted']==locks['empty'],'transfer locks')
    for tag in TRANS:
        code,fragment=(None,None) if tag in ('deleted','empty') else (
            (wrong,new) if tag=='wrong' else (intact,m))
        transport(locks[tag],prop['codes'],edge[:,:12],base[:,:12],np.asarray(y),code,fragment,bills)
    stats['sent_right_law']+=m[0]==spec[0]
    stats['sent_source_law']+=m[0]==k
    stats['donor_first_edge']+=min(src[2])==m[2][0]
    stats['donor_correct_capacities']+=tuple(src[1][v] for v in min(src[2]))==payload(m)[1:]
    stats['active']+=int(locks['intact']['active'])
    stats['right_first_binding']+=locks['intact']['model'][2][:1]==spec[2][:1]
    stats['right_first_fragment']+=locks['intact']['model'][2][:1]==spec[2][:1] and payload(m)==payload(spec)
    stats['right_fragment_anywhere']+=any(tuple(spec[1][v] for v in p)==payload(m)[1:]
                                           and m[0]==spec[0] for p in spec[2])
    stats['candidate_includes_binding']+=any(spec[2][0] in decode(r)[2] for r in prop['codes'])
    stats['paid_contact']+=any(set(wt//18 for wt in line)==set(spec[2][0]) for line in x[10:])
    if arm=='related':
        check(tuple(src[1][v] for v in min(src[2]))==payload(spec)[1:],'actual inheritance')
        alt=alternative_bindings(spec,x)
        stats['other_bindings']+=bool(alt)
        stats['sensor_aliases']+=len(alt)
        return locks,(alt[0] if alt else None)
    return locks,None


def grade(ix,spec,rate,record,locks,report,total):
    words=f.goals(ix[0])
    truth=[rate*f.trace(spec,w)[-1] for w in words]
    check(len(set(map(tuple,words)))==128 and report['truth']==f.sha(truth),'fixed goals')
    rows=report['rows']
    check(set(locks)==set(rows),'arms')
    if 'intact' in rows:
        check(rows['intact']==rows['restored'] and rows['deleted']==rows['empty'],'restored outputs')
    main=record['main']
    results={}
    for tag,lock in locks.items():
        raw=f.assemble(lock['model'])
        check(f.sha(raw)==lock['sha'] and len(raw)==rows[tag]['bytes'],'execution lock')
        x,y=main['x'],main['y']
        if tag=='early':
            x,y=x[:16],y[:16]
        if tag=='replay':
            x,y=x[:16]*2,y[:16]*2
        if tag=='neutral':
            x,y=record['neutral']['x'],record['neutral']['y']
        trajectories=p.machine(raw,x+words)
        for j,w in enumerate(x+words):
            check(trajectories[j,:len(w)].tolist()==f.trace(lock['model'],w),'step history')
            total['steps']+=len(w)
        z=trajectories[np.arange(len(x+words)),np.asarray(list(map(len,x+words)))-1].tolist()
        rec=rows[tag]
        check(rec['counts']==f.sha(z),'counts')
        slope=f.fit(z[:len(x)],y)
        f.near(slope,rec['gain'])
        goal=z[len(x):]
        check(rec['predictions']==f.sha([rec['gain']*v for v in goal]),'mean addresses')
        hit,error=f.score(goal,slope,truth)
        check(hit==rec['score'][0] and abs(error-rec['score'][1])<1.e-8,'score')
        results[tag]=hit
        total['refits']+=1
    return results


def pair_evidence(ix,first,other,stats):
    model0,rate0,a,ca,ra=first
    model1,rate1,b,cb,rb=other
    check(rate0==rate1 and model0[:2]==model1[:2],'same sensor and capacities')
    check(model0[2][2:]==model1[2][2:] and model0[2][0][1]==model1[2][1][1] and
          model0[2][1][1]==model1[2][0][1] and model0[2]!=model1[2],'edge swap')
    check(ca['checkpoint']==cb['checkpoint'] and a['neutral']==b['neutral'],'prefix identity')
    for tag in ('neutral','replay','frozen'):
        check(ca['locks'][tag]==cb['locks'][tag],'negative control')
    x=a['main']['x']
    y0,y1=a['main']['y'],b['main']['y']
    gaps=[abs(rate0*f.trace(model0,w)[-1]-rate1*f.trace(model1,w)[-1]) for w in x]
    check(y0[:16]==y1[:16] and not any(gaps[:16]) and max(gaps[16:])>4,'late separation')
    for d,u,v in zip(gaps,y0,y1):
        f.near(d,abs(u-v))
    for tag in REV:
        choices=[c['checkpoint']['early'] if tag=='early' else c['locks'][tag] for c in (ca,cb)]
        def correct(actual,candidate):
            return set(map(tuple,actual[2][:2]))<=set(map(tuple,candidate[2]))
        stats[tag+'_both_edges']+=sum(correct(src,v['model']) for src,v in zip((model0,model1),choices))
        stats[tag+'_pair_resolved']+=all(correct(src,v['model']) for src,v in zip((model0,model1),choices))
        stats[tag+'_different_outputs']+=ra['rows'][tag]['predictions']!=rb['rows'][tag]['predictions']
    return dict(key=ix[0],kind=ix[1],first=1+next(i for i,d in enumerate(gaps) if d),gap=max(gaps))


def run(root):
    data,checksum=archive(root/'closing')
    exports,identity=archive(root/'composition')
    check(set(data)=={f'{i:03}.{s}' for i,s in product(range(128),PHASES)},'diagnostic count')
    check(set(exports)=={f'{j:03}.{t}' for j in range(120) for t in
         (('paid','local','16','32','cold','full') if j<80 else ())+('export','score','replay')},
          'composition records')
    edge,base=edge_table()
    counters=Counter()
    observations=defaultdict(Counter)
    billing=defaultdict(Counter)
    tested=Counter()
    groups=defaultdict(list)
    compiled=defaultdict(Counter)
    gaps=[]
    aliases=[]
    for i,ix in enumerate(ORDER):
        g,k,s=ix
        name='revision' if i<64 else s
        label=name+'/'+k
        record,chosen,report=[member(data,i,q,ix) for q in PHASES]
        spec,rate=identify(ix)
        validate_tapes(ix,record,spec,rate,billing)
        stats=observations[label]
        if i<64:
            locks=revision(record,chosen,edge,base,counters,stats)
            obs=spec,rate,record,chosen,report
            if s==0:
                first=obs
            else:
                gaps.append(pair_evidence(ix,first,obs,stats))
        else:
            locks,witness=transmission(ix,spec,record,chosen,edge,base,exports,counters,stats)
            if witness:
                m=[k,witness['cap'],witness['links']]
                check(payload(m)==payload(spec) and spec[2][0] not in m[2],'alternative location')
                before=record['main']['x']
                check(f.measurements(m,rate,g,before)==record['main']['y'],'identical paid transcript')
                dif=[abs(rate*(f.trace(m,w)[-1]-f.trace(spec,w)[-1])) for w in f.goals(g)]
                witness['different']=sum(v>0 for v in dif)
                witness['disjoint_tolerances']=sum(v>4 for v in dif)
                stats['alternative_disjoint']+=witness['disjoint_tolerances']
                aliases.append([g,k,witness])
        scores=grade(ix,spec,rate,record,locks,report,counters)
        for tag,hit in scores.items():
            address=label+'/'+tag
            v=locks[tag]
            tested[address]+=v.get('tested',v.get('work',0))
            groups[address].append(hit)
            z=compiled[address]
            z.update(hits=hit,absolute=report['rows'][tag]['score'][1],solved=int(hit>=116),
                     active=int(v.get('active',False)),sent=v.get('sent',0),tested=v.get('tested',0))
            if i<64 and tag not in ('early','frozen'):
                z['changed']+=int(v['sha']!=locks['early']['sha'])
        if i>=64:
            stats['same_deployed_length']+=report['rows']['intact']['bytes']==report['rows']['wrong']['bytes']
            for t in ('empty','wrong'):
                d=scores['intact']-scores[t]
                stats['intact_minus_'+t]+=d
                stats['wins_over_'+t]+=d>0
                stats['losses_to_'+t]+=d<0
    for tag,z in list(groups.items()):
        if tag.startswith('revision/'):
            groups[tag]=[a+b for a,b in zip(z[::2],z[1::2])]
        check(len(groups[tag])==16,'group count')
    endpoints=json.loads((root/'endpoints.json').read_bytes())
    corrected=json.loads((root/'workload.json').read_bytes())
    check(compiled==endpoints['outcomes'] and groups==endpoints['by_group'],'posted results')
    check(gaps==endpoints['gaps'],'separations')
    for k,charges in billing.items():
        check(charges==endpoints['billing'][k+'/paid'],'charge summary')
    repairs=sorted(key for key in compiled if tested[key]!=compiled[key]['tested'])
    check(repairs==corrected['corrected'] and len(repairs)==10 and all(
        tested[key]==309312 and key.startswith('revision/') for key in repairs),'work correction')
    check(tested==corrected['tested'] and sum(tested.values())==corrected['totals']==13579520,'work')
    check(counters['revision_tested']+counters['transfer_tested']==13579520,'selection tests')
    family=2*len(list(combinations(REV,2)))+4*len(list(combinations(TRANS,2)))
    radius=sqrt(2*log(2*family/.05)/16)
    check(endpoints['contrasts']==family and endpoints['radius']==radius,'joint interval')
    return dict(panel=checksum,composition=identity,arithmetic=counters,groups=f.sha(groups),
                summaries=observations,billing=billing,work_total=sum(tested.values()),
                min_late_difference=min(g['gap'] for g in gaps),contrasts=family,radius=radius,
                alternative_bindings=aliases)


if __name__=='__main__':
    print(f.canonical(run(Path(sys.argv[1]) if len(sys.argv)>1 else Path('runoff'))).decode())
