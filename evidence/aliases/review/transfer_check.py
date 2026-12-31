"""Public transfer audit from paid editor tapes. No host, buyer or scorer calls."""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
from math import log,sqrt,comb
import gzip
import json
import sys
import numpy as np
from lab.aliases import build
from aliases.review import pool_audit as prior, pool_probe_check as buy
from aliases.review import verify_projection as vp
from aliases.review import verify_written as wr
from aliases.review import reference as r

p,v=vp.p,vp.p.v
check=r.check
MODES=vp.l.LAWS
KINDS=MODES[2:]
ARMS=('none','deleted','intact','wrong','restored','role')
COHORT=('related','misleading')


def archive(root,name):
    q=gzip.decompress((root/(name+'.json.gz')).read_bytes())
    data=json.loads(q)
    check(q==r.canonical(data),'noncanonical')
    return data


def rotated(word,amount):
    remap=lambda x:(x+amount)%4
    out=[]
    for t in word:
        z=[remap(t[0]),*t[1:]]
        if len(t)==3:
            z[1]=remap(t[1])
        out.append(z)
    return out


def clean(spec,words,rotation=0):
    y=[]
    for w in words:
        path,answer=r.inspect(spec,w)
        if rotation:
            shifted,result=r.inspect(spec,rotated(w,rotation))
            check(result==answer and shifted==[x[-rotation:]+x[:-rotation] for x in path],
                  'rotation does not commute')
        y.append(answer)
    return y


def check_tape(tape,spec,group,rotation=0):
    x,y=tape['x'],tape['y']
    check(x[:2]==v.OPEN and len(x)==len(y) and all(type(b) is int and b in (0,1) for b in y),'tape')
    base=clean(spec,x,rotation)
    rng=Random(group+610000)
    noisy=[u^(rng.random()<1/16) for u in base]
    check(y==noisy,'response')
    return sum(m!=n for m,n in zip(base,y,strict=True))


def piece(raw):
    graph=json.loads(raw)
    if len(graph['initial'])==4:
        return []
    nodes=graph['nodes']
    writes=[i for i,n in enumerate(nodes) if n[0]=='write' and n[1]>=6]
    check([nodes[i][1] for i in writes]==[6,7,8,9],'fragment writes')
    # Use the beginning of the first mask update after the address stride.
    i,=[i for i,z in enumerate(nodes) if z==['affine',9,16,0]]
    check(nodes[75]==['compare',74,2] and nodes[i+1]==['combine',i,76],'fragment interface')
    return nodes[i+1:writes[-1]+1]


def compiled(k,weights,pad):
    # Compare each graft to an assembly with no external graph data at all.
    spec=MODES[k]
    if k<2:
        return build(spec).dump().encode()
    g=json.loads(build(spec,weights=weights).dump())
    if pad:
        nodes=g['nodes']
        nodes[33]=['constant',6320+weights[0]-36*16384]
        nodes[74]=['gather',73,[int(z>6320) for z in range(12641)]]
    return r.canonical(g)


def verify_weights(raw,coef,dynamic,pad):
    if dynamic:
        vm=r.Machine(raw)
        states=np.tile(vm.initial,(4096,1))
        x=np.arange(4096)
        states[:,4]=x%64
        states[:,5]=x//64
        _,_,s=vm.tick(states,np.full(4096,12),73)
        width=6320 if pad else max(1,sum(map(abs,coef)))
        check(np.array_equal(s-width,vp.DESIGN@coef),'affine score on all contexts')


def donor_map(root,models,summary):
    writers=vp.snapshots(models,vp.signatures(root,json.loads((root/'setup-delayed.json').read_bytes())))
    frags=archive(root,'fragments')
    tapes=p.read(root,'tapes','delayed')
    exports=p.read(root,'emitted','delayed')
    joints=[(a,b) for a,b in zip(tapes,exports,strict=True) if a['k'] in KINDS]
    packets={}
    for (t,d),f in zip(joints,frags,strict=True):
        g,k=t['g'],t['k']
        cap=d['caps']['16']
        x,y=[t['data'][z][:16] for z in ('x','y')]
        check((g,k)==(f['g'],f['k']) and cap['prefix']==r.sha([x,y]),'donor lock')
        summary['donor_flips']+=check_tape(dict(x=x,y=y),v.source(g,k),g)
        post=prior.Distribution()
        for w,z in zip(x,y,strict=True):
            post.accept(w,z)
        post.prepare()
        nominal=post.mass.index(max(post.mass))
        if nominal>=2:
            err=post.misses[nominal-2]
            counts=np.bincount(err,minlength=17).tolist()
            masses=[sum(c*15**j for j,c in enumerate(q)) for q in (counts[::-1],counts)]
            sign=int(masses[1]>masses[0])
            check(masses==cap['signs'] and sign==cap['sign'],'donor sign')
            args=[a for w,z in zip(x,y,strict=True) for a in vp.observe(nominal,sign,w,z)]
        else:
            args=[]
        check(post.mass==cap['masses'] and MODES[nominal]==cap['mode'] and args==cap['values'],
              'donor posterior or values')
        design,_=vp.evidence(args)
        check(np.allclose(design,cap['state'],atol=1e-5,rtol=0),'donor sufficient statistics')
        coef=vp.forward(design,writers['live'])
        check(coef==cap['coeff']['live'],'donor forward')
        raw=compiled(nominal,coef,False)
        check(cap['raw']['live'].encode()==raw and cap['programs']['live']==r.sha(raw),'source')
        verify_weights(raw,coef,nominal>=2,False)
        frag=piece(raw)
        if frag:
            support=''.join('01'[z!=0] for z in coef[13:])
            packet=dict(edges=support,nodes=frag)
            check(frag==piece(compiled(nominal,[0]*79,False)),'condition-independent code')
            packets[g,k]=(nominal,packet)
            summary['pair_slots']+=support.count('1')
            summary['nodes_sent_once']+=len(frag)
            summary['bytes_sent_once']+=len(r.canonical(packet))
            summary['donor_matches']+=int(MODES[nominal]==k)
        else:
            packet=None
            packets[g,k]=(None,None)
        check(f['packet']==packet and not p.over(f['cost']),'extracted packet')
    summary['packet_count']=len(packets)
    summary['distinct_node_lists']=len({r.sha(t['nodes']) for i,t in packets.values() if t})
    return packets


def rotate_support(mask):
    directory={frozenset(edge):bit for edge,bit in zip(vp.PAIRS,mask,strict=True)}
    return ''.join(directory[frozenset(((i+1)%12,(j+1)%12))] for i,j in vp.PAIRS)


def choose(cap,who,support,mass,coef):
    # Reconstruct the whole result knowing only a label and a Boolean mask.
    label,payload=who,support
    costs=0
    mask=None
    if cap in ('none','deleted') or payload is None:
        label=None
    elif cap=='role':
        costs=len(r.canonical(dict(mode=who)))
    else:
        mask=payload['edges']
        if cap=='wrong':
            mask=rotate_support(mask)
            check(mask.count('1')==payload['edges'].count('1'),'sham cardinality')
        costs=len(r.canonical({**payload,'edges':mask}))
    scaled=[m*(1+8*(j==label)) for j,m in enumerate(mass)]
    idx=scaled.index(max(scaled))
    terms=coef.get(idx,[]).copy()
    used=idx==label
    if used and mask is not None:
        for j,ch in enumerate(mask,13):
            if ch=='0':
                terms[j]=0
    raw=compiled(idx,terms,True)
    if used and mask is not None:
        check(piece(raw)==payload['nodes'],'graft differs from local code')
    return dict(condition=terms,mode=MODES[idx],raw=raw.decode(),sent=costs,
                used=used,hash=r.sha(raw))


def build_rules():
    triples=vp.l.LOOKUP
    def unpack(t):
        bits,ones=divmod(int(t),4096)
        a,b=[i for i in range(12) if ones>>i&1]
        return triples[a,b,(bits^ones).bit_length()-1]
    keys,index=np.unique(prior.rules(),return_inverse=True)
    ids=np.array(list(map(unpack,keys)),dtype='i4')[index.reshape(-1,4)]
    neg=np.array([1<<z for x,y,z in vp.l.TRIPLES],dtype='i4')[ids].sum(1,dtype='i4')
    return np.ascontiguousarray(ids.T),neg


def purchase(tape,bank,summary):
    post=prior.Distribution()
    for n,(w,y,e) in enumerate(zip(tape['x'],tape['y'],tape['events'],strict=True)):
        if n<2:
            check(e=={},'opening')
        else:
            options,words,form,_,menu=bank[n]
            i=e['offer_index']
            check(e['charged_forms']==89 and e['menu']==menu and e['form']==int(form[i]) and
                  e['code']==options[i].tolist() and np.array_equal(words[i],prior.encode([w])[0]),
                  'menu')
            buy.inspect(post,e,bank[n])
            summary['buyer_choices']+=1
            summary['buyer_vote_cells']+=sum(z['utility_cells'] for z in e['work'])
        post.accept(w,y)
    post.prepare()
    return post


def main(root,models):
    metrics=Counter()
    senders=donor_map(root,models,metrics)
    records=archive(root,'recipients')
    report=archive(root,'transfers')
    terms,masks=build_rules()
    forms=json.loads((root/'shapes.json').read_text())['forms']
    buy.verify(forms)
    menus={n:buy.offers(n,forms) for n in range(2,8)}
    counts=defaultdict(Counter)
    all_scores=defaultdict(list)
    prices=Counter()
    keyset=[(g,k) for g in range(98010,98018) for k in KINDS]
    openings={}
    for (g,k),row,score in zip(keyset,records,report['rows'],strict=True):
        offset=g-98010
        donor=96100+offset
        rotation=1+offset%3
        check((g,k)==(row['g'],row['k'])==(score['g'],score['k']) and
              row['source']==donor and row['rotation']==rotation,'recipient join')
        spec=(k,v.source(g,k)[1],1-v.source(donor,k)[2])
        tape=row['tape']
        x,y=tape['x'],tape['y']
        check(len(x)==8 and r.price(x)==tape['prices'] and
              y[:2]==openings.setdefault(g,y[:2]),'recipient bill')
        prices.update(r.price(x))
        metrics['recipient_flips']+=check_tape(tape,spec,g,rotation)
        post=purchase(tape,menus,metrics)
        check(row['mass']==post.mass,'masses')
        coeff={i:vp.integer(320*vp.coefficients(terms,masks,post.misses[i-2],8,post.mass[i]))
               for i in (2,3)}
        goals=v.goals(g)
        actual=clean(spec,goals,rotation)
        base=post.mass.index(max(post.mass))
        metrics['correct_without_message']+=int(k==MODES[base])
        check(set(row['cohort'])==set(score['arms'])==set(COHORT),'cohort')
        cache={}
        for family in COHORT:
            source=k if family=='related' else next(z for z in KINDS if z!=k)
            who,packet=senders[donor,source]
            choices=row['cohort'][family]
            grades=score['arms'][family]
            check(source==choices['donor'] and set(grades)==set(choices['arms'])==set(ARMS),'coverage')
            stat=counts[k+'_'+family]
            outputs={}
            for m in ARMS:
                saved=choices['arms'][m]
                expected=choose(m,who,packet,post.mass,coeff)
                check(r.canonical(expected)==r.canonical({key:z for key,z in saved.items() if key!='cost'}),
                      f'assembly {g} {k} {family} {m}')
                kind=expected['mode']
                h=expected['hash']
                raw=expected['raw'].encode()
                if h not in cache:
                    q=expected['condition']
                    verify_weights(raw,q,kind in KINDS,True)
                    b,_,_,cost=wr.execute(kind,raw,q,'intact',x+goals)
                    cache[h]=b
                    metrics['vm_reloads']+=1
                    metrics['context_scores']+=4096*int(kind in KINDS)
                b=cache[h]
                bad=any(p.over(e) for e in (row['price'],row['fitcost'],saved['cost']))
                p.fitted(grades[m],b[:8],b[8:],y,actual,h,bad)
                outputs[m]=expected
                stat[m+'_hits']+=grades[m]['hits']
                stat[m+'_used']+=int(expected['used'])
                stat[m+'_bytes']+=expected['sent']
                all_scores[k,family,m].append(grades[m]['hits'])
                metrics['deployments']+=1
                metrics['head_ties']+=int(grades[m]['err']==4)
                metrics['failed']+=int(bad)
                metrics['graph_bytes']+=len(raw)
            check(outputs['none']==outputs['deleted'] and outputs['intact']==outputs['restored'],
                  'repair or deletion')
            stat['priority_changed_law']+=int(outputs['role']['mode']!=outputs['none']['mode'])
            stat['role_equal_none']+=int(outputs['role']['raw']==outputs['none']['raw'])
            stat['intact_equal_role']+=int(outputs['role']['raw']==outputs['intact']['raw'])
            stat['intact_head_diff_role']+=int(grades['role']['head']!=grades['intact']['head'])
            stat['wrong_head_diff_role']+=int(grades['role']['head']!=grades['wrong']['head'])
        check(score['arms']['related']['none']==score['arms']['misleading']['none'],'recipient baseline')
        p.over(score['cost'])
    out={}
    for k in KINDS:
        out[k]={}
        for cohort in COHORT:
            stats=counts[k+'_'+cohort]
            out[k][cohort]={m:[stats[m+'_hits'],stats[m+'_used']] for m in ARMS}
            for m,t in [('role','none'),('intact','role'),('intact','wrong'),('intact','none')]:
                stats[m+'_minus_'+t]=[i-j for i,j in zip(all_scores[k,cohort,m],all_scores[k,cohort,t],strict=True)]
    c=len(KINDS)*comb(len(ARMS)*len(COHORT),2)
    delta=sqrt(2*log(40*c)/8)
    check(out==report['totals'] and report['contrasts']==c and delta==report['radius'],'aggregates')
    return dict(totals=metrics,charges=prices,groups=dict(counts),radius=delta,contrasts=c,
                repeated_donors=r.sha(sendable(senders)),recipient_archive=r.sha(records),grades=r.sha(report))


def sendable(packets):
    return [[g,k,item] for (g,k),item in sorted(packets.items())]


if __name__=='__main__':
    print(json.dumps(main(prior.ROOT,Path(sys.argv[1])),indent=2,sort_keys=True))
