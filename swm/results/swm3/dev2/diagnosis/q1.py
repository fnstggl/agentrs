import json,collections,statistics as st
E=json.load(open('diagnosis/episodes.json'))
def tk(s): return len(s)//4
arms=['plain','notes','fresh2','r2','r2opus','r1ctl']
print('config', {a:[e for e in E if e['arm']==a][0]['config_diff'] for a in arms})
rows=[]
for a in arms:
    es=[e for e in E if e['arm']==a]
    print('=====',a,len(es),'score',round(st.mean(e['score'] for e in es),3))
    pl=collections.Counter(); ptok=collections.Counter()
    for e in es:
        for n in e['notes'] or []:
            pl[n['plugin']]+=1; ptok[n['plugin']]+=tk(n['text'])
    print(' notes per ep by plugin',{k:round(v/len(es),2) for k,v in pl.items()},' approx tok per ep',{k:round(v/len(es)) for k,v in ptok.items()})
    if a in('plain','notes'): continue
    print(' decisions/ep',st.mean(e['ctl']['decisions'] for e in es),' n_last log recs',st.mean(e['n_last'] for e in es),' n_ctl recs (whole log)',st.mean(e['n_ctl'] for e in es))
    print(' decisions with selection /ep',st.mean(sum(1 for d in e['decs'] if d['selected']) for e in es))
    print(' shown (unique) /ep',st.mean(len(e['ctl']['shown']) for e in es),' selected item-instances /ep',st.mean(sum(len(d['selected']) for d in e['decs']) for e in es))
    print(' tokens_injected/ep mean,median,max',st.mean(e['ctl']['tokens_injected'] for e in es),st.median(e['ctl']['tokens_injected'] for e in es),max(e['ctl']['tokens_injected'] for e in es),' brief tok',st.mean(e['ctl']['brief_tokens'] for e in es))
    print(' zero-injection episodes',sum(1 for e in es if e['ctl']['tokens_injected']==0), ' zero-brief',sum(1 for e in es if not e['ctl']['brief_tokens']))
    print(' pool',st.mean(e['ctl']['pool'] for e in es),' instr matched',st.mean(e['ctl']['instruction_matched'] or 0 for e in es))
    kc=collections.Counter();ks=collections.Counter();kt=collections.Counter();rep=0;tot=0
    turns=[];trig=collections.Counter()
    for e in es:
        seen=set()
        for d in e['decs']:
            for s in d['selected']:
                tot+=1
                if s['id'] in seen: rep+=1
                seen.add(s['id'])
                kc[s['kind']]+=1; ks[(s['kind'],s['source'])]+=1; kt[s['kind']]+=s['tokens'] or 0
                turns.append(d['turn']); trig[d['trigger']]+=1
    n=len(es)
    print(' selected by kind/ep',{k:round(v/n,2) for k,v in kc.most_common()})
    print(' by kind,source/ep',{k:round(v/n,2) for k,v in ks.most_common()})
    print(' tokens by kind/ep',{k:round(v/n) for k,v in kt.most_common()})
    print(' repeated selections (same id again in episode)',rep,'of',tot)
    print(' trigger',trig)
    if turns:
        h=collections.Counter(min(t//3*3,30) for t in turns); print(' turn hist (bins of 3)',sorted(h.items()))
    fin=collections.Counter()
    for e in es:
        for k in('retrieved','presented','followed','ignored','unassessed'): fin[k]+=e['ctl']['finish'].get(k,0)
    print(' finish/ep',{k:round(v/n,2) for k,v in fin.items()})
    oc=collections.Counter((o['kind'],o['outcome']) for e in es for o in e['outs']); print(' outcomes',sorted(oc.items()))
    wd=collections.Counter((v.split('(')[0]) for e in es for v in (e['ctl']['withdrawn'] or {}).values()); print(' withdrawn',wd)
    ov=collections.Counter(o['kind'] for e in es for o in e['overlay'] or []); print(' overlay kinds/ep',{k:round(v/n,2) for k,v in ov.items()})
    pf=collections.Counter(); 
    for e in es:
        for f in (e['procs'] or {}).get('fired',[]): pf[f['id']]+=1
    print(' procedures fired/ep',sum(pf.values())/n, pf.most_common(8))
    rs=collections.Counter()
    for e in es:
        for d in e['decs']:
            for k,v in d['reasons'].items(): rs[k]+=v
    print(' candidate reasons (all decisions)',rs.most_common())
