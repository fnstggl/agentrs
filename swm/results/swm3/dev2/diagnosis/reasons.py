import gzip,json,glob,collections,os,re
R='.'
out={}
for arm,base in (('r2','probe'),('r2opus','probe_opus'),('r1ctl','probe')):
    by=collections.defaultdict(collections.Counter); t0=collections.defaultdict(collections.Counter)
    poolk=collections.Counter(); npool=0; exp_rel=[]; listed=0; notlisted=0
    best=collections.defaultdict(lambda: collections.Counter())  # per (episode,item): best outcome
    for f in sorted(glob.glob(f'{R}/{base}/traces/{arm}/*.json.gz')):
        d=json.load(gzip.open(f)); c=d['control']; ep=c[-1]['episode']
        seen_pool=False
        for r in c:
            if r['episode']!=ep or r['type']!='decision': continue
            listed+=len(r['candidates']); notlisted+=r.get('candidates_not_listed') or 0
            for x in r['candidates']:
                key=(x['kind'],x.get('source'))
                reason=re.sub(r'\(.*','',x.get('reason') or '')
                reason=re.sub(r':.*','',reason) if reason.startswith(('redundant','withdrawn','status','conflict')) else reason
                by[key][reason]+=1
                if r['trigger']=='task_start':
                    t0[key][reason]+=1
                    if x.get('source')=='experience': exp_rel.append((x.get('lexical'),x.get('relevance'),x.get('score'),x.get('reason'),x.get('support'),x.get('status'),x.get('confidence')))
    out[arm]=dict(by={str(k):dict(v) for k,v in by.items()},t0={str(k):dict(v) for k,v in t0.items()})
    print('=====',arm,'listed',listed,'not listed',notlisted)
    for k,v in sorted(by.items(),key=str):
        tot=sum(v.values()); print(' ',k,tot,{a:b for a,b in v.most_common(9)})
    print('  -- task_start only')
    for k,v in sorted(t0.items(),key=str):
        print('   ',k,sum(v.values()),{a:b for a,b in v.most_common(8)})
    import statistics as st
    if exp_rel:
        print('  experience candidates at task_start: n',len(exp_rel),'median lex',st.median(x[0] or 0 for x in exp_rel),'max lex',max(x[0] or 0 for x in exp_rel),'median score',st.median(x[2] or 0 for x in exp_rel if x[2] is not None) if any(x[2] is not None for x in exp_rel) else None, 'status',collections.Counter(x[5] for x in exp_rel),'support',collections.Counter(x[4] for x in exp_rel),'conf',collections.Counter(x[6] for x in exp_rel).most_common(4))
json.dump(out,open('diagnosis/candidate_reasons_by_kind.json','w'),indent=1)
