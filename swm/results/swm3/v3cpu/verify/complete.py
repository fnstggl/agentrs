import json,hashlib,os,collections
R='/home/user/agentrs/swm/results/swm3/v3cpu/'
for n in ('stream-dev','precision-dev','bodies-dev'):
    raw=open(R+f'plans/{n}.json','rb').read(); plan=json.loads(raw); dg=hashlib.sha256(raw).hexdigest()
    d=R+f'runs/{n}/'; files=sorted(os.listdir(d))
    jobs=set(plan['jobs']); have={f[:-6] for f in files if f.endswith('.jsonl')}; heads={f[:-10] for f in files if f.endswith('.head.json')}
    print(n,'jobs',len(jobs),'rows files',have==jobs,'heads',heads==jobs,'other files',[f for f in files if not f.endswith(('.jsonl','.head.json'))])
    S=collections.defaultdict(collections.Counter); keys=collections.Counter(); bad=[]
    kinds=collections.Counter(); wall=0; bodyhash=collections.Counter()
    for j in plan['jobs']:
        h=json.load(open(d+j+'.head.json')); b=open(d+j+'.jsonl','rb').read(); rows=[json.loads(x) for x in b.decode().splitlines()]
        if hashlib.sha256(b).hexdigest()!=h['rows_sha256'] or len(rows)!=h['rows'] or h['plan']!=dg or h['job']!=j or h['campaign']!=n: bad.append(j)
        bodyhash[h['rows_sha256']]+=1
        for k in ('code','head','digest','rev','seal','role'): S[k][h['receipt'][k]]+=1
        S['at'][h['at']]+=1; S['cpu'][h['cpu_s']]+=1
        for r in rows:
            kinds[tuple(sorted(r))]+=1
            if 'arm' in r and ('loss' in r or 'new' in r):
                keys[(j,)+tuple(r.get(k) for k in ('stream','origin','origins','operation','history','recipient','problem','graph','arm'))]+=1
    print(' bad',bad,'dup score rows',sum(v>1 for v in keys.values()),'score rows',len(keys),'dup job bodies',sum(v>1 for v in bodyhash.values()))
    print(' plan written',plan['written'],'plan code',plan['code'],'head codes',dict(S['code']),'heads',dict(S['head']),'at',min(S['at']),max(S['at']))
    for k,v in kinds.items(): print('  ',v,k)
