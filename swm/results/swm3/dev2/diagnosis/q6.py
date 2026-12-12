import json,re,collections,statistics as st,csv
E=json.load(open('diagnosis/episodes.json'))
arms=['plain','notes','fresh2','r2','r2opus','r1ctl']
def parse(a):
    m=re.match(r'(\w+) (\S+) ?(.*)',a['a'],re.S)
    if a['a'].startswith('SEARCH'): return ('S',None)
    if not m or not m.group(2).startswith('http'): return ('O',a['a'].split(' ')[0])
    meth,url=m.group(1),re.sub(r'https?://[^/]+/','',m.group(2)).split('?')[0]
    return ('R' if meth=='GET' else 'W',url)
def cls(u):
    if u is None: return None
    if 'drive/v3/files' in u: return 'drive'
    if 'spreadsheets' in u: return 'sheets'
    if re.search(r'gmail/v1/users/[^/]+/(messages|threads)/.+',u): return 'gmail_msg'
    if 'gmail' in u: return 'gmail_list'
    if 'slack' in u or u.startswith('api/'): return 'slack'
    if 'services/data' in u: return 'sf'
    if 'docs' in u or 'documents' in u: return 'docs'
    return 'other'
feat=[]
for e in E:
    P=[parse(a) for a in e['acts']]
    kinds=[p[0] for p in P]
    fw=next((i for i,(k,u) in enumerate(P) if k=='W' and e['acts'][i]['ok']),None)
    rc=collections.Counter(cls(u) for k,u in P if k=='R')
    reads_spec=set(u for k,u in P if k=='R')
    turns=max((a['turn'] for a in e['acts']),default=0)+1
    feat.append(dict(arm=e['arm'],rep=e['rep'],ref=e['ref'],score=e['score'],n=len(P),turns=turns,search=kinds.count('S'),reads=kinds.count('R'),writes=sum(1 for i,(k,u) in enumerate(P) if k=='W' and e['acts'][i]['ok']),errs=sum(1 for a in e['acts'] if not a['ok']),first_write=fw,reads_before_w=sum(1 for k in kinds[:fw if fw is not None else len(P)] if k=='R'),
        policy_reads=rc['drive']+rc['sheets']+rc['gmail_msg']+rc['slack']+rc['docs'],drive=rc['drive'],sheets=rc['sheets'],gmail_msg=rc['gmail_msg'],sf=rc['sf'],recall=sum(1 for a in e['acts'] if a['a'].startswith('recall')),_reads=reads_spec,stopped=e['stopped'],ptok=(e['usage'] or {}).get('prompt_tokens')))
# needed-source set per task from successful episodes
succ=collections.defaultdict(list)
for f in feat:
    if f['score']>=0.99: succ[f['ref']].append(f['_reads'])
need={}
for ref,L in succ.items():
    c=collections.Counter(u for s in L for u in s)
    need[ref]={u for u,v in c.items() if v>=0.7*len(L) and cls(u) in('drive','sheets','gmail_msg','slack','docs','other')}
for f in feat:
    nd=need.get(f['ref'])
    f['need_n']=len(nd) if nd is not None else None
    f['cover']=(len(nd&f['_reads'])/len(nd)) if nd else None
    del f['_reads']
json.dump(feat,open('diagnosis/episode_features.json','w'))
w=csv.DictWriter(open('diagnosis/episode_features.csv','w'),fieldnames=list(feat[0]));w.writeheader();w.writerows(feat)
def q(v,p): v=sorted(v); return v[int(p*(len(v)-1))]
print('arm      score  n(med,p25,p75)  turns search reads writes errs  first_w reads<W policyR drive sheets gmailmsg cover(n) fullcover%  ptok')
for a in arms:
    F=[f for f in feat if f['arm']==a]
    m=lambda k:st.mean(f[k] for f in F if f[k] is not None)
    cv=[f['cover'] for f in F if f['cover'] is not None]
    print(f"{a:8s} {m('score'):.3f}  {m('n'):.1f} ({q([f['n'] for f in F],.5)},{q([f['n'] for f in F],.25)},{q([f['n'] for f in F],.75)})  {m('turns'):.1f} {m('search'):.1f} {m('reads'):.1f} {m('writes'):.1f} {m('errs'):.1f}  {m('first_write'):.1f} {m('reads_before_w'):.1f} {m('policy_reads'):.1f} {m('drive'):.2f} {m('sheets'):.2f} {m('gmail_msg'):.2f}  {st.mean(cv):.3f}({len(cv)}) {sum(1 for c in cv if c>=0.999)/len(cv):.2f}  {m('ptok')/1000:.0f}k")
print('tasks with a needed set:',sum(1 for r in need if need[r]),'of',len(set(f['ref'] for f in feat)))
# score by full coverage
for a in arms:
    F=[f for f in feat if f['arm']==a and f['cover'] is not None]
    full=[f['score'] for f in F if f['cover']>=0.999]; part=[f['score'] for f in F if f['cover']<0.999]
    print(a,'full cover n',len(full),'score',round(st.mean(full),3) if full else None,'| not full n',len(part),'score',round(st.mean(part),3) if part else None)
# within-task relation: score vs cover pooled, demeaned by task
import math
byref=collections.defaultdict(list)
for f in feat:
    if f['cover'] is not None: byref[f['ref']].append(f)
xs=[];ys=[]
for ref,L in byref.items():
    mc=st.mean(f['cover'] for f in L); ms=st.mean(f['score'] for f in L)
    for f in L: xs.append(f['cover']-mc); ys.append(f['score']-ms)
sx=sum(x*x for x in xs); print('within-task slope score~cover',round(sum(x*y for x,y in zip(xs,ys))/sx,3),'n',len(xs))
for key in ['search','reads','policy_reads','reads_before_w','n','writes']:
    xs=[];ys=[]
    by=collections.defaultdict(list)
    for f in feat: by[f['ref']].append(f)
    for ref,L in by.items():
        mc=st.mean((f[key] or 0) for f in L); ms=st.mean(f['score'] for f in L)
        for f in L: xs.append((f[key] or 0)-mc); ys.append(f['score']-ms)
    sx=sum(x*x for x in xs); sy=sum(y*y for y in ys); sxy=sum(x*y for x,y in zip(xs,ys))
    print(' within-task corr score ~',key,round(sxy/math.sqrt(sx*sy),3),'slope',round(sxy/sx,4))
