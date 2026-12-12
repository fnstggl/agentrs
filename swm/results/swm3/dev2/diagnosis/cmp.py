import json,sys,re,collections
E=json.load(open('diagnosis/episodes.json'))
def sig(a):
    m=re.match(r'(\w+) (\S+) ?(.*)',a['a'],re.S)
    if not m: return a['a'][:60]
    meth,url,rest=m.groups()
    url=re.sub(r'https?://[^/]+/','',url)
    return meth,url,rest
def summ(e):
    reads=[];writes=[];srch=0;err=0;first_w=None
    for i,a in enumerate(e['acts']):
        if not a['ok']: err+=1
        if a['a'].startswith('SEARCH'): srch+=1; continue
        s=sig(a)
        if isinstance(s,str): 
            if not s.startswith('base64'): writes.append((i,s))
            continue
        if s[0]=='GET': reads.append((i,s[1]))
        else:
            if first_w is None: first_w=i
            writes.append((i,f"{s[0]} {s[1][:70]} {s[2][:170]}"+('' if a['ok'] else '  [ERR]')))
    return dict(srch=srch,reads=len(reads),writes=len(writes),err=err,first_w=first_w,n=len(e['acts']),W=writes,R=reads)
def show(ref,specs,W=True):
    for arm,rep in specs:
        e=[x for x in E if x['arm']==arm and x['rep']==rep and x['ref'].endswith('.'+ref)][0]
        s=summ(e)
        print(f"## {arm} r{rep} score={e['score']} n={s['n']} search={s['srch']} reads={s['reads']} writes={s['writes']} err={s['err']} first_write@{s['first_w']} recall={sum(1 for a in e['acts'] if a['a'].startswith('recall'))}")
        rr=collections.Counter(re.sub(r'/[A-Za-z0-9_\-]{8,}(?=/|$)','/{id}',u.split('?')[0]) for _,u in s['R'])
        print('   reads:',dict(rr))
        if W:
            for i,w in s['W']: print(f"   W{i:2d} {w}")
        if e['arm'] not in('plain','notes'):
            inj=[]
            for n in e['notes']:
                inj.append(f"@{n['step']}[{n['plugin'][:4]}] {n['text'][:110]!r}")
            sel=[(d['ai'],s_['id'][:60],s_['kind'],'T' if s_['trig'] else 'L') for d in e['decs'] for s_ in d['selected']]
            print('   selected:',sel)
if __name__=='__main__':
    ref=sys.argv[1]; show(ref,[(s.split(':')[0],int(s.split(':')[1])) for s in sys.argv[2:]])
