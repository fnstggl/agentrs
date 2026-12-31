"""Link reported acquisition counts and route sets to hypotheses and true paths."""
if __package__:
    from . import conduit_math as c
else:
    import conduit_math as c

check=c.check
METER=('groups','decoded','filterchecks','probe_options','probe_rows','probes',
       'scouts','evals','steps','improved','accepted','restarts','picks')


def position(x,y):
    pairs=[(v,u^y[0][0]) for a,b in zip(x,y) for v,u in zip(a,b)]
    contacts=c.FULL
    for v,r in pairs:
        contacts&=(v if r else ~v)
    if contacts or len(x)<3:
        return 0,contacts
    mode=1 if pairs[16][1] else 2
    return mode,0


def compatible(spec,claimed):
    if not claimed:
        return True
    mode,perm=spec
    if mode not in (1,2):
        return False
    real=set((int(i),int(j)) if mode==2 else (0,int(i|j)) for i,j in c.routes(tuple(perm)).T)
    return all(tuple(pair) in real for pair in claimed)


def verify(t,n,w,claimed,stats,bank=None):
    mode,single=position(t['x'][:n],t['y'][:n])
    check(w['queries']==n and w['mode']==mode
          and w['nroutes']==len(claimed)<=6,'prefix')
    masks=[a|b for a,b in claimed]
    check(all(not u&v for i,u in enumerate(masks) for v in masks[i+1:]),'disjoint')
    if bank is not None:
        check(len(bank)==w['restarts'] and len(bank) in (0,64),'advice')
        if bank:
            check(min(e for e,_ in bank)==w['errors'] and
                  all(0<=e<=n*8 and 0<=f<256 and (mode==1 or f%2==0) for e,f in bank),
                  'votes')
            rounds=8 if mode==1 else 7 if len(claimed)==6 else 3
            check(w['picks']==64*(1+256*rounds),'action counters')
        stats['certificates_at_orders']+=len(claimed)
    else:
        check(w['restarts'] in (384,544) and w['synthetic_frames']==1024
              and w['synthetic_votes']==1024*w['restarts'],'finalists')
        stats['certificates_at_fit']+=len(claimed)
    check(w['evals']==w['steps']+w['restarts'] and
          0<=w['improved']<=w['accepted']<=w['steps'],'moves')
    return single


def schedule(t,stats):
    events=t['events']
    check(len(events)==32 and events[:2]==[{},{}],'chronology')
    opening=t['x'][2]
    keys=[sum(((v>>i)&1)<<j for j,v in enumerate(opening[1:])) for i in range(30)]
    check(opening[0]==c.FULL and len(set(keys))==30 and min(keys)>0,'distinguishing code')
    check(t['work']=={k:sum(tick['work'][k] for tick in events[2:]) for k in METER},'acquisition bill')
    for n,event in enumerate(events[2:],2):
        current=event['work']
        claimed=event['proved']
        single=verify(t,n,current,claimed,stats,event['bank'])
        if n>=3 and single:
            check(t['x'][n][0]==(single&-single),'confirm single')
        check(len(event['patterns'])==len(event['pairs'])==8,'actions')
        stats['design_previews']+=1
        # Truth is used only for readback of path identity.
        check(compatible(c.draw(t['g'],t['k'])[0],claimed),'false certificate')


def selected(t,n,spec,w,errors,stats):
    claims=w['proved']
    verify(t,n,w,claims,stats)
    check(w['errors']==errors and spec[0]==w['mode'],'final loss')
    check(compatible(spec,claims) and compatible(c.draw(t['g'],t['k'])[0],claims),'fit agreement')
    if n==16:
        check(claims==t['events'][n]['proved'],'same route evidence')
    stats['route_fits']+=1
    stats['route_paid_exact']+=int(not errors)


def family(spec):
    mode,p=spec
    check(mode in (1,2),'candidate path')
    terms=set()
    for a,b in c.routes(tuple(p)).T:
        terms.add((int(a),int(b)) if mode==2 else (0,int(a|b)))
    check(len(terms)==96,'path uniqueness')
    return terms


def equivalence(spec,truth):
    """Strict equality of raw outputs. Opening silence rules out complementary alias."""
    mode=truth[0]
    check(mode in (1,2),'changed instance')
    if spec[0]!=mode:
        return False,0
    oracle=family(truth)
    guessed=family(spec)
    return oracle==guessed,len(oracle&guessed)
