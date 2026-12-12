import json,sys,re,gzip
E=json.load(open('diagnosis/episodes.json'))
def norm(a):
    a=re.sub(r'https?://[^/]+/','',a)
    return a
def view(arm,rep,ref,full=False,maxn=70,notelen=150):
    e=[x for x in E if x['arm']==arm and x['rep']==rep and x['ref'].endswith(ref)][0]
    print(f"### {arm} r{rep} {ref} score={e['score']} stopped={e['stopped']} n={e['n_actions']} fb={e['fb']!r}")
    notes={}
    for n in e['notes'] or []: notes.setdefault(n['step'],[]).append(n)
    for i,a in enumerate(e['acts'][:maxn]):
        for n in notes.get(i,[]):
            print(f"     >> [{n['plugin']}] {n['text'][:notelen]!r}")
        print(f"  {i:2d} t{a['turn']:2d} {'ok ' if a['ok'] else 'ERR'} {norm(a['a'])[:150]}")
    for s in sorted(notes):
        if s>=len(e['acts'][:maxn]):
            for n in notes[s]: print(f"     >> [{n['plugin']}]@{s} {n['text'][:notelen]!r}")
    print('  FINAL:',(e['final'] or '')[:300].replace('\n',' '))
if __name__=='__main__':
    ref=sys.argv[1]
    for spec in sys.argv[2:]:
        arm,rep=spec.split(':'); view(arm,int(rep),ref)
