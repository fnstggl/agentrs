import json,sys,gzip,glob,base64,re
R='/Users/beckettzahedi/Projects/agentrs-swm3/swm/results/swm3/dev2'
def writes(arm,rep,ref,n=600):
    base='probe_opus' if arm=='r2opus' else 'probe'
    f=glob.glob(f'{R}/{base}/traces/{arm}/r{rep}_sales.{ref}.json.gz')[0]
    t=json.load(gzip.open(f))['trace']
    print(f"### {arm} r{rep} {ref} score={t['feedback']['score']}")
    for i,x in enumerate(t['transitions']):
        a=x['args'] or {}
        m=(a.get('method') or '').upper()
        if x['action']=='api_fetch' and m in('GET',''): continue
        if x['action']=='api_search': continue
        s=json.dumps({k:v for k,v in a.items() if k!='method'},ensure_ascii=False)
        print(f"  {i:2d} {'ok ' if x['ok'] else 'ERR'} {x['action']} {m} {s[:n]}")
        if not x['ok']: print('       obs:',(x['observation'] or '')[:200])
if __name__=='__main__':
    ref=sys.argv[1]
    for spec in sys.argv[2:]:
        arm,rep=spec.split(':'); writes(arm,int(rep),ref)
