import json,subprocess,sys
def git(*a): return subprocess.run(['git',*a],capture_output=True,text=True,cwd='/workspace/camlive').stdout
m=json.load(open('/workspace/camlive/cam_live/docs/CAM_LIVE_COMPLETION_MANIFEST.json'))
ids=[l.split('\t')[0] for l in open('/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/M/g4_act.tsv')]
R={r['id']:r for r in m['requirements']}
lensfile={'G2-harness':'verdicts_g2harness.json','G-sec':'verdicts_sec.json','G3-act':'verdicts_g3act.json','G2-decision':'verdicts_g2decision.json','G2-learn':'verdicts_g2learn.json','G2-final':'verdicts_g2final.json'}
cache={}
def entry_since(fn,i):
    path='cam_live/docs/verification/'+fn
    if fn not in cache:
        commits=git('log','--format=%H','--reverse','2f55078','--',path).split()
        vals=[]
        for c in commits:
            try: d=json.loads(git('show',f'{c}:{path}'))
            except Exception: d={}
            vals.append((c,d))
        cache[fn]=vals
    since=None; last=None
    for c,d in cache[fn]:
        e=d.get(i)
        if e!=last: since=c; last=e
    return since
for i in ids:
    r=R[i]; v=r['verification']; fn=lensfile.get(v['by'])
    since=entry_since(fn,i) if fn else None
    files=['cam_live/'+f for f in r['files'] if f]
    log=git('log','--format=%h %ad %s','--date=format:%m-%d %H:%M',f'{since}..2f55078','--',*files) if since else 'NO SINCE'
    print('=====',i,v['by'],since[:8] if since else None, git('log','-1','--format=%ad','--date=format:%m-%d %H:%M',since).strip() if since else '')
    for l in log.splitlines(): print('   ',l[:170])
