import json,collections,statistics as st,csv
E=json.load(open('diagnosis/episodes.json'))
arms=['plain','notes','fresh2','r2','r2opus','r1ctl']
S=collections.defaultdict(dict)
for e in E: S[e['ref']].setdefault(e['arm'],{})[e['rep']]=e
rows=[]
for ref in sorted(S):
    r={'ref':ref.replace('sales.','')}
    for a in arms: r[a]=round(st.mean(S[ref][a][k]['score'] for k in sorted(S[ref][a])),3)
    r['r2-fresh2']=round(r['r2']-r['fresh2'],3); r['r2-notes']=round(r['r2']-r['notes'],3); r['r1ctl-r2']=round(r['r1ctl']-r['r2'],3); r['notes-plain']=round(r['notes']-r['plain'],3); r['fresh2-plain']=round(r['fresh2']-r['plain'],3)
    r['flag']=' '.join(f for f,c in (('r2<<fresh2',r['r2-fresh2']<=-0.25),('r2<<notes',r['r2-notes']<=-0.25),('r2>>fresh2',r['r2-fresh2']>=0.25),('r2>>notes',r['r2-notes']>=0.25)) if c)
    for a in arms:
        r[a+'_reps']='/'.join(f"{S[ref][a][k]['score']:.2f}" for k in sorted(S[ref][a]))
    rows.append(r)
w=csv.DictWriter(open('diagnosis/per_task_scores.csv','w'),fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows.sort(key=lambda r:r['r2-fresh2'])
print(f"{'ref':42s} plain notes fresh2 r2   r2op r1ctl | r2-f2 r2-nt r1-r2 nt-pl f2-pl  reps r2 | fresh2 | flag")
for r in rows: print(f"{r['ref']:42s} {r['plain']:.2f}  {r['notes']:.2f}  {r['fresh2']:.2f}  {r['r2']:.2f} {r['r2opus']:.2f} {r['r1ctl']:.2f} | {r['r2-fresh2']:+.2f} {r['r2-notes']:+.2f} {r['r1ctl-r2']:+.2f} {r['notes-plain']:+.2f} {r['fresh2-plain']:+.2f}  {r['r2_reps']} | {r['fresh2_reps']} | {r['flag']}")
print({a:round(st.mean(r[a] for r in rows),3) for a in arms})
