import gzip,json,collections,glob,os,sys
R='/Users/beckettzahedi/Projects/agentrs-swm3/swm/results/swm3/dev2'
out=[]
def act(tr):
    a=tr.get('args') or {}
    if tr['action']=='api_fetch':
        m=(a.get('method') or 'GET').upper(); u=a.get('url') or a.get('path') or ''
        rest={k:v for k,v in a.items() if k not in('method','url','path')}
        return f"{m} {u} "+(json.dumps(rest,ensure_ascii=False)[:260] if rest else '')
    if tr['action']=='api_search': return 'SEARCH '+str(a.get('query') or a)[:60]
    return tr['action']+' '+json.dumps(a)[:80]
for base in ['probe','probe_opus']:
    for f in sorted(glob.glob(f'{R}/{base}/traces/*/*.json.gz')):
        arm=f.split('/')[-2]; fn=os.path.basename(f)[:-8]; rep=int(fn[1]); ref=fn[3:]
        d=json.load(gzip.open(f)); t=d['trace']; c=d.get('control') or []
        ep=c[-1]['episode'] if c else None
        last=[r for r in c if r['episode']==ep]
        decs=[]
        for r in last:
            if r['type']=='decision':
                rs=collections.Counter(x.get('reason') for x in r['candidates'])
                decs.append(dict(decision=r['decision'],turn=r['turn'],ai=r['action_index'],trigger=r['trigger'],n=r['n_candidates'],tok=r['tokens_injected'],reasons=dict(rs),not_listed=r.get('candidates_not_listed'),
                    selected=[dict(id=x['id'],kind=x['kind'],source=x.get('source'),tokens=x.get('tokens'),rel=x.get('relevance'),score=x.get('score'),support=x.get('support'),status=x.get('status'),lex=x.get('lexical'),struct=x.get('structural'),trig=x.get('triggered'),app=[(p['pred'],p['result']) for p in x.get('applicability',[])]) for x in r['candidates'] if x.get('selected')],
                    top_rej=[dict(id=x['id'],kind=x['kind'],reason=x.get('reason'),rel=x.get('relevance'),score=x.get('score')) for x in sorted([x for x in r['candidates'] if not x.get('selected') and x.get('score') is not None],key=lambda x:-(x.get('score') or 0))[:8]]))
        outs=[{k:r.get(k) for k in ('item','kind','source','outcome','followed','detail','tokens','channel','decision','withdrawn','matched_actions','presented_before_action')} for r in last if r['type']=='outcome']
        epi=[r for r in last if r['type']=='episode']
        ctl=t.get('controller') or {}
        out.append(dict(arm=arm,rep=rep,ref=ref,score=(t.get('feedback') or {}).get('score'),success=(t.get('feedback') or {}).get('success'),stopped=t.get('stopped'),
            fb=(t.get('feedback') or {}).get('text'),
            n_actions=len(t['transitions']),
            acts=[dict(turn=x.get('turn'),a=act(x),ok=x.get('ok'),olen=len(x.get('observation') or '')) for x in t['transitions']],
            notes=t.get('notes'),tool_calls=[(x['turn'],x['name'],x.get('plugin'),x.get('ok')) for x in t.get('tool_calls',[])],
            procs=t.get('procedures'),smap={k:v for k,v in (t.get('smap') or {}).items() if k!='counts_at_start'},
            ctl={k:ctl.get(k) for k in ('instruction_matched','pool','pool_skips','brief_tokens','decisions','shown','withdrawn','tokens_injected','finish','lookup_tool','events')},
            overlay=ctl.get('overlay'),decs=decs,outs=outs,episode_rec=epi[0] if epi else None,
            usage=(t.get('usage_delta') or {}).get('executor'),final=t.get('final'),instr_len=len(t.get('instruction') or ''),n_ctl=len(c),n_last=len(last),
            wm_keys=list((t.get('wm') or {}).keys()),config_diff={k:t['config'].get(k) for k in ('controller','online_context','use_knowledge_plugin','use_wm_plugin','procedures','smap_plugin','smap_online','notes_memory','experience_serving','wm_predict_tool','in_task_learning')}))
json.dump(out,open(f'{R}/diagnosis/episodes.json','w'))
print(len(out),collections.Counter(o['arm'] for o in out))
