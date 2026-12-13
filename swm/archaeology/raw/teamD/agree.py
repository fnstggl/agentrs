import json, sys, os
base = sys.argv[1]
human = json.load(open(os.path.join(base, "human_label.json")))
hmap = {h["task_id"]: h for h in human}
files = {"agente":"Agent-E","browser_use":"Browser_Use","claude_computer_use_3.5":"Claude_Computer_Use_3.5",
         "claude_computer_use_3.7":"Claude_Computer_Use_3.7","operator":"Operator","seeact":"SeeAct"}
for judge in ["webjudge_gpt4o","webjudge_o4-mini"]:
    tot_a=[];print(judge)
    for f, key in files.items():
        p = os.path.join(base, judge, f + "_results.json")
        txt = open(p).read().strip()
        try:
            recs = json.loads(txt)
            if isinstance(recs, dict): recs=[recs]
        except json.JSONDecodeError:
            recs = [json.loads(l) for l in txt.splitlines() if l.strip()]
        n=agree=0; hs=js=0; missing=0
        for r in recs:
            h = hmap.get(r["task_id"])
            if h is None: missing+=1; continue
            hl = h.get(key + "_human_label")
            if hl is None or str(hl)=="2": continue
            jl = int(r.get("final_eval", r.get("predicted_label", -1)))
            n+=1; agree += int(int(hl)==jl); hs+=int(hl); js+=jl
        print(f"  {key:26s} n={n:3d} agree={agree/n*100:5.1f}%  humanSR={hs/n*100:5.1f}%  judgeSR={js/n*100:5.1f}% (unmatched {missing}, records {len(recs)})")
        tot_a.append(agree/n*100)
    print(f"  mean agreement {sum(tot_a)/len(tot_a):.1f}%")
