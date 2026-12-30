import json,sys,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
trial=json.loads((HERE/'unit.json').read_text())
receipts=json.loads((HERE/'receipts.json').read_text())
e=trial['example']
qs=[bin(i)[3:] for i in range(2,128)]
def refit(raw,rows):
    payload=json.dumps([raw,rows,qs])
    p=subprocess.run([sys.executable,'-I','-B',str(HERE.parent/'latent_lab'/'verify.py'),'--deploy'],
                     text=True,input=payload,capture_output=True,check=True)
    return json.loads(p.stdout)
def check(value):
    if not value:
        raise ValueError('deployment')
for i,event in enumerate(receipts[:2]):
    q=event['offer']['w']
    rows=[[e['tape'],e['y']],[q,event['answer']]]
    for j,raw in enumerate(trial['graphs']):
        head,answers=refit(raw,rows)
        check(head==[0,1])
        check(answers[qs.index(q)]==event['offer']['forecasts'][j])
        check(answers[qs.index(e['tape'])]==e['y'])
        check((answers[qs.index(q)]==event['answer'])==(i==j))
        check((event['raw']==raw)==(i==j))
        print(json.dumps(dict(answer=event['answer'],graph=j,chosen=i==j,head=head,
                              response=answers[qs.index(q)])))
check('raw' not in receipts[2])
