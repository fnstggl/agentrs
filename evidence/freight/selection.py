"""How many of the key deployment cases survive the common test mask?"""
import json
from pathlib import Path
from lab.freight_read import terms
from collections import Counter

def analyze():
    out=Counter()
    for k in range(87110,87142):
        h=json.loads(Path('freight',f'{k}.json').read_text())
        paths=terms(h)
        for kind in ['bridge','return','weave','chain']:
            e=h['jobs'][kind]
            def yes(x,key):return any((x&c)==c for c in paths[key])
            changed={x for x in range(256) if yes(x,'keep')!=yes(x,kind)}
            bought=set()
            for r in e['rows'].values():bought.update(dict(r))
            out['changed']+=len(changed)
            out['common']+=len(changed-bought)
            out['common_cases']+=bool(changed-bought)
            out['unchanged_common']+=256-len(bought|changed)
            for n in [16,32]:
                for a in ['active','proof','blind','flat','cover']:
                    paid=set(dict(e['rows'][a][:n]))
                    remaining=changed-paid
                    i=a+str(n)
                    seen_error=e['scores'][i][2]
                    out[i+' held']+=len(remaining)
                    out[i+' recovered']+=len(remaining)-seen_error
                    out[i+' missed']+=seen_error
                    assert seen_error==e['scores'][i][1] and seen_error<=len(remaining)
            for a in ['old','active','cold','point','small','raw','blind','flat','proof','cover']:
                for n in (16,32):out[a+str(n)+' global']+=e['scores'][a+str(n)][1]
    return dict(sorted(out.items()))
if __name__=='__main__':print(json.dumps(analyze(),indent=2))
