"""Keep search available when the first action resolves head ambiguity."""
from splice import Joint

class Persistent(Joint):
    def move(self,read,grammar=None,edit_cap=None):
        left=self.attempts-len(self.bills)
        cap=left if edit_cap is None else min(left,edit_cap)
        return super().move(read,grammar,cap)

if __name__=='__main__':
    import screen
    import json
    screen.Joint=Persistent
    for line in open('screen.jsonl'):
        d=json.loads(line)
        if d['kind']!='less':continue
        r=screen.case(d['name'],screen.method_list()[d['name']],d['kind'],d['bit'],d['flip'],d['seed'])
        print(json.dumps(r,separators=(',',':')),flush=True)
