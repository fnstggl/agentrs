import json, sys
from collections import Counter
from pathlib import Path
from swm2.knowledge import Repository
for tag in sys.argv[1:]:
    b = Path(f"/tmp/claude-0/s/037109926040/scratchpad/H/{tag}/H/toy_fake")
    repo = Repository.open(b / "system_small" / "knowledge")
    ids = repo.view.ids()
    ents = [repo.view.peek(i) for i in ids]
    prom = [e for e in ents if (e.meta or {}).get("wm_hypothesis")]
    print(f"== {tag}: entries {len(ents)} kinds {dict(Counter(e.kind for e in ents))} promoted(wm) {len(prom)} statuses {dict(Counter(e.status for e in prom))}")
    for e in sorted(prom, key=lambda e: e.id):
        print(f"   {e.kind:9s} {e.status:10s} {e.brief[:110]}")
    gold = json.loads((b / "gold.json").read_text())
    print("   gold sizes", [len(g) for g in gold], "gold kinds", dict(Counter(repo.view.peek(i).kind for g in gold for i in g)))
