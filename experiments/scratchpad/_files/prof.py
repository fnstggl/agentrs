import sys, tempfile, cProfile, pstats
sys.path.insert(0, '/workspace/camlive/cam_live/src'); sys.path.insert(0, '/workspace/camlive/cam_live/tests/harness/skills')
from support import *
from cam_live.harness.http_api import HttpApiExecutor
from cam_live.harness.skills import *
from cam_live.contracts import *
app = NotesApp(); srv = AppServer(app); U = srv.url
pol = ScopedPolicy(); ctx = make_ctx(pol); http = HttpApiExecutor()
def tr(t, b):
    pairs, be, af = create_and_publish(http, ctx, U, t, b); return Trace.from_pairs(pairs, before=be, after=af)
lib = SkillLibrary(tempfile.mkdtemp(), WallClock()); ex = SkillExecutor(lib, [http])
sk, rep = ex.induce_validate_register([tr("a one", "b one"), tr("a two", "b two")], ctx, probe=listing_probe(U))
for i in range(20): create_and_publish(http, ctx, U, f"p {i} x", "bbb", observe_before=False)
pr = cProfile.Profile(); pr.enable()
for i in range(20): ex.run_skill(lib.get(sk.skill_id), {"title": f"s {i} x", "body": "bbb"}, ctx)
pr.disable(); pstats.Stats(pr).sort_stats("cumulative").print_stats(22)
srv.close()
