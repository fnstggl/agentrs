import sys, os, importlib, traceback
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-not-used")
def try_import(root, mods):
    sys.path.insert(0, root)
    for m in mods:
        try:
            mod = importlib.import_module(m)
            print("OK  ", root.split('/')[-1], m, [n for n in dir(mod) if not n.startswith('_')][:12])
        except Exception as e:
            print("FAIL", root.split('/')[-1], m, type(e).__name__, e)
    sys.path.remove(root)
try_import("/home/user/swm_ext/WebDreamer", ["world_model", "simulation_scoring", "controller", "llms"])
for k in list(sys.modules):
    if k in ("utils",): del sys.modules[k]
try_import("/home/user/swm_ext/Online-Mind2Web/src", ["utils", "methods.webjudge_general_eval", "methods.webjudge_online_mind2web", "methods.automomous_eval", "methods.agenttrek_eval", "methods.webvoyager_eval"])
try_import("/home/user/swm_ext/Mind2Web-2", ["mind2web2", "mind2web2.verification_tree", "mind2web2.evaluator", "mind2web2.eval_toolkit", "mind2web2.eval_runner"])
