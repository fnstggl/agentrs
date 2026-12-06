"""R2 review (M4 formal): what does kernel.py actually touch? (E8 T8(a) / question 5.)

Lists, from the AST of crucible6/src/crucible6/formal/kernel.py: imports; every free name it loads that is not
defined in the module (builtins); every attribute name it reads; dunder attribute access; calls on objects that
come from the caller (registry, entries). Also records which modules importing the kernel drags in (the package
__init__ chain), and checks the test's substring blacklist against obvious evasions.
"""
from __future__ import annotations

import ast
import builtins
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))          # crucible6/
KERNEL = os.path.join(ROOT, "src", "crucible6", "formal", "kernel.py")


def main():
    src = open(KERNEL).read()
    tree = ast.parse(src)
    imports, defined, loads, attrs, dunders = set(), set(), set(), set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports |= {a.name for a in node.names}
            defined |= {(a.asname or a.name).split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
            defined |= {a.asname or a.name for a in node.names}
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
            if isinstance(node, ast.FunctionDef):
                defined |= {a.arg for a in node.args.args + node.args.kwonlyargs}
                if node.args.vararg:
                    defined.add(node.args.vararg.arg)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                defined.add(node.id)
            else:
                loads.add(node.id)
        elif isinstance(node, ast.Attribute):
            attrs.add(node.attr)
            if node.attr.startswith("__"):
                dunders.add(node.attr)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.comprehension):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name):
                    defined.add(n.id)
    free = sorted(n for n in loads - defined)
    builtin_used = sorted(n for n in free if hasattr(builtins, n))
    unresolved = sorted(n for n in free if not hasattr(builtins, n))
    risky = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "print",
             "breakpoint", "setattr", "delattr", "memoryview"}
    code = "import sys; b=set(sys.modules); import crucible6.formal.kernel; " \
           "print(sorted(m for m in set(sys.modules)-b if '.' not in m and not m.startswith('_')))"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT,
                       env=dict(os.environ, PYTHONPATH=os.path.join(ROOT, "src")))
    blacklist = ("open(", "exec(", "eval(", "__import__", "time.", "random")
    evasions = {"dataclass.__globals__['sys'].modules['os']": "dataclass.__globals__['sys'].modules['os']",
                "getattr(__builtins__, 'op' + 'en')": "getattr(__builtins__, 'op' + 'en')",
                "hashlib.__loader__": "hashlib.__loader__"}
    rep = {"kernel": KERNEL, "lines": len(src.splitlines()), "imports": sorted(imports),
           "builtins_used": builtin_used, "risky_builtins_used": sorted(set(builtin_used) & risky),
           "unresolved_free_names": unresolved, "dunder_attributes": sorted(dunders),
           "attributes_read": sorted(attrs),
           "duck_typed_caller_objects": "registry.foundation (getattr), registry.entries, entry.stmt/ehyps/dv/deps "
                                        "(resolve), entry.index/proof/proof_hash (reverify)",
           "modules_loaded_by_importing_kernel": r.stdout.strip() or r.stderr[-300:],
           "test_blacklist": list(blacklist),
           "evasions_not_caught_by_blacklist_or_import_scan": [k for k, s in evasions.items()
                                                                if not any(b in s for b in blacklist)]}
    print(json.dumps(rep, indent=1))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            json.dump(rep, fh, indent=1, sort_keys=True)


if __name__ == "__main__":
    main()
