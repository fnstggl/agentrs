"""Strict variant of d01: a `file:Class.member` citation holds only if `member` is defined in that class
(method, nested class, class-level assignment, or `self.member = ...` inside one of its methods); a `file:name`
citation holds only if `name` is a module-level def/class/assignment of that file. File paths resolve only against
cam_live/src/cam_live/<rel> or cam_live/<rel> (no fallback directories). Static (ast), nothing imported.
usage: python -I strict_citations.py <ROOT containing cam_live/> <doc name> [<doc name> ...]
"""
import ast
import os
import re
import sys

ROOT = sys.argv[1]
PKG = os.path.join(ROOT, "cam_live", "src", "cam_live")
DOCS = sys.argv[2:]
CITE = re.compile(r"`((?:[A-Za-z_]+/)*[A-Za-z_]+\.py):([A-Za-z_][\w.]*(?:\s*(?:/|,)\s*[A-Za-z_][\w.]*)*)")


def index(path):
    tree = ast.parse(open(path).read())
    top, cls = set(), {}
    for b in tree.body:
        if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            top.add(b.name)
        targets = b.targets if isinstance(b, ast.Assign) else [b.target] if isinstance(b, ast.AnnAssign) else []
        for t in targets:
            if isinstance(t, ast.Name):
                top.add(t.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            mem = cls.setdefault(node.name, set())
            for b in node.body:
                if isinstance(b, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    mem.add(b.name)
                elif isinstance(b, ast.AnnAssign) and isinstance(b.target, ast.Name):
                    mem.add(b.target.id)
                elif isinstance(b, ast.Assign):
                    for t in b.targets:
                        if isinstance(t, ast.Name):
                            mem.add(t.id)
            for sub in ast.walk(node):
                if isinstance(sub, (ast.Assign, ast.AnnAssign)):
                    ts = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
                    for t in ts:
                        if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                            mem.add(t.attr)
    return top, cls


def resolve(rel):
    for cand in (os.path.join(PKG, rel), os.path.join(ROOT, "cam_live", rel)):
        if os.path.isfile(cand):
            return cand
    return None


seen, ok_n, bad = set(), 0, []
cache = {}
for name in DOCS:
    doc = os.path.join(ROOT, "cam_live", "docs", name)
    for lineno, line in enumerate(open(doc).read().splitlines(), 1):
        for m in CITE.finditer(line):
            rel, syms = m.group(1), m.group(2)
            for sym in re.split(r"\s*[/,]\s*", syms):
                sym = sym.strip().rstrip(".")
                if not sym or (rel, sym) in seen:
                    continue
                seen.add((rel, sym))
                path = resolve(rel)
                if path is None:
                    bad.append(f"BROKEN  {name}:{lineno}  {rel}:{sym}  (file not found)")
                    continue
                top, cls = cache.setdefault(path, index(path))
                parts = sym.split(".")
                if len(parts) == 1:
                    good = parts[0] in top
                elif len(parts) == 2:
                    good = parts[0] in cls and parts[1] in cls[parts[0]]
                else:
                    good = parts[0] in cls and parts[-1] in cls.get(parts[-2], set())
                if good:
                    ok_n += 1
                else:
                    bad.append(f"BROKEN  {name}:{lineno}  {rel}:{sym}")
for b in bad:
    print(b)
print(f"summary: {ok_n + len(bad)} distinct citations, {ok_n} HOLD, {len(bad)} BROKEN (strict)")
