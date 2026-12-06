import subprocess, json, sys
def g(*a): return subprocess.run(["git", *a], capture_output=True, text=True, cwd="/workspace/agentrs-wt-c6-a").stdout
merges = [l.split(None, 1) for l in g("log", "--first-parent", "--reverse", "--format=%h %s", "629584a22..HEAD").splitlines()]
def tree(rev):
    out = {}
    for l in g("ls-tree", "-r", rev, "crucible/tests", "crucible/src").splitlines():
        meta, path = l.split("\t", 1)
        out[path] = meta.split()[2]
    return out
trees = {"629584a22": tree("629584a22")}
prev = "629584a22"
res = {}
for h, s in merges:
    t = tree(h)
    p = trees[prev]
    name = s.split("merge ", 1)[1].split(" into")[0] if s.startswith("merge ") else "patches(7d37da039)"
    for path in set(t) | set(p):
        if t.get(path) != p.get(path):
            res.setdefault(path, []).append(name)
    trees[h] = t
    prev = h
json.dump(res, open("/workspace/crucible6-work/tmp-a/changed_by_merge.json", "w"), indent=0)
print(len(res))
