import json, re, sys
doc, res = sys.argv[1], sys.argv[2]
r = json.load(open(res))
TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
txt = open(doc).read()
sec = txt[txt.index("### 11.2"):txt.index("### 11.3")]
bad = 0; n = 0
for line in sec.splitlines():
    m = re.match(r"\| (P\d) ", line)
    if not m:
        continue
    cells = [c.strip() for c in line.strip("|").split("|")][1:]
    for t, c in zip(TYPES, cells):
        mm = re.match(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", c)
        v = r["types"][t]["cells"][f"{m.group(1)}_k1"]["primary"]
        exp = (round(100 * v["rate"], 2), round(100 * v["ci95"][0], 2), round(100 * v["ci95"][1], 2))
        got = tuple(float(x) for x in mm.groups())
        n += 1
        if any(abs(a - b) > 0.006 for a, b in zip(exp, got)):
            bad += 1; print("DOC MISMATCH", m.group(1), t, got, exp)
print(f"doc 11.2 P-table: {n} entries checked, {bad} mismatches")
md = open(res.replace("results.json", "results.md")).read()
print("results.md mentions VALIDATED:", md.count("VALIDATED"), "| first lines:")
print("\n".join(md.splitlines()[:12]))
