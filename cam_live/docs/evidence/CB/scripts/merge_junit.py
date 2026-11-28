import sys, xml.etree.ElementTree as ET
out = ET.Element("testsuites", name="CB_fix (CB tests + targeted regression, CPU)")
tot = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
t = 0.0
for p in sys.argv[2:]:
    root = ET.parse(p).getroot()
    suites = [root] if root.tag == "testsuite" else list(root)
    for s in suites:
        out.append(s)
        for k in tot:
            tot[k] += int(s.get(k, 0))
        t += float(s.get("time", 0))
for k, v in tot.items():
    out.set(k, str(v))
out.set("time", f"{t:.1f}")
ET.ElementTree(out).write(sys.argv[1], encoding="utf-8", xml_declaration=True)
print(tot, round(t, 1))
