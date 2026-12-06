"""Summarise one or more JUnit XML files: totals and every failed/errored/skipped test with a short message."""
import json, sys, xml.etree.ElementTree as ET
out = {}
for path in sys.argv[1:]:
    for tc in ET.parse(path).getroot().iter("testcase"):
        cls, name = tc.get("classname", ""), tc.get("name", "")
        f = cls.replace(".", "/")
        nid = f"{f}.py::{name}"
        st, msg = "passed", ""
        for tag in ("failure", "error", "skipped"):
            e = tc.find(tag)
            if e is not None:
                st = {"failure": "failed", "error": "error", "skipped": "skipped"}[tag]
                msg = (e.get("message") or "")[:300]
                if tag == "skipped" and e.get("type") == "pytest.xfail":
                    st = "xfail"
                break
        props = {p.get("name"): p.get("value") for p in tc.iter("property")}
        out[nid] = {"outcome": st, "time": float(tc.get("time") or 0), "msg": msg, **({"props": props} if props else {})}
json.dump(out, sys.stdout, indent=0)
