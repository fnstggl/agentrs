"""Print failed/errored tests of a JUnit file with the tail of their failure text (for triage)."""
import sys, xml.etree.ElementTree as ET
path = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
for tc in ET.parse(path).getroot().iter("testcase"):
    for tag in ("failure", "error"):
        e = tc.find(tag)
        if e is not None:
            nid = tc.get("classname").replace(".", "/") + ".py::" + tc.get("name")
            txt = (e.text or "")
            print(f"### {tag.upper()} {nid} ({tc.get('time')}s)\n  msg: {(e.get('message') or '')[:400]}\n  tail: {txt[-n:]}\n")
