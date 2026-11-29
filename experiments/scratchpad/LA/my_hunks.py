"""Keep only the hunks of a unified diff whose added lines carry one of the LA markers."""
import re, sys
MARK = ("RULE_CALIBRATED", "decider.la", "# LA", "LA:", "la_region", "latent_regions", "digest_text")
text = sys.stdin.read()
parts = re.split(r"(?m)^(?=diff --git )", text)
out = []
for p in parts:
    if not p.strip():
        continue
    hs = re.split(r"(?m)^(?=@@ )", p)
    head, hunks = hs[0], hs[1:]
    keep = [h for h in hunks if any(m in "\n".join(l for l in h.splitlines() if l.startswith("+")) for m in MARK)]
    if keep:
        out.append(head + "".join(keep))
sys.stdout.write("".join(out))
