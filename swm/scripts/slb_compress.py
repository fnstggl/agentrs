"""Gzip finished ServeLearnBench row files (rows.jsonl -> rows.jsonl.gz) so full traces can be committed.
Only runs with a summary.json (finished or stopped) are touched. Usage: python scripts/slb_compress.py"""
import gzip
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "results"
for f in list(root.glob("slb/*/rows.jsonl")) + list(root.glob("slb_chain/*/p*.jsonl")):
    if not (f.parent / "summary.json").exists():
        continue
    if f.parent.parent.name == "slb_chain" and '"status"' not in (f.parent / "summary.json").read_text():
        continue  # chain still running
    gz = f.with_suffix(f.suffix + ".gz")
    gz.write_bytes(gzip.compress(f.read_bytes(), 9))
    print(f"{f.relative_to(root)}: {f.stat().st_size // 1024} KB -> {gz.stat().st_size // 1024} KB")
    f.unlink()
