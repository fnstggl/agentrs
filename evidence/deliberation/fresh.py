"""Clean process, no tape, oracle, editor, priorities or graph reference."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program
artifacts,inputs=json.load(sys.stdin)
print(json.dumps([[vm.run(w) for w in inputs] for vm in map(Program.load,artifacts)]))
