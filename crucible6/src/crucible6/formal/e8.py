"""`python -m crucible6.formal.e8 [accept options]` = `python -m crucible6.evalx.accept E8 [accept options]` (the entry
point named in the registered E8/v1 text; the runner is crucible6.evalx.proc_e8)."""
from __future__ import annotations

import sys


def main(argv=None) -> int:
    from ..evalx import accept
    return accept.main(["E8"] + list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
