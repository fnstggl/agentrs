"""The same fixed selection integrity checks on the four additional buyer logs."""
from pathlib import Path
import json
import sys
if __package__:
    from . import selection_check as review
else:
    import selection_check as review

BUYERS=('seeker','flat','scramble','known')


def second(root):
    original=review.BUYERS
    try:
        review.BUYERS=BUYERS
        return review.audit(root)
    finally:
        review.BUYERS=original


if __name__=='__main__':
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    print(json.dumps(second(root),indent=2,allow_nan=False))
