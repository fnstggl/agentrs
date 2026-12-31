# Service scoring repair

The first service fit wrote all forty records. Its separate
evaluation stopped before the first grade. Revision 55957d4c
called the single-session simulator with a matrix and no capacity.
The first call raised a TypeError. No grade unit existed in
the run directory. The original build costs and all exported
bytes remain in service.json.gz.

Revision fadfe254 uses the same expected values over the three
capacities as the main grader. It consumed the retained builds
without acquiring any additional responses or fitting again.
The failed call had no decision or score. Its overhead is absent
from the recorded service costs. Check with
`git diff 55957d4c fadfe254 -- residency/service.py`
from the evidence directory. This is a development repair.
