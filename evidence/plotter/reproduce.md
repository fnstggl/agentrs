# Trail replay

From the evidence directory with the same CPU and numerical
stack as the [ordering experiments](../precedence/reproduce.md).
The offline script-design search stops at the first injective
word for each mode. Only the final public words enter the
decoder. The clocks in design.txt vary. The random tape is
that of the registered C++ compiler. The online fits do not
run the designer. No practice weights or remote dependencies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/plotter
g++ -std=c++17 -O3 -march=native -ffp-contract=off plotter/design.cpp -o work/.cache/plotter/design
work/.cache/plotter/design
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC plotter/search.cpp -o work/.cache/plotter/search.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC plotter/review/rival.cpp -o work/.cache/plotter/rival.so
python -m unittest plotter.test_calibrate plotter.test_orders plotter.review.test_tile plotter.review.test_rival
python -m plotter.buy plain deck pair one block
python -m plotter.fit plain deck pair one block
python -m plotter.grade plain deck pair one block
python -m plotter.service fit
python -m plotter.service grade
python -m plotter.results
python -m plotter.completion fit
python -m plotter.completion grade
```

Completed measurement stages use the immutable public records.
A fresh execution requires a scratch copy with their generated
archives and local unit cache set aside. Retain other tracked
files. Repeating after interruption resumes from the local per-unit
files. A test interrupts after seven tapes and compares with an
independent uninterrupted reconstruction. See the [finite checks](review/tile.md)
and [larger block search](review/rival.md) for additional
verification commands.

The [scores](scores.json.gz) include ordered lists per deadline,
hit, perfect-script and tail rates, error floors, CPU and wall
seconds and peak KiB. The [paired estimates](contrasts.json.gz)
use left minus right with eight raw differences and a mean and
bounds in points. The CPU row compares .8 times each conventional
alternative to the incremental method in shares of the five-second
cap. Early [completion](completion.md) uses a separate panel.
The public JSON records for each arm include the graph, trace
and packed bitwise agreement.

## Failed checks

The initial summary looked for a replay cost under the old
field buyer. It halted with KeyError before writing either
summary. The actual records use cost. Recompute directly
from those same unafflicted grades after correcting the join.
The initial additional tests passed bare purchases to functions
expecting the wrapper's group and rule, and used a test group
giving a negative random seed in Plain. They failed on missing
g and an invalid seed. Use complete wrapper records and a
separate positive seed. This change did not alter the runs.

The next test exposed a real limitation. With only four orders,
the decoder need not reconstruct the final landings of the
basis script. In the fixture at group 3141, its predictions
of ticks 25, 28 and 29 disagree on the third script in both
changed cases. Preserve this as an exact regression. The
same tests require the original completion to match every
paid bit at 8, 16 and 32. The new disjoint diagnostic checks
consistency for the revised placement at both early deadlines.
No earlier score or protocol changed.
