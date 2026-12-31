# Alignment measurements

From the evidence directory use Python 3.12.14, NumPy 2.5.4 and
GNU C++ 14.2. The measured host was an AMD EPYC 9V74, four
shared CPU cores and 32 GiB. Run one numerical thread per job.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/align && g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/search.cpp -o work/.cache/align/search.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/service.cpp -o work/.cache/align/service.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/review/rival.cpp -o work/.cache/align/rival.so
export ALIGN_CHECK_LIBRARY="$(mktemp -d)/support.so"
g++ -O3 -std=c++17 -fPIC -shared align/review/read_support.cpp -o "$ALIGN_CHECK_LIBRARY"
python -B -m unittest align.test_source align.test_solver align.review.test_align_math align.review.test_rival align.review.read_test work.test_regression work.test_route
python -B -m align.results
python -B -m align.review.read_summary | cmp - align/review/read_summary.json
```

The [independent reader](review/read.md) verified 4,160 main
grades, 640 service grades, the original catalog and 3,765
paired comparisons. A second implementation counted all 160
final supports and the 40 early Active supports. For the
other 120 early histograms it checked consistency. It also
reconstructed 743 of 760 adaptive decisions after the fixed
prefix. The remaining 17 used truncated search. It checked
the resulting orders and work records, without regenerating
the intermediate rescue proposals. Timing and operating
system isolation are outside the independent checks.
See also the [proofs and additional tests](review/align_limits.md)
and the [reverse solver](review/rival.md).

## Clean execution

Preserve all original files and work checkpoints. In a shell
starting at evidence, copy just the source to a new temporary
directory and use that directory for the rerun. The packages
below import the shared D01 utilities and pricing code.
Completed measurement stages are immutable. To resume a stopped
stage use the existing temporary directory and start at that
stage. Per-unit checkpoints prevent double purchasing.

```sh
dest=$(mktemp -d)
git archive HEAD -- '*.py' 'align/*.cpp' 'align/review/*.cpp' roadmap.json TICKETS.md | tar -x -C "$dest"
cd "$dest"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/align && g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/search.cpp -o work/.cache/align/search.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/service.cpp -o work/.cache/align/service.so
g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC align/review/rival.cpp -o work/.cache/align/rival.so
python -B -m align.buy plain count pairs active
python -B -m align.fit base plain count pairs active
python -B -m align.grade base plain count pairs active
python -B -m align.fit challenge active count plain pairs
python -B -m align.grade challenge active count plain pairs
python -B -m align.census active count plain pairs
python -B -m align.service fit
python -B -m align.service grade
python -B -m align.results
```

Timing varies. The original run grouped the first three buyers
and fit Active after the independent conventional code was
frozen. The consolidated commands preserve streams, prices and
public solver inputs. The census counts only. Its larger search
limit never supplies a solution to any fitter or buyer.
