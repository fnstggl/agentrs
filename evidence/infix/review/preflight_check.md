# Independent replay of the binding witnesses

From the evidence directory run

```sh
OPENBLAS_NUM_THREADS=1 python -B -m infix.review.preflight_check | cmp - infix/review/preflight_check.json
python -B -m unittest infix.review.test_preflight_check
```

The [reader](preflight_check.py) regenerates the dictionaries using a shrinking list, verifies their bijections and recovers each rating by reducing adjacent operands at the strongest remaining binding level. It takes the leftmost such operation except when all remaining operations have level zero under Pending, when the rightmost contracts first. The immediate fold always takes the first operation.

The supplied compiler recreates the serialized programs. A separate D01 interpreter handles variable-length batches without padding and delays all writes to the end of the current token. For each reference and the installed graph it compares **every prefix** with the direct reduction on measured words, isolated semantic checks and goals. Intermediate prefix values are evaluator computations. The original port returned one final answer per purchased word. The reader rejects duplicate dictionary codes for these reference models. The compiler alone allows repeated codes.

The [receipt](preflight_check.json) covers 80 cases and 101,328 prefixes per interpreter role. All 10,240 goal outputs agreed with the recorded reference hashes. All 1,680 isolated key checks agreed with the public decoding signature. The modulo-seven offset got zero hits. The largest graph required 10 cells, 179 nodes and 4,382 lookup entries, giving 4,561 charged entries. CPU and wall sums and the peak high-water mark are recorded values. Range checks cannot authenticate the historical clocks.

| Cases | Raw installed hits | After refitting | Tied installed fit |
| --- | ---: | ---: | ---: |
| Keep | 2,048 | 2,048 | 0 |
| Invert | 329 | 2,048 | 0 |
| Route | 367 | 378 | 7 |
| Priority | 320 | 334 | 2 |
| Pending | 301 | 312 | 2 |

Each row has 2,048 goals. The fit minimizes absolute error over the original paid block and keeps the raw output on ties. The reference orientation was unambiguous in all cases. The measured work used 352 resets and replies, 688 ratings and packed tokens, and 336 key inputs. Every query and its prefix commitment matched. No extra clone was needed.

The 32 structural devices each gave a pair of distinct responses after the same visible prefix score and a common extension. The twins differed precisely at purchase seven among the eight probes. The reader also checks the installed graph's single register against its output at every token. All 32 devices had an installed-state collision, including 28 on the two openings. These witnesses exclude recovery from only that installed value. They were located with the evaluator's reference map, so they provide no evidence that a buyer discovered those queries.
