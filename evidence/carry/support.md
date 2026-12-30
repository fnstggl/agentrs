# Where the numerical continuation loses hypotheses

[Port and experiment](README.md) · [Replay measurements](support.json)

Reran the two 32-observation arms recording candidate locations after each lot. Every original state digest and selected graph matched the earlier run. Only after both arms finish, the public toy checker counts distinct assignments of the output node and unordered set of three inputs, ignoring order and the two functions. This is a generous necessary condition for recovering the planted structure. It is insufficient to identify a correct deployed graph.

|Total labels|Mean distinct assignments retained|Mean distinct after rebuilding|Retained includes planted, out of 12|Rebuilt includes planted, out of 12|
|---|---:|---:|---:|---:|
|8|49.50|49.50|6|6|
|16|11.17|14.17|3|3|
|24|7.83|9.08|1|3|
|32|4.92|7.17|2|3|

The mean probability on the planted assignment after 32 was .0074 in the retained population and .0281 in the rebuilt one. Concentration by itself could mean better inference. Here even the correct inputs are usually absent, under both procedures. This can occur because of weak evidence, model mismatch or finite search. No conclusion about the large GPU population follows. Do not tune on the six pairs.

Use the paths from README.md after regenerating the original runs.

```sh
python carry/diversity.py "$p" "$d" | cmp - carry/support.json
```
