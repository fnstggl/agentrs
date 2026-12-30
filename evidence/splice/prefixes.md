# Correction to the first one-bit diagnostic

[Initial file](observed.json) · [Corrected file](shortest.json)

The original selector overwrote the representative prefix whenever
another measurement matched the same suffix, initial reply and final
reply. It minimized suffix length but could pick a longer pair of
histories. Independent review found 12 such cases out of 72 searches
and one more with a lexicographic tie. For example in iid4 case 9,
histories 1 and 0 already separate under one further event 0. The
first implementation used 21 and 0. Retain a shortest, then
lexicographically first history in each group. Test against explicit
enumeration of the ordered pairs and their measured continuations.
All hit counts, collision bounds and presence of a witness are
unchanged. The state file at ece3e003 references the old output.
Use the following checks with the corrected code.

```sh
python -m unittest splice.test_bits
python -m splice.obscured | cmp - splice/shortest.json
```
