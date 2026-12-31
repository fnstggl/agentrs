# Memory can be seen even when the displayed score cannot change it back

Evaluator-only checks, no solver inputs. For each of the 16
groups and each structural case, look up the first writer (begin
with key zero), a linked reader and an unlinked reader, in index
order. After the two mandatory questions on a fresh clone, use
these five further probes. Each starts at zero, submits at most
two entries, resets only the displayed score to the diagnostic
value, then accepts a default.

1. Write zero at the first writer, accept from the linked reader.
2. Write two, accept from that reader.
3. Write two twice, accept from that reader.
4. Write two, accept from the unlinked reader.
5. Write two then zero, accept from the linked reader.

The installed score and every function of its final value collide
on questions 1 and 2. The reference values before the final command
have the same visible score as well. Only the history distinguishes
them. Question 3 must agree with question 2 in Last and differ in
Total. Question 5 must restore the first reply in Last and retain
the second in Total. Floor mean maps 0,2,4 to distinct outputs.
Both structural cases must give the same reply in question 4.
Keep and invert and the shifted control receive the two openings
and five probes at the same public keys zero and one, without using
a structural map.

Independently test D01 on all purchased and fresh words, reversal
and a deliberately incorrect output. Check both budgets permit
the complete witness queries and that every graph stays inside the
original resource bounds. Report the counting lower bound on exact
identification separately from goal hit rates. Program generation
by the reference compiler has no invention credit.
