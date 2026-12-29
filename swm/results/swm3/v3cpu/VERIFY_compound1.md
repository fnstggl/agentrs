# Independent verification of `compound1` (separate agent, own code, 20:35 UTC 2026-12-29; scripts in `dev/verify_compound1`)

**Every number and every verdict reproduces; no leak; nothing invalidating. The main lead was overstated by me: a stronger learner without memory takes away a bit under half of it, and "cannot be found from scratch" is withdrawn.**

- *Reproduced:* all means and contrasts to four digits; 16 arms run again end to end with the unseen labels replaced by noise: equal to 1e-4. Registration 16:45, draw 16:51, first file 17:04. 48 of 48, none doubled.
- *Own words as two extra columns, no second level* (48 compositions): .501 at 1,024 rows, a quarter of the lead over triples; the full arm is still better by +.085 [.060, .109], so the second level is real.
- **Stronger rival without memory** (g(f(a, b), c) with both levels newborn at the four triples of the registered rival, 600 final steps; fixed before it ran, once, 12 histories): .442 at 1,024 rows against .505 of the registered triples and .362 with own words. **The lead falls from +.144 to +.080 [.011, .150], +.099 [.013, .184] at 128 rows**; with the strong reader on both sides +.067 [.019, .115]. *After 4* over this rival +.013 [-.067, .091], repeats +.046 [-.030, .123]: not established. It used 156 s against 35 s; structure and compute are not separated.
- *New problems over repeats* (+.026) rests on the 11 compositions whose f had come at most once in the first four problems (+.087 there, +.009 [-.009, .027] in the other 37, looked at afterwards), sign test 16 of 24: gain from meeting f again, not steady refinement.
- *A wrong memory harms at 32 rows* (-.012), harmlessness holds at 1,024 only.
- *Small:* 16 of 48 outer operations resemble (over .7) an operation of `founder1` (the outer word is always newborn, so no gain from it); companion 5b was committed 17:41, not 17:07, after 11 files existed (it failed, so nothing was won); run files carry no receipt.
- *Not shown:* any saving of labels, growth of the lead with rows (it falls), depth beyond two, knowing when to look deeper.
