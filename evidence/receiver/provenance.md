# Receiver namespace correction

One dry run stopped on the form alphabet bound before any comparison.
The receiver needs a larger input domain. The first working preflight
used the correct parser, but its probe module name collided with an
older experiment in an isolated development checkout. The earlier
file was restored byte for byte before publication and the new port
moved to `lab/receiver_probe.py`. No existing experiment uses the new
module. The port now enforces both required openings. The first trial
had already made the two purchases in order.

The original [measurement](initial.json) is superseded. Its file names
are a record of that execution, not instructions to import the old
module. Run `python -m receiver.provenance` to reproduce every original
source digest in memory without touching that module and check equality
of all 80 scientific rows with the [replacement](preflight.json).
The original and replacement took 4.65 and 4.59 CPU seconds respectively,
each including 400 privileged purchases. The dry run cost is unknown.
The [separate reader](review/preflight_check.md) reconstructs the
corrected execution and checks the original rows for equality as well.
