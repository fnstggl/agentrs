# Separate service test of retaining ballot candidates

D09 retention only, on the new Two histories. Same 40 requests
per service, each needing decisions after 4, 8, 16 and 32 traces.
All updates run locally on one CPU thread. Measure an independent
single decision after 32 as a control. Demand duration is given
by purchase count. No request may see a future bit. Prefix inputs
include the public log in order. Each request receives the same
32 paid words in total and may persist up to 512 MiB. All schemes
are free to read earlier replies. Fit and calibrate before each
deadline. Allow 5 CPU s cumulative per four-decision installation
and the same cap for one final decision. Include rejected edits,
reading state and refitting, exclude subsequent held scoring. A
miss at a checkpoint scores zero there and at all remaining ones.
Charge preparation separately and add once per 40-request service.
Order the arms cyclically by case for each type of service.

* Retain recomputes the projected decision when asked. It stores
  just the four selected three-ballot starts between rounds, plus
  the current prefix index. Use the frozen Both prior and learned
  proposal mechanism throughout. Every fourth word triggers the
  same edit step as in late revision. No intermediate ranker call
  where a decision is not requested.
* Cache memoizes the full deterministic edited result at every
  four-word prefix by its input bytes. A later call resumes from
  the longest prior hit. It also retains all the starts and scores
  already available at those rounds. For one request an ordinary
  empty cache can elide writes with no consumer.
* Reset reconstructs the same decisions by rerunning every previous
  edit on demand. Empty state initially. This measures replay cost.
* Fresh never carries a previous ballot and uses a single pooled
  edit at each deadline. Statistics also uses that single edit,
  with incremental opponent assignment. Conditional on each route,
  sum weighted evidence channels and log word likelihoods only for
  new purchases, then mix using the current posterior. Check its
  outputs against Fresh. Charge state storage and updates.
* Projection rebuilds using the original conventional solver with
  no learned state. Score is the cheap conventional ratio ranking.
  Preserve both regardless of quality. Fresh also serves as the
  same learner with prior ballot state removed. No mandatory
  recomputation of prior decisions for any method except Reset.

Use the same deployment, heads, case pairing and uncertainty rule.
Compare the CPU total needed to meet each request, including access
to the trained prior. One full 40-case service per method uses a
common loaded model table, billed once in full for each learned
method. Charge conventional loading separately. Include original
acquisition and prior training separately. Require a 10% reduction
in service CPU over each quality-eligible alternative with paired
support, no more than .005 Q loss at each request and loss of the
benefit with ballot retention removed. Repeated use of a forecast
alone does not earn learned retention credit. Report single-query
costs even if all programs agree. No structural verdict from timing.
