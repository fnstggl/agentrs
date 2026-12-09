# ADV-MATH freeze audit (Round 4) — evidence for the pre-registration sections of the two reviews

Method: the session-2 subagent transcripts of SYN-VCEN and SYN-MECH (JSONL under the coordinator's ephemeral session
directory; not part of the repository, read-only) were parsed for every tool call that wrote DESIGN.md, the frozen
copy, or the check scripts, with their UTC timestamps (parser: reviewer scratch, not committed). Git cannot order these
events: each team's design, freeze and checks are in one commit (VCEN 63ce9cd1f 23:09:48, VMWM 2c741a9da 23:23:19).

## VCEN (SYN-VCEN)
- 23:03:13 §5 appended to DESIGN.md; sha256 printed: 99eeaa6b103b56f550c09119590afa8506cf48dd38f72e93589f946c5046c2d2
- 23:03:22 PREDICTIONS_FROZEN.md written by awk from DESIGN.md (§5 to EOF; §6+ did not exist yet); PROGRESS.md records the hash
- 23:04:15 §6-§8 appended
- 23:05:14 checks/check1_assignment.py written and run; 23:06:16 check1b_bocpd.py
- 23:07:57 amendment box A1-A3 inserted in §1.3 (disclosed); 23:08-23:09 §9 appended; 23:09:16 the team diffed §5 against the frozen copy
- Reviewer recomputation (2026-12-08 23:36 UTC): sha256(PREDICTIONS_FROZEN.md) = 99eeaa6b…c2d2 (match); DESIGN.md §5 equals the
  frozen file except one trailing separator line.

## VMWM (SYN-MECH) — no frozen copy, no hash
- 22:55:35 DESIGN.md first written (Write, 31.7 k chars)
- 22:58:20, 22:59:23, 23:00:26 appends; the 22:59:23 append contains §5.0-§5.8 (P-B4-1 … P-S-1, P-R-1, the CD-SUITE table P-CD-1..6)
- 23:00:37 Edit of App. A.2(iii) (proof sketch reworded)
- 23:04:04 checks/cd_suite.py first written; 23:04-23:11 dev-seed runs and four code fixes; 23:11:28 frozen run launched (nohup)
- 23:21:44 §5.9/§5.10 appended (results, amendments A1-A4)
- 23:22:22 and 23:22:32 **post-check edits of §1.3 and the G9 row**: the original G9 text "With scale ratio 10 and ε = 0.01 the cap is
  ≈ 7 nats, so one observation can never spawn at τ′ ≥ 10" was replaced by the qualified "C_max ≈ 12.5·(1 + (d/10s)²) … cannot reach
  τ′ = 11.1 unless a hypothesis' mean sits > ~70 predictive sd from the filter's mean" — not listed among the amendments
- 23:22:47 "Not guaranteed" list extended (off-support generalisation)
- §1.4 step 3 (5 nats → τ_new + log R_eff) and step 4 (A2) edited with an inline "Amended after CD-SUITE" note (disclosed)

Reconstruction: replaying the Write + appends + Edit up to 23:01 reproduces the pre-check DESIGN.md (80,003 chars). Its §5
(to the start of §6) is saved here as ADV-MATH_on_VMWM_precheck_s5_reconstructed.md:
- sha256(reconstructed pre-check §5)   = 81b2f694b7ba5148f9a4cc00abafbd09f276b78cf1904d819f54989638467b85
- sha256(current §5.0-§5.8, DESIGN.md) = e5c20e5e78cbde2ccfa5cd58a1711489eb74d0bbcc3e5cc4b1a7ee9cbdc0bc48
- diff (pre → current): only the section separator before §6 (which now follows §5.10):
```
156,157d155
< ---------------------------------------------------------------------------------------------------------------------
< 
```
Conclusion: VMWM's §5 predictions were written before the check code existed and were not changed afterwards; this is
verifiable only from the ephemeral transcript (now hashed here), not from the repository.
