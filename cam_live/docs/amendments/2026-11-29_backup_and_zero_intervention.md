# Operator directives of 2026-11-29 (verbatim)

Received about 03:05 UTC, during the milestone verification of `2f55078`. The specification (`docs/CAM_LIVE_SPEC.md`)
stays authoritative. These directives answer the open backup question and set a runtime requirement.

---

## Backup

Use the existing AgentRS GitHub repository as the backup destination for now.

Push all important CAM Live checkpoints, neural weights, optimizer states, experience stores, experimental results and logs required to restore CAM Live on a new GPU instance.

Use Git LFS where necessary and check storage limits before uploading. Exclude credentials, private participant information and other sensitive data from the public repository. Preserve sanitized experience records wherever possible.

Keep the backup organized separately from the implementation code, preferably on a dedicated backup branch.

Verify that the uploaded artifacts are remotely recoverable and document the exact restoration procedure.

Do not unnecessarily duplicate reproducible artifacts or model downloads. Prioritize preserving CAM's accumulated learning state.

Proceed immediately using your existing GitHub access.

---

## Zero human intervention

Zero human intervention must be a fundamental runtime requirement, not merely an optional operating mode.

CAM should receive its objective and authorized resources once, then independently operate throughout its lifetime without requiring operator responses.

For its dedicated experimental Discord server and other owned infrastructure, establish broad standing authorization for ordinary management, creation, modification and permitted publication. Do not unnecessarily restrict routine operations based on whether CAM originally created a resource.

Remove interactive approval requests from CAM's normal decision loop. Operations outside its authorized scope should return an ordinary unavailable-capability result, allowing CAM to independently discover legitimate alternatives and continue working.

Any exceptional resource requirements may be recorded passively, but must not suspend autonomous operation.

Preserve externally enforced permissions, platform rules, privacy protections, spending limits and containment.

Demonstrate sustained autonomous execution with zero operator responses, rather than merely demonstrating that an approval system works.
