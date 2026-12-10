id: s-create-certification-gap-issue-v1
kind: skill
status: confirmed
brief: skill create_certification_gap_issue: Creates a single Jira Task summarising one employee's safety-certification non-compliance (missing required certs and/or expired certs for their role), with an ADF description containing the employee's name, department, role, the specific cert problems
derived_from: ["trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#4", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#10", "trace:ab_pilot_swm_s0/learn_0002_operations_safety_certification_gap_analysis#13"]
evidence_for: ["ev:s-create-certification-gap-issue-v1:0", "ev:s-create-certification-gap-issue-v1:1"]
tags: ["skill", "admitted_L1", "jira.issues.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: 65c25ecdb6bf18ea1ec5b2a1c50d09175af674429206dd517af063219b2aa2a7
meta: {"name": "create_certification_gap_issue", "repairs": 0, "route_default": "advise", "signature": "create_certification_gap_issue(employee_name: str, department: str, role: str, missing_certs: list[str], expired_cert_names: list[str], expired_cert_dates: list[str], audit_date: str, project_key: str, issue_type: str = 'Task', priority: str | None = None) -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 1}

Creates a single Jira Task summarising one employee's safety-certification non-compliance (missing required certs and/or expired certs for their role), with an ADF description containing the employee's name, department, role, the specific cert problems and the audit date. Call it once per non-compliant employee after the certs vs. requirements cross-check has been done; pass only certs that are truly expired (not merely expiring soon) plus certs that are entirely missing. Returns the created issue id, key and the summary that was filed.

Signature: create_certification_gap_issue(employee_name: str, department: str, role: str, missing_certs: list[str], expired_cert_names: list[str], expired_cert_dates: list[str], audit_date: str, project_key: str, issue_type: str = 'Task', priority: str | None = None) -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: jira.issues.create
