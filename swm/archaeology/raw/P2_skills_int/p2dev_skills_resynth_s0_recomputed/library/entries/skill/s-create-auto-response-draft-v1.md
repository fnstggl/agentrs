id: s-create-auto-response-draft-v1
kind: skill
status: retired
brief: skill create_auto_response_draft: Creates a Gmail draft auto-response for an open Intercom conversation. Reads the conversation, its contact, the template mapping from the specified spreadsheet, and the batch reference from the config sheet. Composes a MIME message, creates the draft, and
superseded_by: s-create-auto-response-draft-v3
derived_from: ["trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#0", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#4", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#6", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#12"]
evidence_against: ["ev:s-create-auto-response-draft-v1:0"]
tags: ["skill", "retired", "gmail.users.drafts.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: ec96b0e52b409c774619a81fccb67a8bb228cca8a5b85f29c7425e2a02c069bb
meta: {"name": "create_auto_response_draft", "repairs": 0, "route_default": "skip", "signature": "create_auto_response_draft(conversation_id: str, spreadsheet_name: str = 'ss_templates', batch_reference_key: str = 'Batch_Reference') -> dict", "skill_status": "retired", "uses_failed": 0, "uses_ok": 0, "version": 1}

Creates a Gmail draft auto-response for an open Intercom conversation. Reads the conversation, its contact, the template mapping from the specified spreadsheet, and the batch reference from the config sheet. Composes a MIME message, creates the draft, and verifies it via read-back. Returns the draft ID, conversation ID, email, subject, and batch reference.

Signature: create_auto_response_draft(conversation_id: str, spreadsheet_name: str = 'ss_templates', batch_reference_key: str = 'Batch_Reference') -> dict
Evidence: status retired; some effects cannot be read back (checked by request equivalence only)
Effects: tool:api_search, tool:api_search, intercom.conversations.list, intercom.contacts.list, gmail.users.drafts.create, gmail.users.drafts.get
