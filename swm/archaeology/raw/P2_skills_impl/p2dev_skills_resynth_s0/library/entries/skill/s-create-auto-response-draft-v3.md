id: s-create-auto-response-draft-v3
kind: skill
status: confirmed
brief: skill create_auto_response_draft: Creates a Gmail draft auto-response for an open Intercom conversation. Reads the conversation, its contact, the template mapping from the specified spreadsheet, and the batch reference from the config sheet. Composes a MIME message, creates the draft, and
derived_from: ["trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#0", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#4", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#6", "trace:ab_pilot_swm_s0/learn_0012_support_intercom_auto_response_drafts#12"]
evidence_for: ["ev:s-create-auto-response-draft-v3:0", "ev:s-create-auto-response-draft-v3:1"]
tags: ["skill", "admitted_L1", "gmail.users.drafts.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: 632dfe8267b62e467130ac790e15607b471d29e5e690719c78f61dfe569f9327
meta: {"name": "create_auto_response_draft", "repairs": 1, "route_default": "advise", "signature": "create_auto_response_draft(conversation_id: str, spreadsheet_name: str = 'ss_templates', batch_reference_key: str = 'Batch_Reference') -> dict", "skill_status": "admitted_L1", "uses_failed": 0, "uses_ok": 0, "version": 3}

Creates a Gmail draft auto-response for an open Intercom conversation. Reads the conversation, its contact, the template mapping from the specified spreadsheet, and the batch reference from the config sheet. Composes a MIME message, creates the draft, and verifies it via read-back. Returns the draft ID, conversation ID, email, subject, and batch reference.

Signature: create_auto_response_draft(conversation_id: str, spreadsheet_name: str = 'ss_templates', batch_reference_key: str = 'Batch_Reference') -> dict
Evidence: status admitted_L1; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: sheets.spreadsheets.get, sheets.spreadsheets.values.get, intercom.conversations.list, intercom.contacts.list, gmail.users.drafts.create, gmail.users.drafts.get
