id: s-add-contact-to-campaign-v1
kind: skill
status: retired
brief: skill add_contact_to_campaign: Verifies a Salesforce campaign and a contact against campaign-eligibility and outreach-compliance rules, then creates the CampaignMember link and reads it back. It fetches the Campaign (must exist and not be inactive), fetches the Contact and requires a direc
superseded_by: s-add-contact-to-campaign-v2
derived_from: ["trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#0", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#4", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#7", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#10", "trace:ab_pilot_swm_s0/learn_0009_sales_add_contact_to_campaign#35"]
evidence_for: ["ev:s-add-contact-to-campaign-v1:0", "ev:s-add-contact-to-campaign-v1:1"]
tags: ["skill", "retired", "salesforce.sobjects.campaignMember.create"]
owner: skills
payload_type: skills.record/1
payload_sha256: 58ea4079011e777e286409a5496a00debbdabeb161cfc7123a6b41fc097be975
meta: {"name": "add_contact_to_campaign", "repairs": 0, "route_default": "skip", "signature": "add_contact_to_campaign(campaign_id: str, contact_id: str, status: str = 'Sent', senior_title_keywords: list[str] | None = None, blocked_description_keywords: list[str] | None = None) -> dict", "skill_status": "retired", "uses_failed": 0, "uses_ok": 0, "version": 1}

Verifies a Salesforce campaign and a contact against campaign-eligibility and outreach-compliance rules, then creates the CampaignMember link and reads it back. It fetches the Campaign (must exist and not be inactive), fetches the Contact and requires a director-level-or-above title (keyword match on Title, defaulting to director/VP/C-level/president/head-of/owner/partner/principal terms) and a Description free of opt-out or legal-hold markers, refuses to create a duplicate membership for the same contact+campaign, POSTs the CampaignMember record, then re-queries it by Id to confirm CampaignId/ContactId/Status. Returns a JSON summary with created (bool), member_id, campaign_id/name, contact_id/name and status; returns created=false with the existing member id when the contact is already on the campaign. Use it for any 'add these people to campaign X' request where seniority and compliance must be enforced before writing.

Signature: add_contact_to_campaign(campaign_id: str, contact_id: str, status: str = 'Sent', senior_title_keywords: list[str] | None = None, blocked_description_keywords: list[str] | None = None) -> dict
Evidence: status retired; replayed on its source instance (1 case(s)) with request equivalence; some effects cannot be read back (checked by request equivalence only)
Effects: salesforce.query, salesforce.query, salesforce.query, salesforce.sobjects.campaignMember.create, salesforce.query
