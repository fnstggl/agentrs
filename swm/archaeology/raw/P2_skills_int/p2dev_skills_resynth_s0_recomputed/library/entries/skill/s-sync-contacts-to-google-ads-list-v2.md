id: s-sync-contacts-to-google-ads-list-v2
kind: skill
status: retired
brief: skill sync_contacts_to_google_ads_list: Runs a Google Ads offline user data job to apply queued customer match operations. If job_id is given, it triggers that existing job directly. Otherwise, it finds the named user list, searches HubSpot contacts with the provided filter groups, extract
derived_from: ["trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#0", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#1", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#15"]
evidence_for: ["ev:s-sync-contacts-to-google-ads-list-v2:0"]
evidence_against: ["ev:s-sync-contacts-to-google-ads-list-v2:1"]
tags: ["skill", "candidate", "google_ads.offlineUserDataJobs.run"]
owner: skills
payload_type: skills.record/1
payload_sha256: 7e7b3a6d91a245255d53fe30106ca75579efdb46c7c1a2cc76867106bdbe5a9d
meta: {"name": "sync_contacts_to_google_ads_list", "repairs": 1, "route_default": "skip", "signature": "sync_contacts_to_google_ads_list(customer_id: str, job_id: str | None = None, list_name: str | None = None, contact_filter_groups: list[dict] | None = None, contact_properties: list[str] | None = None, email_property: str = 'email', batch_size: int = 100) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 2}

Runs a Google Ads offline user data job to apply queued customer match operations. If job_id is given, it triggers that existing job directly. Otherwise, it finds the named user list, searches HubSpot contacts with the provided filter groups, extracts their email addresses, creates a CUSTOMER_MATCH_USER_LIST offline user data job, adds the contacts as operations, and runs the job. Returns a summary with the customer id, user list id, job id, contact counts, and the run response.

Signature: sync_contacts_to_google_ads_list(customer_id: str, job_id: str | None = None, list_name: str | None = None, contact_filter_groups: list[dict] | None = None, contact_properties: list[str] | None = None, email_property: str = 'email', batch_size: int = 100) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: google_ads.offlineUserDataJobs.run, google_ads.googleAds.search, hubspot.crm.contacts.search, google_ads.offlineUserDataJobs.create, google_ads.offlineUserDataJobs.addOperations, google_ads.offlineUserDataJobs.run
