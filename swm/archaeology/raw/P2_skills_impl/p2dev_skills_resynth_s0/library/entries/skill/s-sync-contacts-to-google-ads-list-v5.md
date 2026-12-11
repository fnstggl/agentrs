id: s-sync-contacts-to-google-ads-list-v5
kind: skill
status: retired
brief: skill sync_contacts_to_google_ads_list: Runs a Google Ads offline user data job that applies queued customer match operations. If job_id is given, the job is run directly; the :run POST is first attempted bodyless and, if the endpoint rejects that form (ToolError), retried with an explicit
derived_from: ["trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#0", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#1", "trace:ab_pilot_swm_s0/learn_0005_marketing_google_ads_high_intent_list_from_hubspot#15"]
evidence_against: ["ev:s-sync-contacts-to-google-ads-list-v5:0"]
tags: ["skill", "candidate", "google_ads.offlineUserDataJobs.run"]
owner: skills
payload_type: skills.record/1
payload_sha256: 10639d197bcb3fc0f2d4cb3847e7a989b7c01a98b14308815c9b3be033811d07
meta: {"name": "sync_contacts_to_google_ads_list", "repairs": 1, "route_default": "skip", "signature": "sync_contacts_to_google_ads_list(customer_id: str, job_id: str | None = None, list_name: str | None = None, contact_filter_groups: list[dict] | None = None, contact_properties: list[str] | None = None, email_property: str = 'email', batch_size: int = 100) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 5}

Runs a Google Ads offline user data job that applies queued customer match operations. If job_id is given, the job is run directly; the :run POST is first attempted bodyless and, if the endpoint rejects that form (ToolError), retried with an explicit empty JSON body and then with the job resource name. Otherwise, the named user list is located via googleAds:search, HubSpot contacts are paged through with the supplied filter groups/properties, their email values are deduplicated, a CUSTOMER_MATCH_USER_LIST offline user data job is created, the emails are uploaded as user identifiers in batches, and the new job is run. The job state is read back when the environment supports it. Returns a summary with the customer id, user list id/resource, job id, contact and email counts, and the run response.

Signature: sync_contacts_to_google_ads_list(customer_id: str, job_id: str | None = None, list_name: str | None = None, contact_filter_groups: list[dict] | None = None, contact_properties: list[str] | None = None, email_property: str = 'email', batch_size: int = 100) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: google_ads.googleAds.search, hubspot.crm.contacts.search, google_ads.offlineUserDataJobs.create, google_ads.offlineUserDataJobs.addOperations, google_ads.offlineUserDataJobs.run, google_ads.offlineUserDataJobs.run, google_ads.offlineUserDataJobs.run
