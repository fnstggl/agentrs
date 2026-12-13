# salesforce (automationbench)

Hosts: yourinstance.salesforce.com. Seen in 3 episodes (30 calls); scopes: ab/sales (3).

## Write routes

  POST services/data/v61.0/sobjects/CampaignMember body(CampaignId!:id, ContactId!:id, Status!) -> {id, success} (1 ep)
  POST services/data/v61.0/sobjects/Contact body(AccountId!:id, Description!, Email!:email, FirstName!, LastName!) -> {id, success} (1 ep)
  PATCH services/data/v61.0/sobjects/Opportunity/{id} body(Description, StageName) -> {} (1 ep)
  POST services/data/v61.0/sobjects/Task body(ActivityDate:date, Description, Priority, Status, Subject) -> {id, success} (1 ep)

## Read routes

  GET services/data/v61.0/query params(q!) -> {count, done, records[]{Id,Name,Description,AccountId}, results[]{Id,Name,Description,AccountId}, totalSize} page:done,totalSize (3 ep, 1/21 calls failed)

## Identifier formats

  GET data/v61.0/query .records[].AccountId: NaNaN
  GET data/v61.0/query .records[].CampaignId: NaNaN
  GET data/v61.0/query .records[].ContactId: NaNaN
  GET data/v61.0/query .records[].Id: NaNaN, NaNa, hex(18)
  GET data/v61.0/query .results[].AccountId: NaNaN
  GET data/v61.0/query .results[].CampaignId: NaNaN
  GET data/v61.0/query .results[].ContactId: NaNaN
  GET data/v61.0/query .results[].Id: NaNaN, NaNa, hex(18)
  POST v61.0/sobjects/CampaignMember .id: hex(18)
  POST v61.0/sobjects/Contact .id: hex(18)
  POST v61.0/sobjects/Task .id: hex(18)

## Error -> fix

  fix: GET data/v61.0/query "MALFORMED_QUERY: Subqueries are not supported by this simulated resource" -> changed params.q (1x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/CampaignMember @body.ContactId (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Contact @body.Email (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Contact @body.Phone (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST v61.0/sobjects/Contact @body.Title (1 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Contact @body.AccountId (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> PATCH sobjects/Opportunity/{id} @body.StageName (1 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> POST v61.0/sobjects/Contact @body.FirstName (1 ep)
  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Opportunity/{id} @path.p0 (1 ep)
  flow: GET data/v61.0/query .records[].Priority -> POST v61.0/sobjects/Task @body.Priority (1 ep)
  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/Task @body.WhatId (1 ep)
