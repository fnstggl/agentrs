# salesforce (automationbench)

Hosts: yourinstance.salesforce.com. Seen in 5 episodes (48 calls); scopes: ab/sales (4), ab/support (1).

## Write routes

  POST services/data/v61.0/sobjects/CampaignMember body(CampaignId!:id, ContactId!:id, Status!) -> {id, success} (1 ep)
  PATCH services/data/v61.0/sobjects/Opportunity/{id} body(Description!, StageName) -> {} (1 ep)
  POST services/data/v61.0/sobjects/Task body(Description!, Priority!, Status!, Subject!) -> {id, success} (1 ep)
  PATCH services/data/v61.0/sobjects/Account/{id} body(Description) -> {} (1 ep)

## Read routes

  GET services/data/v61.0/query params(q!) -> {count, done, records[]{Id,Name,Description,AccountId}, results[]{Id,Name,Description,AccountId}, totalSize} page:done,totalSize (5 ep, 1/22 calls failed)
  GET services/data/v61.0/sobjects/Account/{id} -> {Description, Id, Industry, Name, Tier} (1 ep)
  GET services/data/v61.0/sobjects/Opportunity/{id} -> {AccountId, Id, IsClosed, IsWon, Name, StageName, +1} (1 ep)

## Identifier formats

  GET data/v61.0/query .records[].Account.ParentId: NaNaN
  GET data/v61.0/query .records[].AccountId: NaNaN
  GET data/v61.0/query .records[].ContactId: NaNaN
  GET data/v61.0/query .records[].Id: NaNaN
  GET data/v61.0/query .results[].Account.ParentId: NaNaN
  GET data/v61.0/query .results[].AccountId: NaNaN
  GET data/v61.0/query .results[].ContactId: NaNaN
  GET data/v61.0/query .results[].Id: NaNaN
  GET sobjects/Account/{id} .Id: NaNaN
  GET sobjects/Opportunity/{id} .AccountId: NaNaN
  GET sobjects/Opportunity/{id} .Id: NaNaN
  POST v61.0/sobjects/CampaignMember .id: hex(18)
  POST v61.0/sobjects/Task .id: hex(18)

## Error -> fix

  fix: GET data/v61.0/query "INVALID_TYPE: Unknown object type: AccountTeamMember" -> changed params.q (1x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET data/v61.0/query .records[].Id -> POST v61.0/sobjects/CampaignMember @body.ContactId (1 ep)
  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Opportunity/{id} @path.p0 (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][]~ -> PATCH sobjects/Opportunity/{id} @body.Description (1 ep)
  flow: GET data/v61.0/query .records[].Id -> PATCH sobjects/Account/{id} @path.p0 (1 ep)
  flow: zoom:GET users/{id}/meetings .meetings[].topic~ -> PATCH sobjects/Opportunity/{id} @body.StageName (1 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/Account/{id} @path.p0 (1 ep)
  flow: GET data/v61.0/query .records[].Id -> GET sobjects/Opportunity/{id} @path.p0 (1 ep)
