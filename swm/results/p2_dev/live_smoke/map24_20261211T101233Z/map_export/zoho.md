# zoho (automationbench)

Hosts: desk.zoho.com. Seen in 3 episodes (41 calls); scopes: ab/support (3).

## Write routes

  POST api/v1/tickets/{id}/comments body(content!, contentType!, isPublic!:bool) -> {content, createdAt, id, isPublic} (1 ep)
  PUT api/v1/tickets/{id} body(category!, classification!, priority!) -> {account_id, assignee_id, category, channel, classification, comments[]{commenter_id,content,created_at,id}, +11} (1 ep)

## Read routes

  GET api/v1/tickets params(query, limit:int, page:int) -> {[]{account_id,assignee_id,category,channel,classification}} (3 ep)
  GET api/v1/accounts params(accountId, accountName) -> {[]{account_name,created_at,description,id,industry}} (1 ep)

## Identifier formats

  GET api/v1/accounts .[].id: zra_a
  GET api/v1/tickets .[].account_id: za_aN, zra_a
  GET api/v1/tickets .[].contact_id: zrkc_N, cat_aN
  GET api/v1/tickets .[].id: zd_a_N, zt_aN, zrk_N
  POST tickets/{id}/comments .id: digits(18)
  PUT v1/tickets/{id} .comments[].id: digits(18)
  PUT v1/tickets/{id} .contact_id: cat_aN
  PUT v1/tickets/{id} .id: cat_aN

## Error -> fix

  fix: GET v1/tickets/{id} "404 No handler for GET <id>" -> then used GET api/v1/tickets (1x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET api/v1/tickets .[].id -> POST tickets/{id}/comments @path.p0 (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> PUT v1/tickets/{id} @body.category (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> PUT v1/tickets/{id} @body.classification (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> PUT v1/tickets/{id} @body.priority (1 ep)
  flow: GET api/v1/tickets .[].id -> PUT v1/tickets/{id} @path.p0 (1 ep)
  flow: GET api/v1/tickets .[].account_id -> GET api/v1/accounts @params.accountId (1 ep)
  flow: POST tickets/{id}/comments .content -> POST tickets/{id}/comments @body.content (1 ep)
  flow: GET api/v1/tickets .[].id -> GET api/v1/tickets @params.query (1 ep)
  flow: GET api/v1/tickets .[].id~ -> GET api/v1/tickets @params.query (1 ep)

## Routes that never succeeded

  GET v1/tickets/{id} (1 calls, all failed)
