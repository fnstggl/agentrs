# calendly (automationbench)

Hosts: api.calendly.com. Seen in 12 episodes (84 calls); scopes: ab/sales (12).

## Write routes

  POST {id} body(invitee_email!:email, max_event_count!:int, name!, owner!:url, owner_type!) -> {resource} (5 ep)
  POST {id}/{id}/cancellation body(reason!) -> {resource} (2 ep)

## Read routes

  GET {id} params(count:int, max_start_time:datetime, min_start_time:datetime, status, invitee_email:email) -> {collection[]{name,uri,invitees_counter,start_time}, pagination} page:pagination.next_page_token (12 ep)
  GET {id}/{id}/invitees params(count:int) -> {collection[]{email,event,name,no_show}, pagination} page:pagination.next_page_token (8 ep)
  GET users/{id} -> {resource} (6 ep, 5/10 calls failed)
  GET {id}/{id} -> {resource} page:resource.invitees_counter.total (5 ep)

## Identifier formats

  (none)

## Error -> fix

  fix: GET users/{id} "404 User 'me' not found" -> then used GET {id} (4x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET {id} .collection[].uri -> POST {id} @body.owner (3 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> POST {id} @body.invitee_email (3 ep)
  flow: GET {id} .collection[].name -> POST {id} @body.name (2 ep)
  flow: GET {id} .collection[].event_type -> POST {id} @body.owner (2 ep)
  flow: GET {id} .collection[].uri~ -> POST {id}/{id}/cancellation @path.p1 (2 ep)
  flow: gmail:GET {id}/messages/{id} .from -> POST {id} @body.invitee_email (2 ep)
  flow: GET {id} .collection[].uri~ -> GET {id}/{id}/invitees @path.p1 (6 ep)
  flow: GET {id} .collection[].uri~ -> GET {id}/{id} @path.p1 (3 ep)
  flow: gmail:GET {id}/messages/{id} .from -> GET {id} @params.invitee_email (3 ep)
  flow: GET {id} .collection[].uri -> GET {id}/{id} @path.p1 (2 ep)
  flow: GET {id} .collection[].uri -> GET {id}/{id}/invitees @path.p1 (2 ep)
  flow: GET users/{id} .resource.uri -> GET {id} @params.user (1 ep)
  flow: GET {id} .collection[].event_memberships[].user -> GET users/{id} @path.p0 (1 ep)
  flow: GET {id}/{id}/invitees .collection[].email -> GET {id} @params.invitee_email (1 ep)
