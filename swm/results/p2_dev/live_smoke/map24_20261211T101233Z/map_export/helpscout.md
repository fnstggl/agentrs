# helpscout (automationbench)

Hosts: api.helpscout.net. Seen in 1 episodes (17 calls); scopes: ab/support (1).

## Write routes

  (none)

## Read routes

  GET v2/conversations params(status!, page:numeric-string, limit:numeric-string, mailbox:id, offset:numeric-string) -> {conversations[]{assigned_to,created_at,customer_email,customer_id}, count} (1 ep)
  GET v2/mailboxes -> {count, mailboxes[]{created_at,email,id,name}} (1 ep)

## Identifier formats

  GET v2/conversations .conversations[].customer_id: gap_aN
  GET v2/conversations .conversations[].id: gap_aN, hs_a_a_N
  GET v2/conversations .conversations[].mailbox_id: gap_aN
  GET v2/mailboxes .mailboxes[].id: gap_aN

## Error -> fix

  fix: GET v2/conversations/{id} "404 No handler for GET <id>" -> then used GET v2/conversations (1x)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET v2/conversations .conversations[].mailbox_id -> GET v2/conversations @params.mailbox (1 ep)
  flow: GET v2/conversations .conversations[].id -> GET v2/conversations @params.query (1 ep)
  flow: GET v2/conversations .conversations[].status -> GET v2/conversations @params.status (1 ep)
  flow: GET v2/conversations .conversations[].tags[] -> GET v2/conversations @params.tag (1 ep)

## Routes that never succeeded

  GET v2/conversations/{id} (2 calls, all failed)
