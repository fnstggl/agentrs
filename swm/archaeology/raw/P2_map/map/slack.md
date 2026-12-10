# slack (automationbench)

Hosts: slack.com. Seen in 51 episodes (167 calls); scopes: ab/sales (51).

## Write routes

  POST api/chat.postMessage body(channel!, text!, mrkdwn:bool) -> {channel, message, ok, ts} (20 ep, 3/23 calls failed)
  POST api/conversations.create body(name!, is_private:bool) -> {channel, ok} (2 ep)
  POST api/conversations.invite body(channel!:id, users!) -> {channel, ok} (2 ep)
  POST api/conversations.setTopic body(channel!:id, topic!) -> {channel, ok} (2 ep)

## Read routes

  GET api/conversations.list params(limit:int, types, exclude_archived:bool, channel:id) -> {channels[]{id,is_archived,is_private,name}, ok, response_metadata} page:response_metadata.next_cursor (49 ep, 6/51 calls failed)
  GET api/conversations.history params(channel!:id, limit!:int, oldest:numeric-string, latest:numeric-string, inclusive:bool) -> {has_more, messages[]{channel,text,ts,type}, ok, response_metadata} page:has_more,response_metadata.next_cursor (19 ep, 1/49 calls failed)
  GET api/search.messages params(count!:int, query!) -> {messages, ok} page:messages.total (12 ep, 1/26 calls failed)
  GET api/users.list -> {members[]{id,name,profile,real_name}, ok} (4 ep)
  GET api/users.lookupByEmail params(email!:email) -> {ok, user} (1 ep)
  GET api/conversations.replies params(channel!:id, limit!:int, ts!:numeric-string) -> {has_more, messages[]{channel,text,thread_ts,ts}, ok, response_metadata} page:has_more,response_metadata.next_cursor (1 ep)
  GET api/conversations.info params(channel:id) -> {channel, ok} (1 ep)
  GET api/conversations.members params(channel:id) -> {channel, members, ok, response_metadata} page:response_metadata.next_cursor (1 ep)

## Identifier formats

  GET api/conversations.history .messages[].bot_id: a
  GET api/conversations.history .messages[].ts: N.N
  GET api/conversations.info .channel.id: aNa
  GET api/conversations.list .channels[].id: C_a, aNa, C_a_a
  GET api/conversations.replies .messages[].ts: N.N
  GET api/search.messages .messages.matches[].ts: N.N
  GET api/users.list .members[].id: U_a
  GET api/users.lookupByEmail .user.id: U_a
  POST api/chat.postMessage .message.bot_id: a
  POST api/chat.postMessage .message.ts: N.N
  POST api/chat.postMessage .ts: N.N
  POST api/conversations.create .channel.id: aNaNa
  POST api/conversations.invite .channel.id: aNaNa
  POST api/conversations.setTopic .channel.id: aNaNa

## Error -> fix

  fix: GET api/conversations.history "Channel '<value>' not found" -> changed params.channel (1x)
  fix: POST api/chat.postMessage "400 Invalid JSON: Unterminated string starting at: line <id> column <id> (char <id>)" -> added body.channel, body.text; removed body (1x)
  fix: GET api/pins.list "404 No handler for GET slack/pins.list" -> then used GET api/users.list (1x)

## Errors never fixed

  error: GET api/conversations.list "401 No slack account is connected to this workspace (no credentials configured for this service)." (6x, never fixed)
  error: POST api/chat.postMessage "401 No slack account is connected to this workspace (no credentials configured for this service)." (2x, never fixed)
  error: GET api/search.messages "401 No slack account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: GET api/conversations.list .channels[].id -> POST api/chat.postMessage @body.channel (15 ep)
  flow: GET api/conversations.list .channels[].id -> GET api/conversations.history @params.channel (19 ep)
  flow: GET api/conversations.history .messages[].ts~ -> GET api/conversations.history @params.latest (2 ep)
  flow: GET api/conversations.history .messages[].ts -> GET api/conversations.history @params.latest (2 ep)
  flow: POST api/conversations.create .channel.id -> POST api/chat.postMessage @body.channel (2 ep)
  flow: POST api/conversations.create .channel.id -> POST api/conversations.invite @body.channel (2 ep)
  flow: POST api/conversations.create .channel.id -> POST api/conversations.setTopic @body.channel (2 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> GET api/users.lookupByEmail @params.email (1 ep)
  flow: GET api/conversations.list .channels[].id -> GET api/conversations.replies @params.channel (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][]~ -> GET api/search.messages @params.query (1 ep)
  flow: GET api/conversations.history .messages[].ts -> GET api/conversations.replies @params.ts (1 ep)
  flow: GET api/conversations.list .channels[].id -> GET api/conversations.info @params.channel (1 ep)
  flow: GET api/search.messages .messages.matches[].ts -> GET api/conversations.replies @params.ts (1 ep)
  flow: POST api/conversations.create .channel.id -> GET api/conversations.list @params.channel (1 ep)
  flow: POST api/conversations.create .channel.id -> GET api/conversations.members @params.channel (1 ep)

## Routes that never succeeded

  GET api/pins.list (1 calls, all failed)
