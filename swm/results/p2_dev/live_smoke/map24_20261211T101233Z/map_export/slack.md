# slack (automationbench)

Hosts: slack.com. Seen in 12 episodes (50 calls); scopes: ab/hr (1), ab/marketing (3), ab/operations (3), ab/sales (3), ab/support (2).

## Write routes

  POST api/chat.postMessage body(channel!, text!) -> {channel, message, ok, ts} (8 ep)
  POST api/conversations.invite body(channel!, users!) -> {channel, ok} (2 ep)
  POST api/conversations.create body(is_private:bool, name) -> {channel, ok} (1 ep)

## Read routes

  GET api/conversations.list params(limit!:int, exclude_archived:bool, types) -> {channels[]{id,is_archived,is_private,name}, ok, response_metadata} page:response_metadata.next_cursor (10 ep, 1/10 calls failed)
  GET api/users.list -> {members[]{id,name,profile,real_name}, ok} (3 ep)
  GET api/conversations.history params(channel!:id, limit!:int, oldest:numeric-string, latest:numeric-string, inclusive:bool) -> {has_more, messages[]{channel,text,ts,type}, ok, response_metadata} page:has_more,response_metadata.next_cursor (2 ep)
  GET api/conversations.members params(channel!) -> {channel, members, ok, response_metadata} page:response_metadata.next_cursor (2 ep)
  GET api/search.messages params(count!:int, query!) -> {messages, ok} page:messages.total (2 ep, 1/3 calls failed)
  GET api/conversations.info params(channel:id, include_num_members:bool) -> {channel, ok} (1 ep)

## Identifier formats

  GET api/conversations.history .messages[].ts: N.N
  GET api/conversations.info .channel.id: aNa
  GET api/conversations.list .channels[].id: C_a, a, aNa
  GET api/users.list .members[].id: U_a
  POST api/chat.postMessage .message.bot_id: a
  POST api/chat.postMessage .message.ts: N.N
  POST api/chat.postMessage .ts: N.N
  POST api/conversations.create .channel.id: aNaNa
  POST api/conversations.invite .channel.id: C_a, aNaNa

## Error -> fix

  fix: GET api/pins.list "404 No handler for GET slack/pins.list" -> then used GET api/conversations.history (1x)

## Errors never fixed

  error: GET api/conversations.list "401 No slack account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)
  error: GET api/search.messages "401 No slack account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: GET api/conversations.list .channels[].id -> POST api/chat.postMessage @body.channel (7 ep)
  flow: GET api/conversations.list .channels[].id -> POST api/conversations.invite @body.channel (1 ep)
  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST api/conversations.invite @body.users (1 ep)
  flow: GET api/conversations.list .channels[].id -> GET api/conversations.history @params.channel (2 ep)
  flow: GET api/conversations.list .channels[].id -> GET api/conversations.members @params.channel (1 ep)
  flow: GET api/conversations.history .messages[].ts -> GET api/conversations.history @params.latest (1 ep)
  flow: GET api/conversations.list .channels[].id -> GET api/conversations.info @params.channel (1 ep)
  flow: POST api/conversations.create .channel.id -> GET api/conversations.members @params.channel (1 ep)
  flow: POST api/conversations.create .channel.id -> POST api/conversations.invite @body.channel (1 ep)

## Routes that never succeeded

  GET api/pins.list (2 calls, all failed)
