# googleapis (automationbench)

Hosts: www.googleapis.com. Seen in 20 episodes (30 calls); scopes: ab/finance (4), ab/hr (4), ab/marketing (4), ab/operations (2), ab/sales (3), ab/support (3).

## Write routes

  POST calendar/v3/calendars/primary/events body(description!, location!, summary!, end.dateTime!:datetime, end.timeZone!) -> {event, success} (2 ep)

## Read routes

  GET drive/v3/files params(pageSize!:int, fields, q) -> {files[]{alternateLink,id,kind,mimeType}, incompleteSearch, kind} (20 ep, 1/23 calls failed)
  GET calendar/v3/calendars/primary/events params(timeMax!:datetime, timeMin!:datetime) -> {events[]{attendees,calendarId,creator,end}, resultCount, success} (2 ep)
  GET calendar/v3/calendars/primary/events/{id} -> {event, success} (1 ep)

## Identifier formats

  GET calendars/primary/events .events[].calendarId: a
  GET calendars/primary/events .events[].id: evt_a_N
  GET primary/events/{id} .event.calendarId: a
  GET primary/events/{id} .event.id: hex(32)
  GET drive/v3/files .files[].id: ss_a, ss_a_a, ss_a_N
  POST calendars/primary/events .event.calendarId: a
  POST calendars/primary/events .event.id: hex(32)

## Error -> fix

  (none)

## Errors never fixed

  error: GET drive/v3/files "401 No <id> account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: sheets:GET spreadsheets/{id}/values:batchGet .valueRanges[].values[][] -> POST calendars/primary/events @body.location (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST calendars/primary/events @body.attendees[].displayName (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST calendars/primary/events @body.location (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> POST calendars/primary/events @body.attendees[].email (1 ep)
  flow: POST calendars/primary/events .event.end.dateTime -> POST calendars/primary/events @body.end.dateTime (1 ep)
  flow: POST calendars/primary/events .event.start.dateTime -> POST calendars/primary/events @body.start.dateTime (1 ep)
  flow: POST calendars/primary/events .event.id -> GET primary/events/{id} @path.p0 (1 ep)
