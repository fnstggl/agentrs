# asana (automationbench)

Hosts: app.asana.com. Seen in 2 episodes (7 calls); scopes: ab/marketing (1), ab/operations (1).

## Write routes

  POST api/1.0/sections/{id}/addTask body(task:numeric-string) -> {data} (1 ep)
  POST api/1.0/tasks body(due_on:date, name, notes, workspace, projects[]) -> {data} (1 ep)
  POST api/1.0/tasks/{id}/addTag body(tag) -> {data} (1 ep)

## Read routes

  GET api/1.0/projects/{id}/sections -> {data[]{gid,name,project}} (1 ep)

## Identifier formats

  GET projects/{id}/sections .data[].gid: sec_a
  POST api/1.0/tasks .data.gid: digits(16)

## Error -> fix

  (none)

## Errors never fixed

  error: GET 1.0/tasks/{id} "404 No handler for GET <id>" (1x, never fixed)
  error: GET api/1.0/workspaces "401 No asana account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)
  error: GET workspaces/{id}/tags "404 No handler for GET <id>" (1x, never fixed)

## Data flow (value used here came from)

  flow: GET projects/{id}/sections .data[].gid -> POST sections/{id}/addTask @path.p0 (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST api/1.0/tasks @body.due_on (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST api/1.0/tasks @body.name (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST tasks/{id}/addTag @body.tag (1 ep)
  flow: POST api/1.0/tasks .data.gid -> POST sections/{id}/addTask @body.task (1 ep)
  flow: POST api/1.0/tasks .data.gid -> POST tasks/{id}/addTag @path.p0 (1 ep)

## Routes that never succeeded

  GET 1.0/tasks/{id} (1 calls, all failed)
  GET api/1.0/workspaces (1 calls, all failed)
  GET workspaces/{id}/tags (1 calls, all failed)
