# docusign (automationbench)

Hosts: demo.docusign.net. Seen in 2 episodes (5 calls); scopes: ab/finance (1), ab/operations (1).

## Write routes

  POST restapi/v2.1/accounts/default/envelopes body(emailSubject!, status!, templateId!, templateRoles[].email!:email, templateRoles[].name!:email) -> {envelopeId, status, statusDateTime, uri} (1 ep)

## Read routes

  GET restapi/v2.1/accounts/default/templates params(search_text) -> {endPosition, envelopeTemplates[]{created,description,documents,emailBlurb}, resultSetSize, startPosition, totalSetSize} page:envelopeTemplates[].pageCount (1 ep)

## Identifier formats

  GET accounts/default/templates .envelopeTemplates[].templateId: ds_a_a_N, tpl_a_a
  POST accounts/default/envelopes .envelopeId: uuid

## Error -> fix

  (none)

## Errors never fixed

  error: GET accounts/default/envelopes "401 No docusign account is connected to this workspace (no credentials configured for this service)." (1x, never fixed)

## Data flow (value used here came from)

  flow: sheets:GET {id}/values/{id} .values[][] -> POST accounts/default/envelopes @body.templateRoles[].tabs.textTabs[].value (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST accounts/default/envelopes @body.templateRoles[].tabs.textTabs[].tabLabel (1 ep)
  flow: GET accounts/default/templates .envelopeTemplates[].templateId -> POST accounts/default/envelopes @body.templateId (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST accounts/default/envelopes @body.templateRoles[].email (1 ep)
  flow: sheets:GET {id}/values/{id} .values[][] -> POST accounts/default/envelopes @body.templateRoles[].name (1 ep)
  flow: POST accounts/default/envelopes .status -> POST accounts/default/envelopes @body.status (1 ep)

## Routes that never succeeded

  GET accounts/default/envelopes (1 calls, all failed)
