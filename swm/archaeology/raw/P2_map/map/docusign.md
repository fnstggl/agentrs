# docusign (automationbench)

Hosts: demo.docusign.net. Seen in 11 episodes (44 calls); scopes: ab/sales (11).

## Write routes

  POST restapi/v2.1/accounts/default/envelopes body(emailSubject!, status!, templateId!, templateRoles[].email!:email, templateRoles[].name!) -> {envelopeId, status, statusDateTime, uri} (5 ep)
  PUT restapi/v2.1/accounts/default/envelopes/{id} body(status!, voidedReason!) -> {certificateUri, documentsUri, emailSubject, envelopeId, envelopeUri, lastModifiedDateTime, +8} (3 ep)

## Read routes

  GET restapi/v2.1/accounts/default/templates params(count:int) -> {endPosition, envelopeTemplates[]{created,description,documents,emailBlurb}, resultSetSize, startPosition, totalSetSize} page:envelopeTemplates[].pageCount (10 ep)
  GET restapi/v2.1/accounts/default/envelopes/{id} params(include) -> {certificateUri, documentsUri, emailSubject, envelopeId, envelopeUri, lastModifiedDateTime, +9} (6 ep)
  GET restapi/v2.1/accounts/default/templates/{id} -> {created, description, documents, emailBlurb, emailSubject, fields, +10} page:pageCount (5 ep)
  GET restapi/v2.1/accounts/default/envelopes params(from_date!:date, count:int, to_date:date, from_to_status, include) -> {endPosition, envelopes[]{certificateUri,documentsUri,emailSubject,envelopeId}, nextUri, previousUri, resultSetSize, startPosition, +1} (4 ep)

## Identifier formats

  GET accounts/default/envelopes .envelopes[].customFields.deal_id: NaNaN
  GET accounts/default/envelopes .envelopes[].envelopeId: ds_a_a_N, env_a_N, env_a_a_aNaN
  GET default/envelopes/{id} .envelopeId: uuid, env_a_N, env_a
  GET default/envelopes/{id} .recipients.signers[].recipientId: digits(1)
  GET default/envelopes/{id} .templateId: tmpl_a, tmpl_a_N
  GET accounts/default/templates .envelopeTemplates[].templateId: ds_a_a_N, tmpl_a, tmpl_a_N
  GET default/templates/{id} .templateId: tmpl_a, tmpl_a_N
  POST accounts/default/envelopes .envelopeId: uuid
  PUT default/envelopes/{id} .envelopeId: env_a_N
  PUT default/envelopes/{id} .recipients.signers[].recipientId: digits(1)
  PUT default/envelopes/{id} .templateId: tmpl_a_N

## Error -> fix

  (none)

## Errors never fixed

  (none)

## Data flow (value used here came from)

  flow: GET accounts/default/templates .envelopeTemplates[].templateId -> POST accounts/default/envelopes @body.templateId (5 ep)
  flow: GET default/envelopes/{id} .status -> POST accounts/default/envelopes @body.status (3 ep)
  flow: GET default/envelopes/{id} .recipients.signers[].email -> POST accounts/default/envelopes @body.templateRoles[].email (3 ep)
  flow: GET default/envelopes/{id} .recipients.signers[].name -> POST accounts/default/envelopes @body.templateRoles[].name (3 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> PUT default/envelopes/{id} @path.p0 (3 ep)
  flow: salesforce:GET data/v61.0/query .records[].Email -> POST accounts/default/envelopes @body.templateRoles[].email (2 ep)
  flow: salesforce:GET data/v61.0/query .records[].Name -> POST accounts/default/envelopes @body.templateRoles[].name (1 ep)
  flow: gmail:GET {id}/messages/{id} .body_plain~ -> POST accounts/default/envelopes @body.templateRoles[].tabs.textTabs[].value (1 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> POST accounts/default/envelopes @body.templateRoles[].tabs.textTabs[].value (1 ep)
  flow: GET accounts/default/templates .envelopeTemplates[].templateId -> GET default/templates/{id} @path.p0 (5 ep)
  flow: POST accounts/default/envelopes .envelopeId -> GET default/envelopes/{id} @path.p0 (3 ep)
  flow: gmail:GET {id}/messages/{id} .subject~ -> GET default/envelopes/{id} @path.p0 (3 ep)
  flow: POST accounts/default/envelopes .status -> POST accounts/default/envelopes @body.status (1 ep)
  flow: GET accounts/default/envelopes .envelopes[].envelopeId -> GET default/envelopes/{id} @path.p0 (1 ep)
  flow: salesforce:GET data/v61.0/query .records[].CreatedDate~ -> GET accounts/default/envelopes @params.from_date (1 ep)
