id: s-create-task-in-section-v2
kind: skill
status: retired
brief: skill create_task_in_section: Ensures a task with the given name exists in an Asana project and is placed in the named section. Resolves the section GID by name inside the project, reuses an existing task in that section or project when one already carries the requested name, otherwise cre
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#10", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#19"]
evidence_against: ["ev:s-create-task-in-section-v2:0"]
tags: ["skill", "candidate", "asana.sections.addTask"]
owner: skills
payload_type: skills.record/1
payload_sha256: a67414f286ca75a267b80e9c30a8c0cf58dc4d2c52793522eef58315ad2905f4
meta: {"name": "create_task_in_section", "repairs": 1, "route_default": "skip", "signature": "create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 2}

Ensures a task with the given name exists in an Asana project and is placed in the named section. Resolves the section GID by name inside the project, reuses an existing task in that section or project when one already carries the requested name, otherwise creates the task (with optional due date and tags) in the project, then adds it to the section via the section's addTask endpoint and reads the section back to confirm the task is present. Returns a summary with the task GID, section GID, task name, project GID and whether a new task was created.

Signature: create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: asana.sections.getForProject, asana.tasks.create, asana.sections.addTask
