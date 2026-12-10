id: s-create-task-in-section-v1
kind: skill
status: retired
brief: skill create_task_in_section: Creates a task in an Asana project and places it in the named section. Looks up the section GID by name within the project, creates the task with the given name, due date, and tags, then adds it to that section. Returns a summary with the new task GID, section
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#10", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#19"]
evidence_for: ["ev:s-create-task-in-section-v1:0"]
evidence_against: ["ev:s-create-task-in-section-v1:1"]
tags: ["skill", "candidate", "asana.sections.addTask"]
owner: skills
payload_type: skills.record/1
payload_sha256: cc384b2c556a8a0ffb123f503722c825c8daf5bed010e10a38104480659bf7e0
meta: {"name": "create_task_in_section", "repairs": 0, "route_default": "skip", "signature": "create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 1}

Creates a task in an Asana project and places it in the named section. Looks up the section GID by name within the project, creates the task with the given name, due date, and tags, then adds it to that section. Returns a summary with the new task GID, section GID, task name, and project GID.

Signature: create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: asana.sections.getForProject, asana.tasks.create, asana.sections.addTask
