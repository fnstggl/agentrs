id: s-create-task-in-section-v3
kind: skill
status: retired
brief: skill create_task_in_section: Ensures a task with the given name exists in an Asana project and is placed in the named section. Resolves the section GID by name, searches the section, the workspace (by task name search), and the project for an existing task with that name, reuses it if fou
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#10", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#19"]
evidence_against: ["ev:s-create-task-in-section-v3:0"]
tags: ["skill", "candidate", "asana.sections.addTask"]
owner: skills
payload_type: skills.record/1
payload_sha256: d53ebb5ac231dcc664677a742d76838136e83588853c8ddef67ce6fdb4460316
meta: {"name": "create_task_in_section", "repairs": 1, "route_default": "skip", "signature": "create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 3}

Ensures a task with the given name exists in an Asana project and is placed in the named section. Resolves the section GID by name, searches the section, the workspace (by task name search), and the project for an existing task with that name, reuses it if found, otherwise creates the task (with optional due date and resolved tags), then adds it to the section via addTask and reads the section back to confirm presence. Returns a summary with task GID, section GID, task name, project GID, and whether a new task was created.

Signature: create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: asana.sections.getForProject, asana.tasks.create, asana.sections.addTask
