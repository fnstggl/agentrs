id: s-create-task-in-section-v5
kind: skill
status: retired
brief: skill create_task_in_section: Ensures a task with the given name exists in an Asana project and is placed in the named section. Resolves the section GID by name from the project's sections endpoint, looks for an existing task with the requested name first in the section's task list and the
derived_from: ["trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#0", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#2", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#10", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#18", "trace:ab_pilot_swm_s0/learn_0003_operations_asana_fire_drill#19"]
evidence_against: ["ev:s-create-task-in-section-v5:0"]
tags: ["skill", "candidate", "asana.sections.addTask"]
owner: skills
payload_type: skills.record/1
payload_sha256: 6ba4a55e592f3ac8d2e7a9322e3a070b02cfd4f2c67f8800ee85a67d91c5d840
meta: {"name": "create_task_in_section", "repairs": 1, "route_default": "skip", "signature": "create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict", "skill_status": "candidate", "uses_failed": 0, "uses_ok": 0, "version": 5}

Ensures a task with the given name exists in an Asana project and is placed in the named section. Resolves the section GID by name from the project's sections endpoint, looks for an existing task with the requested name first in the section's task list and then in the project's task list, otherwise creates the task in the project (optional due date, tag names resolved through the workspace's tags endpoint). It then adds the task to the section via the section's addTask endpoint and reads the section's task list back to confirm the task is present. Returns a summary with the task GID, section GID, task name, project GID and whether a new task was created.

Signature: create_task_in_section(workspace: str, project_gid: str, section_name: str, task_name: str, due_on: str | None = None, tag_names: list[str] | None = None) -> dict
Evidence: status candidate; some effects cannot be read back (checked by request equivalence only)
Effects: asana.sections.getForProject, asana.tasks.create, asana.sections.addTask
