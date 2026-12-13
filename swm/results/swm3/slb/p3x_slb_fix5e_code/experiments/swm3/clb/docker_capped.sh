#!/bin/bash
# docker, with a memory and CPU ceiling on every container the benchmark starts (mini-swe-agent's DockerEnvironment
# takes its executable from MSWEA_DOCKER_EXECUTABLE). The VM is shared with live runs: a task container that
# outgrows the ceiling is killed inside its own cgroup instead of pushing the VM into its OOM killer.
if [ "${1:-}" = "run" ]; then
    shift
    exec docker run --memory="${CLB_CONTAINER_MEM:-320m}" --memory-swap="${CLB_CONTAINER_MEM:-320m}" --cpus=1 --pids-limit=128 "$@"
fi
exec docker "$@"
