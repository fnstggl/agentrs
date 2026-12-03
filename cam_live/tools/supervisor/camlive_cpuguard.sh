#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
exec python3 -u /opt/supervisor-scripts/camlive_cpuguard.py
