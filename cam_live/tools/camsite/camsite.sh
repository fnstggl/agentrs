#!/bin/bash
utils=/opt/supervisor-scripts/utils
. "${utils}/logging.sh"
. "${utils}/environment.sh"
cd /workspace/camsite
pty python3 /opt/camsite/serve.py 10100 2>&1
