#!/bin/bash
for p in $(pgrep -f "lc/main/resume.sh|\./resume.sh"); do kill $p; done
/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/lc/killruns.sh "lc/main/p"
