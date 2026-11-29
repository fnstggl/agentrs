#!/bin/bash
until grep -q "hold 1" /workspace/camlive/runs/cam_live/lc/main_gpu/driver.log 2>/dev/null; do sleep 10; done
date -u +%H:%M; cat /workspace/camlive/runs/cam_live/lc/main_gpu/driver.log
