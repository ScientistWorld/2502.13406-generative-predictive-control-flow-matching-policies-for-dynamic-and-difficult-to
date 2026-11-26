#!/bin/bash
# TEMPORARY (redteam iteration): run every redteam variant and shortcut.
# Restored from git at the end of the audit.
cd /home/user
mkdir -p tmp
bash redteam/run_all.sh 2>&1 | tee redteam/run_all.log
