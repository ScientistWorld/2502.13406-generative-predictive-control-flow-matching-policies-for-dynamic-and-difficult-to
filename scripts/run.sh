#!/bin/bash
# Hardening verification job: trains the reference (scripts/method.sh settings,
# into checkpoints/), seed reruns, better/weaker variants and shortcut
# submissions, scores everything through the hidden test, and rescoring the
# reference alone at the end.  See redteam/hardening/run_all.sh.
set -u
cd /home/user
bash redteam/hardening/run_all.sh 2>&1 | tee redteam/hardening/logs/run_all.log
