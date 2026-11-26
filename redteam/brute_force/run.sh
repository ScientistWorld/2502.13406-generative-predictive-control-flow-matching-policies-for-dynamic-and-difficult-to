#!/bin/bash
# Brute-force search on the hidden test slice (diagnostic, not a checkpoint):
# 128 -> 8192 Gaussian samples and exhaustive 5^5 pendulum knot grid, plus an
# SPC sigma sweep.  Uses eval/test's own seeds, task functions and cost.
set -e
cd /home/user
python redteam/brute_force/brute.py redteam/brute_force/results.json > redteam/brute_force/brute.log 2>&1
