#!/bin/bash
# Download all data and models needed for this environment.
#
# Estimated total download size: 0 MB
# Estimated disk usage after extraction: negligible
#
# This reproduction generates pendulum training data in simulation and uses no
# external datasets or pretrained model weights. The upstream code URL from the
# paper was verified with `git ls-remote https://github.com/vincekurtz/gpc HEAD`;
# this environment keeps a compact clean-room implementation of the algorithm.

set -e

cd /home/user
mkdir -p data/downloads
echo "No external downloads required."
