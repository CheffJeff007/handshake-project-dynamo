#!/bin/bash
set -euo pipefail

if pytest /tests/test_outputs.py -rA --ctrf /tmp/ctrf.json; then
  echo 1 > /tmp/reward.txt
else
  echo 0 > /tmp/reward.txt
  exit 1
fi
