#!/bin/bash
# Shared-lag round, restart after the empty-model fix: Step H then Step R (T already passed its gate).
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY exp2d/shared_lag_stepH.py > shared_lag_H.log 2>&1 || exit 1
$PY exp2d/shared_lag_stepR.py > shared_lag_R.log 2>&1 || exit 1
echo PIPELINE_DONE > shared_lag_done.flag
