#!/bin/bash
# Shared-lag round: Test bed T, gate on T1/T2, then Step H, then Step R.
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY exp2d/shared_lag_testbed_T.py > shared_lag_T.log 2>&1 || exit 1
$PY exp2d/shared_lag_report_T.py > shared_lag_T_report.log 2>&1 || { echo "GATE FAILED" >> shared_lag_T_report.log; exit 1; }
$PY exp2d/shared_lag_stepH.py > shared_lag_H.log 2>&1 || exit 1
$PY exp2d/shared_lag_stepR.py > shared_lag_R.log 2>&1 || exit 1
echo PIPELINE_DONE > shared_lag_done.flag
