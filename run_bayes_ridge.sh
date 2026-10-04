#!/bin/bash
# Steps 1-3 of the Bayesian-readout brief; logs at repo root like earlier rounds.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY exp2d/bayes_ridge_run.py --stage eca --width 63 > bayes_ridge_eca_w63.log 2>&1
$PY exp2d/bayes_ridge_run.py --stage eca --width 64 > bayes_ridge_eca_w64.log 2>&1
$PY exp2d/bayes_ridge_run.py --stage ca2d > bayes_ridge_ca2d.log 2>&1
