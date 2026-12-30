#!/usr/bin/env bash
set -eu
source "$(dirname "$0")/env.sh"
"$py" probe.py random 660001 8 50 >logs/random50.log 2>&1
"$py" probe.py random 660001 8 150 >logs/random150.log 2>&1 &
extended=$!
"$py" probe.py org 660001 8 50 >logs/org50.log 2>&1 &
alternative=$!
"$py" probe.py fixed 660001 1 50 --video >logs/fixed.log 2>&1
wait "$extended"
wait "$alternative"
"$py" probe.py random 660001 1 50 --video >logs/video.log 2>&1
for kind in random org; do
 if "$py" -c 'import json,glob,sys;sys.exit(0 if any(json.load(open(p))["stages"]["stable"] for p in glob.glob("evaluation/"+sys.argv[1]+"_50_66000?.json")) else 1)' "$kind"; then
   "$py" probe.py "$kind" 670001 30 50 >"logs/${kind}_30.log" 2>&1
 fi
done
