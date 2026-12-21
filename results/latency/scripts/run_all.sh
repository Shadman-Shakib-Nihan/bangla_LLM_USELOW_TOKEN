#!/bin/zsh
# Runs the benchmark twice (battery_run1, battery_run2; labelled battery by user decision), one process per stage, under caffeinate.
# Power source is logged every 5 s and before/after each stage; (battery runs are kept and labelled, by user decision of 2026-12-21).
cd "$(dirname $0)/../../.."
L=results/latency; PY=bangla-rag/.venv/bin/python; mkdir -p $L/raw
( while true; do echo "$(date -u +%FT%TZ) $(pmset -g batt | head -1)" >> $L/power_log.txt; sleep 5; done ) &
POLL=$!
for RUN in ${@:-battery_run1 battery_run2}; do
  echo "$(date -u +%FT%TZ) START $RUN $(pmset -g batt | head -1)" >> $L/power_log.txt
  for ST in retrieval M1 M2 M3 M4; do
    echo "$(date -u +%FT%TZ) $RUN $ST before: $(pmset -g batt | head -1)" >> $L/power_log.txt
    PYTHONDONTWRITEBYTECODE=1 caffeinate -i $PY $L/scripts/bench.py $ST $RUN 2>&1 | grep -v -i warn | grep "^\[" 
    echo "$(date -u +%FT%TZ) $RUN $ST after: $(pmset -g batt | head -1)" >> $L/power_log.txt
  done
  echo "$(date -u +%FT%TZ) END $RUN $(pmset -g batt | head -1)" >> $L/power_log.txt
done
kill $POLL
