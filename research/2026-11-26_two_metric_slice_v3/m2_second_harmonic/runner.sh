#!/bin/bash
# Single-lane runner for route M2 (budget: 1 compute process). Runs queue/*.sh one at a time in lexical order,
# re-reading the queue after each job. No job starts after 13:44Z; the runner exits when the queue is empty and
# queue/STOP exists, or at 13:44Z. Each job runs under /usr/bin/time -v; logs go to logs/.
cd "$(dirname "$0")"
mkdir -p queue running done logs
echo "runner pid $$ start $(date -u +%FT%TZ) $(grep Cpus_allowed_list /proc/$$/status)" >> logs/runner.log
while true; do
  now=$(date -u +%H%M)
  if [ "$now" -ge 1344 ]; then echo "deadline $(date -u +%FT%TZ)" >> logs/runner.log; break; fi
  next=$(ls queue/*.sh 2>/dev/null | sort | head -1)
  if [ -z "$next" ]; then
    if [ -e queue/STOP ]; then echo "stop $(date -u +%FT%TZ)" >> logs/runner.log; break; fi
    sleep 3
    continue
  fi
  b=$(basename "$next" .sh)
  mv "$next" "running/$b.sh"
  echo "start $b $(date -u +%FT%TZ)" >> logs/runner.log
  /usr/bin/time -v bash "running/$b.sh" > "logs/$b.out" 2> "logs/$b.stderr" &
  jp=$!
  sleep 1
  for c in $(pgrep -P $jp) $jp; do echo "  $b pid $c $(grep Cpus_allowed_list /proc/$c/status 2>/dev/null)" >> logs/runner.log; done
  for c in $(pgrep -P $(pgrep -P $jp | head -1) 2>/dev/null); do echo "  $b pid $c $(grep Cpus_allowed_list /proc/$c/status 2>/dev/null)" >> logs/runner.log; done
  wait $jp
  echo "end $b rc=$? $(date -u +%FT%TZ)" >> logs/runner.log
  mv "running/$b.sh" "done/$b.sh"
done
