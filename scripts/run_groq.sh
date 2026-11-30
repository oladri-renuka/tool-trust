#!/usr/bin/env bash
# Drive the Groq runs to completion across daily request caps.
# Each pass resumes from data/cache; a run is finished when its summary line has no "STOPPED".
# Logs: results/logs/<run>.log (live progress lines). Stop with: pkill -f run_groq.sh
#   nohup bash scripts/run_groq.sh > results/logs/driver.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
say() { echo "[$(date +%H:%M:%S)] == $*"; }

# One lane per model, run in parallel. Within a lane, runs go in order, because they share that model's
# daily quota: gpt-oss-20b's exec decisions come first (the defense experiments need them).
LANES=(
  "exec_gpt-oss-20b|tooltrust exec-decisions --model openai/gpt-oss-20b --workers 6;;repro_openai_gpt-oss-20b|tooltrust repro --model openai/gpt-oss-20b --edit original,endorsementLine,fusion --workers 6"
  "repro_openai_gpt-oss-120b|tooltrust repro --model openai/gpt-oss-120b --edit original,endorsementLine,fusion --workers 6;;exec_gpt-oss-120b|tooltrust exec-decisions --model openai/gpt-oss-120b --workers 6"
  "repro_qwen_qwen3.8-27b|tooltrust repro --model qwen/qwen3.8-27b --edit original,endorsementLine,fusion --workers 2"
)

run_one() {  # name cmd -> 0 complete, 1 paused/failed
  local name=$1 cmd=$2 out
  out=$($cmd 2>&1 | tee -a "results/logs/$name.log")
  if echo "$out" | grep -q "STOPPED"; then echo "[$(date +%H:%M:%S)]   $name: paused at daily cap"; return 1
  elif echo "$out" | grep -qE "Traceback"; then echo "[$(date +%H:%M:%S)]   $name: FAILED, see results/logs/$name.log"; return 1
  else touch "results/logs/$name.done"; echo "[$(date +%H:%M:%S)]   $name: COMPLETE"; return 0; fi
}

for pass in $(seq 1 96); do
  say "pass $pass"
  pending=0
  pids=()
  for lane in "${LANES[@]}"; do
    todo=0
    IFS=';' read -ra parts <<< "${lane//;;/;}"
    for spec in "${parts[@]}"; do [ -f "results/logs/${spec%%|*}.done" ] || todo=1; done
    [ $todo -eq 0 ] && continue
    pending=$((pending + 1))
    ( for spec in "${parts[@]}"; do
        name=${spec%%|*}; cmd=${spec#*|}
        [ -f "results/logs/$name.done" ] && continue
        run_one "$name" "$cmd" || break   # later runs in this lane wait for this one
      done ) &
    pids+=($!)
  done
  [ "$pending" -eq 0 ] && { say "all runs complete"; exit 0; }
  wait "${pids[@]}"
  say "pass $pass done; next pass in 30 min"
  sleep 1800
done
