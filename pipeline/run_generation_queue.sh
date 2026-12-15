#!/usr/bin/env bash
# Runs the remaining generation steps one after another (never in parallel: 16 GB RAM).
# Each step retries up to 20 times, 10 min apart; all steps resume where they stopped.
# Progress: E:\physionet\vlm_outputs\queue.log (timestamps and step names only).
# Start detached:  bash run_generation_queue.sh   (rerun the same command after a reboot)
cd "$(dirname "$0")" || exit 1
PY=.venv/Scripts/python.exe
OUT=/e/physionet/vlm_outputs
Q=$OUT/queue.log

kill_stale_llama() {
  # only the llama-server started from E:\vlm_models (this project's), never anything else
  powershell -NoProfile -Command 'Get-CimInstance Win32_Process -Filter "Name=''llama-server.exe''" | Where-Object { $_.CommandLine -match "vlm_models" } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }' >/dev/null 2>&1
}

retry() {
  local name=$1 log=$2; shift 2
  for a in $(seq 1 20); do
    [[ $name == medgemma* ]] && kill_stale_llama
    echo "$(date '+%F %T') $name attempt $a start" >>"$Q"
    if "$PY" "$@" >>"$log" 2>&1; then
      echo "$(date '+%F %T') $name done" >>"$Q"; return 0
    fi
    echo "attempt $a failed $(date)" >>"$log"
    echo "$(date '+%F %T') $name attempt $a failed" >>"$Q"
    sleep 600
  done
  echo "$(date '+%F %T') $name GAVE UP after 20 attempts" >>"$Q"; return 1
}

echo "$(date '+%F %T') queue start" >>"$Q"
retry cnn_rnn_train    "$OUT/cnn_rnn_train.log"    run_cnn_rnn.py --train-only    || exit 1
retry cnn_rnn_generate "$OUT/cnn_rnn_generate.log" run_cnn_rnn.py --generate-only || exit 1
retry medgemma_q4      "$OUT/medgemma_run.log"     run_medgemma.py                || exit 1
retry medgemma_q8      "$OUT/medgemma_q8.log"      run_medgemma.py --quant q8     || exit 1
echo "$(date '+%F %T') queue finished" >>"$Q"
