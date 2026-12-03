#!/usr/bin/env bash
# Strata-V100 official-main single-concurrency launcher for the dual V100 host.
#
# This launcher uses the CUDA 12 / sm_70 binary built from the
# jmnargi/Strata-V100 main snapshot on branch strata-v100-official.
#
# Usage:
#   start-strata-v100-official.sh start [config]
#   start-strata-v100-official.sh stop
#   start-strata-v100-official.sh status
set -euo pipefail

# V100 draft attention path ported from the measured NVFP4/sm70 stack.
export STRATA_QSA_DRAFT_WIDE=1

INSTALL_DIR="${HOME}/.local/share/strata/install"
TERMINAL_ROOT="${HOME}/.local/share/strata/terminal"
LOG_DIR="/data/models/logs"
PORT=8080
DEFAULT_CONFIG="${INSTALL_DIR}/strata-v100-official-nvfp4-gptq.json"

pick_terminal() {
  if [ -x "${TERMINAL_ROOT}/current/python/bin/python3" ]; then
    TERMINAL_PY="${TERMINAL_ROOT}/current/python/bin/python3"
    SERVER_DIR="${TERMINAL_ROOT}/current"
  else
    TERMINAL_PY="${TERMINAL_ROOT}/0.1.49.2/python/bin/python3"
    SERVER_DIR="${TERMINAL_ROOT}/0.1.49.2"
  fi
}

cfg_value() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get(sys.argv[2],""))' "$1" "$2"
}

do_start() {
  local cfg="${1:-$DEFAULT_CONFIG}"
  [ -f "$cfg" ] || { echo "config not found: $cfg" >&2; exit 1; }

  if grep -Eq '"(--batch|--slots|parallel)"' "$cfg"; then
    echo "refusing a batch config in the single-concurrency launcher" >&2
    exit 1
  fi

  for _ in $(seq 1 30); do
    pgrep -f 'build/strat[a]' >/dev/null || break
    sleep 2
  done

  local waited=0
  while ss -lnt 2>/dev/null | grep -q ":$PORT "; do
    if [ "$waited" -ge 60 ]; then
      echo "port $PORT is still busy; stop the other service first" >&2
      exit 1
    fi
    sleep 2
    waited=$((waited + 2))
  done

  local memlock
  memlock=$(ulimit -l)
  if [ "$memlock" != "unlimited" ]; then
    if sudo -n prlimit --memlock=unlimited --pid $$ 2>/dev/null; then
      echo "memlock: raised to unlimited"
    else
      echo "WARNING: RLIMIT_MEMLOCK is $memlock KB; PLE may not stay locked" >&2
    fi
  fi

  pick_terminal
  mkdir -p "$LOG_DIR"
  local log="${LOG_DIR}/strata-v100-official-$(date -u +%Y%m%d-%H%M%S).log"
  local key
  key=$(cfg_value "$cfg" api_key)
  cd "$SERVER_DIR"
  setsid nohup "$TERMINAL_PY" serve/server.py --engine strata --config "$cfg" \
    --port "$PORT" ${key:+--api-key "$key"} > "$log" 2>&1 < /dev/null &
  echo "log: $log"

  for _ in $(seq 1 180); do
    sleep 10
    grep -q '^ready:' "$log" 2>/dev/null && break
    if ! pgrep -f 'serve/serv[e]r.py' >/dev/null; then
      echo "the server died:" >&2
      tail -40 "$log" >&2
      exit 1
    fi
  done
  grep -q '^ready:' "$log" || {
    echo "not ready after 30 minutes; see $log" >&2
    exit 1
  }
  grep -m1 '^ready:' "$log"
}

do_stop() {
  local pid exe
  for pid in $(pgrep -f 'serve/serv[e]r.py' 2>/dev/null); do
    exe=$(readlink "/proc/$pid/exe" 2>/dev/null || true)
    case "$exe" in
      *"/terminal/0.1.49.2/python/bin/python3"*|*"/terminal/current/python/bin/python3"*)
        kill "$pid"
        ;;
    esac
  done
  for _ in $(seq 1 30); do
    ss -lnt 2>/dev/null | grep -q ":$PORT " || break
    sleep 1
  done
  ss -lnt 2>/dev/null | grep -q ":$PORT " && echo "port $PORT still busy" || echo "port $PORT free"
}

do_status() {
  ps -eo pid,etime,args | grep '[s]erve/server[.]py' || echo "not running"
  curl -s -m 10 "http://127.0.0.1:$PORT/v1/models" \
    -H 'Authorization: Bearer chenjx-v100' | head -c 500
  echo
  nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu,power.draw --format=csv,noheader
}

case "${1:-start}" in
  start) do_start "${2:-$DEFAULT_CONFIG}" ;;
  stop) do_stop ;;
  status) do_status ;;
  *) echo "usage: $0 {start [config]|stop|status}" >&2; exit 2 ;;
esac
