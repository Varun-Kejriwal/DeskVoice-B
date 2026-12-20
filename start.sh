#!/bin/bash
set -e

(
  while true; do
    python agent.py start || true
    echo "[start.sh] agent.py exited, restarting in 2s..."
    sleep 2
  done
) &
WORKER_PID=$!

uvicorn main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

trap "kill $WORKER_PID $API_PID 2>/dev/null || true" TERM INT
wait $API_PID
EXIT_CODE=$?
kill $WORKER_PID 2>/dev/null || true
exit $EXIT_CODE
