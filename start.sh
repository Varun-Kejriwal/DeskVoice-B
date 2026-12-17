#!/bin/bash
set -e

python agent.py start &
WORKER_PID=$!

uvicorn main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

trap "kill $WORKER_PID $API_PID 2>/dev/null || true" TERM INT
wait -n $WORKER_PID $API_PID
EXIT_CODE=$?
kill $WORKER_PID $API_PID 2>/dev/null || true
exit $EXIT_CODE
