#!/bin/sh
# Start the review page and open it in the browser; Ctrl+C stops the server.
#   scripts/review.sh                 all cases (add ?reference to the address for the Dice, demo only)
#   scripts/review.sh --doctor        clinician session: the cases of viewer/doctor_worklist.txt, no reference,
#                                     logs and feedback in out/review_doctor
# Other flags go to src/review_server.py (e.g. --no-model, --reviewer radiologist-1). PORT=8733 changes the port.
set -e
cd "$(dirname "$0")/.."
PORT="${PORT:-8732}"
if [ "$1" = "--doctor" ]; then
  shift
  set -- --doctor --worklist viewer/doctor_worklist.txt --review out/review_doctor --cases out/adrenal_acc "$@"
else
  set -- --cases out/adrenal_acc out/new "$@"
fi
if curl -s -o /dev/null "http://127.0.0.1:$PORT/api/config"; then
  echo "something already runs on port $PORT; stop it or use PORT=8733 $0"; exit 1
fi
.venv/bin/python src/review_server.py --port "$PORT" "$@" &
PID=$!
trap 'kill $PID 2>/dev/null' INT TERM EXIT
echo "starting (loading the click model takes a few seconds) ..."
i=0
until curl -s -o /dev/null "http://127.0.0.1:$PORT/api/config"; do
  kill -0 $PID 2>/dev/null || { echo "the server stopped; see the messages above"; exit 1; }
  i=$((i + 1)); [ $i -gt 180 ] && { echo "the server did not start in 3 minutes"; exit 1; }
  sleep 1
done
URL="http://127.0.0.1:$PORT"
(open "$URL" || xdg-open "$URL") >/dev/null 2>&1 || true
echo "review page: $URL  (Ctrl+C stops it)"
wait $PID
