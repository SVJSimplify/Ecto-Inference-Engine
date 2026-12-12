#!/usr/bin/env bash
# Make this Kaggle notebook the GPU for your Ecto Studio app.
# Starts the engine and a worker that stays running: it picks up the clips you ask for in the app,
# makes them here and sends them back. No tunnel or address: both sides only make outgoing connections
# to the Ecto relay, on private end-to-end encrypted channels derived from your link code. Leave it running.
# Usually started by bench/kaggle_go.sh (the cell Studio shows), which installs or updates Ecto first.
# Usage: ECTO_LINK=<code from Studio > Settings > Kaggle> bash bench/kaggle_studio.sh
set -uo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
REPO="$HOME/.ecto/repo"
# Same build folder and revision file as install.sh, so a fresh install isn't built a second time.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.ecto/target}"
REV_FILE="$HOME/.ecto/last_rust_rev"
[ -d "$REPO/.git" ] || { echo "Ecto isn't installed in this session. Use the cell from Studio > Settings > Kaggle."; exit 1; }
# Update the engine when the code changed (the app needs the newest server): the prebuilt binary when CI
# has published one for this code, otherwise an incremental build (about a minute).
rev=$(git -C "$REPO" rev-parse HEAD 2>/dev/null)
if [ "$rev" != "$(cat "$REV_FILE" 2>/dev/null)" ] || ! command -v ecto >/dev/null 2>&1; then
  echo "Updating the engine..."
  bash "$REPO/install.sh" --update-binary "$REPO" || echo "Engine update failed; using the installed one."
  command -v ecto >/dev/null 2>&1 || { echo "Ecto isn't installed in this session. Use the cell from Studio > Settings > Kaggle."; exit 1; }
fi
cd ~

# Free the engine's port: an engine from an earlier run may still hold it.
pkill -f "ecto serve" 2>/dev/null
pkill -f "cloudflared tunnel" 2>/dev/null
pkill -f "kaggle_worker.py" 2>/dev/null
for i in $(seq 1 10); do
  pids=$(ss -ltnp 2>/dev/null | grep ':7432 ' | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u)
  [ -z "$pids" ] && break
  kill $pids 2>/dev/null; sleep 1
done

nohup ecto serve --host 127.0.0.1 --port 7432 --workers 1 > ~/ecto_serve.log 2>&1 &
for i in $(seq 1 60); do curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null || { echo "The engine did not start:"; tail -20 ~/ecto_serve.log; exit 1; }

# Save the caches into the notebook's output every 10 minutes (only new files are copied), so the next
# session can start warm by adding this output as an input. See bench/ecto_cache.sh.
( while sleep 600; do bash "$REPO/bench/ecto_cache.sh" export >/dev/null 2>&1; done ) &

# The link code comes from ECTO_LINK, or from a Kaggle Secret named ECTO_LINK (keeps it out of the notebook).
exec python3 -u "$REPO/bench/kaggle_worker.py" ${ECTO_LINK:+"$ECTO_LINK"}
