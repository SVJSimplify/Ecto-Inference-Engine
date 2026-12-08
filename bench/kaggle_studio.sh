#!/usr/bin/env bash
# Connect Ecto Studio (desktop app) to this Kaggle GPU.
# Starts `ecto serve` and a free Cloudflare tunnel, then prints the address to paste into
# Studio > Settings > Where clips are made. The address changes every time you run this.
# Anyone with the address can use this GPU while the notebook runs: don't post it publicly.
set -uo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
REPO="$HOME/.ecto/repo"
# Rebuild the engine when the code changed (the app needs the newest server). Incremental: about a minute.
if command -v cargo >/dev/null 2>&1; then
  rev=$(git -C "$REPO" rev-parse HEAD 2>/dev/null)
  if [ "$rev" != "$(cat "$HOME/.ecto/.studio_rev" 2>/dev/null)" ] || ! command -v ecto >/dev/null 2>&1; then
    echo "Updating the engine (about a minute)..."
    if cargo install -q --path "$REPO" --force; then
      echo "$rev" > "$HOME/.ecto/.studio_rev"
      [ -w /usr/local/bin ] && ln -sf "$HOME/.cargo/bin/ecto" /usr/local/bin/ecto
    else
      echo "Engine update failed; using the installed one."
    fi
  fi
else
  echo "Rust is not installed here. Run the Ecto install cell once, then this cell again."; exit 1
fi
cd ~
if [ ! -x ./cloudflared ]; then
  wget -q -O cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x cloudflared
fi
pkill -f "ecto serve" 2>/dev/null; pkill -f "cloudflared tunnel" 2>/dev/null; pkill -f "localhost.run|pinggy.io" 2>/dev/null; sleep 1
nohup ecto serve --host 127.0.0.1 --port 7432 --workers auto > ~/ecto_serve.log 2>&1 &
for i in $(seq 1 30); do curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null || { echo "Engine did not start:"; tail -20 ~/ecto_serve.log; exit 1; }
# Open a public address for the engine. Cloudflare's free tunnels are rate limited (Kaggle machines share IPs,
# so "429" is common): retry a few times, then fall back to localhost.run and Pinggy (plain SSH, no account).
url=""
try_cloudflare() {
  pkill -f "cloudflared tunnel" 2>/dev/null
  nohup ./cloudflared tunnel --no-autoupdate --url http://127.0.0.1:7432 > ~/tunnel.log 2>&1 &
  for i in $(seq 1 30); do
    url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' ~/tunnel.log | head -1)
    [ -n "$url" ] && return 0
    grep -q "provisioning failed" ~/tunnel.log && return 1
    sleep 1
  done
  return 1
}
try_ssh() {  # $1 = log name, rest = ssh arguments; $PATTERN = address regex
  nohup ssh -T -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o ServerAliveInterval=30 \
    -o ExitOnForwardFailure=yes "${@:2}" > ~/"$1".log 2>&1 &
  for i in $(seq 1 25); do
    url=$(grep -oE "$PATTERN" ~/"$1".log | head -1)
    [ -n "$url" ] && return 0
    sleep 1
  done
  return 1
}
for wait in 0 8 20; do
  [ "$wait" -gt 0 ] && { echo "Cloudflare is busy, trying again in ${wait} s..."; sleep "$wait"; }
  try_cloudflare && break
done
if [ -z "$url" ]; then
  echo "Cloudflare refused. Trying localhost.run..."
  PATTERN='https://[a-z0-9]+\.lhr\.life' try_ssh tunnel_lhr -R 80:127.0.0.1:7432 nokey@localhost.run
fi
if [ -z "$url" ]; then
  echo "Trying Pinggy (free tunnels last 60 minutes)..."
  PATTERN='https://[a-z0-9-]+\.a\.free\.pinggy\.link' try_ssh tunnel_pinggy -p 443 -R0:127.0.0.1:7432 a.pinggy.io
fi
if [ -z "$url" ]; then
  echo "No tunnel service answered. Last messages:"; tail -5 ~/tunnel.log ~/tunnel_lhr.log ~/tunnel_pinggy.log 2>/dev/null; exit 1
fi
echo
if [ -n "${ECTO_LINK:-}" ]; then
  # Hand the address to the linked desktop app (it checks this private channel every 20 s).
  if curl -sf -m 15 -d "$url" "https://ntfy.sh/ecto-${ECTO_LINK}" >/dev/null; then
    echo "Sent to your Ecto Studio. It switches to this Kaggle GPU within about 10 seconds."
  else
    echo "Could not reach the link service. Paste this into Studio > Settings > Where clips are made:"
    echo "   $url"
  fi
else
  echo "Paste this into Ecto Studio > Settings > Where clips are made:"
  echo "   $url"
fi
echo
echo "Keep this notebook running while you make clips. Engine log: ~/ecto_serve.log"
