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
pkill -f "ecto serve" 2>/dev/null; pkill -f "cloudflared tunnel" 2>/dev/null; sleep 1
nohup ecto serve --host 127.0.0.1 --port 7432 --workers auto > ~/ecto_serve.log 2>&1 &
for i in $(seq 1 30); do curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null && break; sleep 1; done
curl -sf http://127.0.0.1:7432/v1/ecto/health >/dev/null || { echo "Engine did not start:"; tail -20 ~/ecto_serve.log; exit 1; }
nohup ./cloudflared tunnel --no-autoupdate --url http://127.0.0.1:7432 > ~/tunnel.log 2>&1 &
for i in $(seq 1 40); do url=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' ~/tunnel.log | head -1); [ -n "$url" ] && break; sleep 1; done
if [ -z "${url:-}" ]; then echo "Tunnel did not start:"; tail -20 ~/tunnel.log; exit 1; fi
echo
if [ -n "${ECTO_LINK:-}" ]; then
  # Hand the address to the linked desktop app (it checks this private channel every 20 s).
  if curl -sf -m 15 -d "$url" "https://ntfy.sh/ecto-${ECTO_LINK}" >/dev/null; then
    echo "Sent to your Ecto Studio. It switches to this Kaggle GPU within about 20 seconds."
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
