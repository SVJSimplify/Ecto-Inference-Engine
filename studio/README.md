# Ecto Studio

Studio 0.1: chat box, four presets (Draft, Fast, Balanced, Best), size and length, "edit last clip"
(warm start), "pick best of 4" (judged drafts), live progress, a gallery with quality warnings, and
"Copy as command" on every clip.

## Use it now (any OS, any browser)

```bash
ecto doctor          # once, so the header shows your GPU
ecto serve --workers auto
# open http://127.0.0.1:7432/
```

On Kaggle, forward the port (e.g. with `cloudflared tunnel --url http://127.0.0.1:7432`) to open it
from your own browser.

The page is `studio/ui/index.html`, built into the `ecto` binary and served at `/`.

## Desktop app (Tauri 2) - scaffold, not yet built or tested

`src-tauri/` starts the bundled `ecto` binary as `ecto serve` on port 7432 (Tauri sidecar), shows a
boot page that waits for the engine and then opens the Studio page, and kills the engine when the
window closes.

```bash
cargo install tauri-cli --version "^2"
mkdir -p studio/src-tauri/binaries
cp target/release/ecto studio/src-tauri/binaries/ecto-$(rustc -vV | sed -n 's/host: //p')
cd studio/src-tauri && cargo tauri build
```

Still to do before Studio 0.1 ships: first-run setup that creates the Python environment with `uv`
and installs the PyTorch build for the detected GPU; model download with sizes; signed installers.
