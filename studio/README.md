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

## Desktop app (Tauri 2 + React + Vite)

- `src/`: the app (React). Create, Library, Settings; live preview while a clip renders; Sharpen; fix buttons.
- Own title bar: the window has no system frame; Ecto draws the drag area and minimise / maximise / close
  (macOS keeps its traffic lights over the app).
- `src-tauri/`: starts the bundled `ecto` binary as `ecto serve` on 127.0.0.1:7432 and stops it on close.
- Installers: Windows NSIS (Ecto sidebar, header and icon), macOS DMG (Ecto background), Linux deb / AppImage.
  Artwork comes from `art.py` (`python3 art.py src-tauri`).
- Auto-updates: signed. The app checks `latest.json` on the newest GitHub release at launch and every 6 hours,
  downloads in the background and offers a restart.

```bash
npm install
cargo build --release --bin ecto     # from the repo root, then:
mkdir -p src-tauri/binaries && cp ../target/release/ecto src-tauri/binaries/ecto-$(rustc -vV | sed -n 's/host: //p')
npm run tauri dev                    # or: npm run tauri build
```

### Releasing

`bash studio/release.sh 0.1.1` bumps the version, tags `studio-v0.1.1` and pushes. The `Studio release`
workflow builds every installer, signs the update files and publishes the release. Needs the repo secret
`TAURI_SIGNING_PRIVATE_KEY` (the private half of the key whose public half is in `tauri.conf.json`).

Not done yet: first-run setup that installs Python + PyTorch for the user's GPU; Windows code signing
(without it SmartScreen warns on first install).
