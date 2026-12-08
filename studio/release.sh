#!/usr/bin/env bash
# Release a new Ecto Studio version: bash studio/release.sh 0.1.1
# Bumps the version in the app, commits, tags studio-v<version> and pushes. GitHub Actions then builds the
# installers and publishes latest.json; installed copies pick the update up within a few hours.
set -euo pipefail
v="${1:?usage: studio/release.sh <version, e.g. 0.1.1>}"
cd "$(dirname "$0")/.."
python3 - "$v" <<'PY'
import json, re, sys
v = sys.argv[1]
p = "studio/src-tauri/tauri.conf.json"; c = json.load(open(p)); c["version"] = v
open(p, "w").write(json.dumps(c, indent=2) + "\n")
p = "studio/package.json"; c = json.load(open(p)); c["version"] = v
open(p, "w").write(json.dumps(c, indent=2) + "\n")
p = "studio/src-tauri/Cargo.toml"; s = open(p).read()
open(p, "w").write(re.sub(r'(?m)^version = ".*"', f'version = "{v}"', s, count=1))
PY
git add studio/src-tauri/tauri.conf.json studio/package.json studio/src-tauri/Cargo.toml
git commit -m "Ecto Studio $v"
git tag "studio-v$v"
git push origin HEAD "studio-v$v"
echo "Tagged studio-v$v. Follow the build under the repo's Actions tab."
