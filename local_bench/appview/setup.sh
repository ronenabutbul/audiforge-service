#!/bin/zsh
# One-time setup: node packages and a Python venv holding the Verovio
# version the app ships (see syncsheet/assets/osmd/vendor/README.md).
set -e
cd "${0:A:h}"
[ -f package.json ] || npm init -y >/dev/null
npm install --silent jsdom
python3 -m venv .venv
.venv/bin/pip -q install "verovio==6.3.0" cairosvg pillow
