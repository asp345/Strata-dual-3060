#!/bin/bash
# Install the Strata Inkling-2-Mini server as a systemd user service: the API server (OpenAI /v1/chat/completions,
# Anthropic /v1/messages) on port 8080, one SQ-15 engine over both cards with a 256K context and the KV cache
# preallocated (IK2_KV_PREALLOC=1 keeps the whole 256K in VRAM: 22.2 tok/s decode instead of 10.4 with the growing cache).
set -eu
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
venv=${STRATA_SERVE_VENV:-$HOME/dev/inkling-run/serve-venv}

if [ ! -x "$venv/bin/python" ]; then
    python3 -m venv "$venv"
    "$venv/bin/pip" install -r "$repo/terminal/requirements.txt"
fi
mkdir -p "$HOME/.config/systemd/user"
sed "s|/home/asp345/dev/Strata/deploy/inkling2-dual-3060|$here|g; s|/home/asp345/dev/inkling-run/serve-venv|$venv|g" \
    "$here/strata-inkling.service" > "$HOME/.config/systemd/user/strata-inkling.service"
systemctl --user daemon-reload
systemctl --user enable --now strata-inkling.service
loginctl enable-linger "$USER" 2>/dev/null || true
systemctl --user --no-pager status strata-inkling.service | head -12
