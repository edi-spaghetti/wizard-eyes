#!/bin/bash
# Set up this engine to run Wizard Eyes scripts on Linux (X11): the Linux side of setup.ps1, for the Linux bot
# VMs (wizard-eyes-farm's botfarm/vm/linux/guest-linux-provision.sh runs it). Runs as the user; safe to re-run.
#   1. System packages it builds against (tesseract, leptonica) or loads (Qt's xcb libraries); sudo -n, only if missing
#   2. uv + Python 3.9 (the pins in requirements.txt are 3.9's; Debian's own Python is newer)
#   3. venv (<repo>/venv), the pinned requirements and the engine (editable)
#   4. Tesseract OCR data (English) in <repo>/../tessdata
#   5. Smoke test: the desktop answers (window list, a screen grab, the lock keys)
# Prints 'ENGINE-OK' at the end, or 'ENGINE-FAILED: <why>'.
# usage: setup-linux.sh
set -u
repo=$(cd "$(dirname "$0")" && pwd)
venv="$repo/venv"
fail() { echo "ENGINE-FAILED: $*"; exit 1; }
export PATH="$HOME/.local/bin:$PATH"

echo '== 1. System packages'
need=()
# (Qt for the route view: libxcb-cursor0 and friends; a minimal desktop, e.g. the Mac's VMs, lacks them)
for p in libtesseract-dev libleptonica-dev pkg-config g++ curl libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-xinerama0 libxcb-xkb1 libegl1 libopengl0; do
    dpkg -s "$p" >/dev/null 2>&1 || need+=("$p")
done
if [ ${#need[@]} -gt 0 ]; then
    # (a clone of the template has no package lists: the template's were cleared)
    sudo -n apt-get update -q >/dev/null 2>&1 || fail 'apt-get update failed (no network? the VPN down?)'
    sudo -n env DEBIAN_FRONTEND=noninteractive apt-get install -y -q "${need[@]}" >/dev/null 2>&1 ||
        fail "apt-get install ${need[*]} failed (needs sudo without a password)"
    echo "   OK   installed ${need[*]}"
else
    echo '   OK   tesseract, leptonica, build tools, Qt libraries'
fi

echo '== 2. uv + Python 3.9'
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh >/dev/null 2>&1 || fail 'uv install failed'
fi
uv python install -q 3.9 || fail 'uv python install 3.9 failed'
echo "   OK   $(uv --version), $("$(uv python find 3.9)" -V 2>&1)"

echo '== 3. venv, requirements, engine'
if [ ! -x "$venv/bin/python" ]; then
    uv venv -q --python 3.9 "$venv" || fail 'uv venv failed'
fi
# (tesserocr builds against the system tesseract: a minute or two the first time)
uv pip install -q --python "$venv/bin/python" -r "$repo/requirements.txt" || fail 'pip install -r requirements.txt failed'
uv pip install -q --python "$venv/bin/python" -e "$repo" || fail 'pip install -e (the engine) failed'
echo "   OK   $venv"

echo '== 4. Tesseract OCR data'
tess="$(dirname "$repo")/tessdata"
if [ ! -s "$tess/eng.traineddata" ]; then
    mkdir -p "$tess"
    curl -LsSf -o "$tess/eng.traineddata" https://github.com/tesseract-ocr/tessdata/raw/main/eng.traineddata ||
        fail 'eng.traineddata download failed'
fi
echo "   OK   $tess"

echo '== 5. Smoke test'
out=$(DISPLAY=${DISPLAY:-:0} XAUTHORITY=${XAUTHORITY:-$HOME/.Xauthority} "$venv/bin/python" - "$tess" <<'EOF' 2>&1
import sys
import tesserocr
from wizard_eyes import desktop
from wizard_eyes.desktop import keyboard  # noqa: F401
from wizard_eyes.window import find_client_windows
wins = desktop.top_level_windows()
img = desktop.grab_screen(0, 0, 99, 99)
assert img.shape == (100, 100, 4), img.shape
with tesserocr.PyTessBaseAPI(path=sys.argv[1]) as api:
    pass
print(f'{len(wins)} windows, grab {img.shape[1]}x{img.shape[0]}, '
      f'lock keys {"on" if desktop.lock_keys_on() else "off"}, '
      f'clients {[w.title for w in find_client_windows()]}, tesseract {tesserocr.tesseract_version().split()[1]}')
EOF
) || fail "smoke test: $(echo "$out" | tail -3 | tr '\n' ' ')"
echo "   OK   $out"
echo ENGINE-OK
