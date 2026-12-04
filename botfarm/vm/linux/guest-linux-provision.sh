#!/bin/bash
# Runs as the VM's USER in a Linux bot VM (vm\new-linux-vm.ps1, stage 8): the Linux side of
# guest-provision.ps1, so far only the parts that don't need the engine on Linux:
#   1. the repos from the bundles in DROP (remotes.json: the engine + the farm's repo), cloned under
#      ~/wizard-eyes and checked out at the commit chosen on the host (detached; code.local.json says which)
#   2. the read-only R2 config into the engine
#   3. the engine's own Linux setup (setup-linux.sh: uv, Python 3.9, venv, requirements, OCR data, smoke test)
# Not yet: RuneLite's profile. RuneLite itself comes with Bolt (its first Play downloads it).
# usage: guest-linux-provision.sh DROP
set -u
drop=${1:?drop folder}
root="$HOME/wizard-eyes"
mkdir -p "$root"
echo
echo '== 1. Repos'
python3 - "$drop/remotes.json" > "$drop/remotes.txt" <<'EOF' || { echo '   FAIL remotes.json unreadable'; exit 1; }
import json, sys
for name, e in json.load(open(sys.argv[1])).items():
    c = e['code'] if isinstance(e, dict) else {}
    print('\t'.join([name, e['url'] if isinstance(e, dict) else e, c.get('commit', ''), c.get('short', ''),
                     c.get('version', ''), c.get('ref', ''), c.get('repo', '')]))
EOF
while IFS=$'\t' read -r name url commit short version ref repo; do
    dir="$root/$name"; bundle="$drop/$name.bundle"
    if [ ! -d "$dir/.git" ]; then
        git clone -q --no-checkout "$bundle" "$dir" || { echo "   FAIL clone of $name"; exit 1; }
        git -C "$dir" remote set-url origin "$url"
    else
        git -C "$dir" fetch -q "$bundle" '+refs/heads/*:refs/remotes/bundle/*' || { echo "   FAIL fetch of $name"; exit 1; }
    fi
    if [ -z "$commit" ]; then
        git -C "$dir" checkout -q -f main || { echo "   FAIL checkout of $name"; exit 1; }
        echo "   OK   $name at $(git -C "$dir" rev-parse --short HEAD)"
        continue
    fi
    git -C "$dir" checkout -q -f --detach "$commit" || { echo "   FAIL checkout of $name at $commit"; exit 1; }
    printf '{"repo": "%s", "ref": "%s", "commit": "%s", "short": "%s", "version": "%s", "deployed": "%s"}\n' \
        "$repo" "$ref" "$commit" "$short" "$version" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$dir/code.local.json"
    echo "   OK   $name at $version ($short, from '$ref')"
done < "$drop/remotes.txt"
rm -f "$drop/remotes.txt" "$drop"/*.bundle "$drop/remotes.json"

echo
echo '== 2. R2 config (read-only)'
if [ -f "$drop/assets.local.json" ]; then
    mkdir -p "$root/wizard-eyes/config"
    cp "$drop/assets.local.json" "$root/wizard-eyes/config/assets.local.json" && rm -f "$drop/assets.local.json"
    echo '   OK   config/assets.local.json'
else
    echo '   --   none sent (the host has no R2 config)'
fi
echo
echo '== 3. The engine (setup-linux.sh: Python 3.9 venv, requirements, OCR data)'
engine="$root/wizard-eyes"
if [ -f "$engine/setup-linux.sh" ]; then
    out=$(bash "$engine/setup-linux.sh" 2>&1)
    echo "$out" | grep -v '^ENGINE-OK$' | sed 's/^/   /'
    echo "$out" | grep -q '^ENGINE-OK$' || { echo '   FAIL the engine setup'; exit 1; }
else
    echo '   --   this engine has no setup-linux.sh (older than the Linux port): no venv'
fi

echo
echo "== 4. RuneLite profile (the engine's reference profile, into Bolt's RuneLite)"
if [ -x "$engine/venv/bin/python" ] && [ -f "$engine/config/assets.local.json" ]; then
    if pgrep -f -i 'java.*runelite' >/dev/null; then
        echo '   --   RuneLite is open: not now (the bot checks the profile at its start)'
    else
        (cd "$engine" && PYTHONPATH="$engine/python" venv/bin/python utility/runelite_profile.py --import-profile 2>&1 |
            grep -E '^(Imported|Profile |Set to|ERROR|OK|FAIL)' | sed 's/^/   /')
        # the hand-play profile beside it (user, 2026-12-04: Play by hand switches to it, a bot start back)
        (cd "$engine" && PYTHONPATH="$engine/python" venv/bin/python utility/runelite_profile.py --import-profile --name good --no-activate 2>&1 |
            grep -E '^(Imported|Profile |ERROR)' | sed 's/^/   /')
    fi
else
    echo '   --   no engine venv or no R2 config: no reference profile'
fi
echo PROVISION-OK
