"""Check the active RuneLite profile against config/runelite_required.json.

Usage:
    python utility/runelite_profile.py            # check the active profile
    python utility/runelite_profile.py --file X   # check a .properties file
    python utility/runelite_profile.py --import-profile [X] [--name N]
        # import X (default: the published reference profile, data/runelite/
        # naughty.properties) as the active profile N (default naughty), unless
        # it already is the active one, was imported from this same reference
        # (by content) and passes. A changed reference is imported again; the
        # profile it replaces is kept as .bak-<time>. (RuneLite must be closed)
    python utility/runelite_profile.py --import-profile --name good --no-activate
        # put data/runelite/good.properties (the hand-play profile) in place
        # beside it, not active; one made by hand in this VM is left alone
    python utility/runelite_profile.py --stale [--name N]
        # says whether profile N (default naughty) was imported from the
        # published reference as it is now ("STALE" / "CURRENT"); RuneLite may
        # be running (bot starts close it to re-import a stale one)
    ... --import-profile / --stale [--overlay FILE]...
        # the reference with each overlay file laid on top, key by key (an
        # overlay wins; later overlays over earlier ones): a standard base
        # profile for every bot plus one bot's own settings (e.g. a herb
        # mixer's bank tags). "Current" means imported from this same
        # composite, so a changed overlay is imported again too
    python utility/runelite_profile.py --activate naughty|good
        # what RuneLite starts with next (nothing if RuneLite is running)
    python utility/runelite_profile.py --strip IN OUT
        # IN without anything of one person or account (rsprofile.*, Discord
        # webhooks), to publish as a shared profile

Exit code is 0 if all required settings match, 1 otherwise.
"""
import argparse
import os
import sys
import tempfile

from wizard_eyes.file_path_utils import ensure_local, get_root
from wizard_eyes.runelite_profile import (
    CheckResult, Profile, RuneLiteRunning, activate_profile, active_profile,
    check_active_profile, check_properties, compose_profile, fix_profile,
    import_profile,
    load_properties, load_rules, place_profile, reference_is_current,
    runelite_running, strip_personal,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--runelite-dir', help='defaults to ~/.runelite')
    parser.add_argument('--rules', help='defaults to config/runelite_required.json')
    parser.add_argument('--file', help='check this .properties file instead '
                                       'of the active profile')
    parser.add_argument('--import-profile', nargs='?', const='', metavar='FILE',
                        help='import FILE (default: the published reference '
                             'profile) as the active profile, unless that is '
                             'already so and it passes the check')
    parser.add_argument('--name', default='naughty',
                        help='profile name for --import-profile')
    parser.add_argument('--no-activate', action='store_true',
                        help='--import-profile: beside the active one')
    parser.add_argument('--stale', action='store_true',
                        help='STALE if profile --name is not the published '
                             'reference as it is now, else CURRENT')
    parser.add_argument('--overlay', action='append', default=[],
                        metavar='FILE',
                        help='--import-profile / --stale: lay FILE over the '
                             'reference, key by key (repeatable)')
    parser.add_argument('--activate', metavar='NAME',
                        help='make profile NAME the one RuneLite starts with')
    parser.add_argument('--strip', nargs=2, metavar=('IN', 'OUT'),
                        help='write IN without personal keys to OUT')
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        return run(args, tmp)


def composite(source: str, args, tmp: str) -> str:
    """The reference ``source`` with --overlay files on top (a file in
    ``tmp``), or ``source`` itself with none."""
    for path in args.overlay:
        if not os.path.isfile(path):
            raise FileNotFoundError(f'overlay not found: {path}')
    return compose_profile(source, args.overlay,
                           os.path.join(tmp, os.path.basename(source)))


def run(args, tmp: str) -> int:
    if args.strip:
        with open(args.strip[0], 'r', encoding='latin-1') as f:
            text, removed = strip_personal(f.read())
        with open(args.strip[1], 'w', encoding='latin-1', newline='') as f:
            f.write(text)
        print(f'Taken out: {", ".join(removed) or "nothing"}')
        return 0

    if args.stale:
        source = os.path.join(get_root(), 'data', 'runelite',
                              f'{args.name}.properties')
        ensure_local(source)
        if not os.path.isfile(source):
            print(f'ERROR: reference profile not found: {source}')
            return 1
        try:
            source = composite(source, args, tmp)
        except FileNotFoundError as e:
            print(f'ERROR: {e}')
            return 1
        current = reference_is_current(source, args.name, args.runelite_dir)
        print(f'Profile {args.name}: {"CURRENT" if current else "STALE"}')
        return 0

    if args.activate:
        # (never fails a start: the profile is a preference, not a must)
        try:
            before = activate_profile(args.activate, args.runelite_dir)
        except RuneLiteRunning:
            print(f'Not switched to {args.activate}: RuneLite is running')
            return 0
        except (KeyError, OSError, ValueError) as e:
            print(f'Not switched to {args.activate}: {e}')
            return 0
        print(f'Profile {args.activate} active' + (
            f' (was {before})' if before != args.activate else ''))
        return 0

    if args.import_profile is not None:
        source = args.import_profile or os.path.join(
            get_root(), 'data', 'runelite', f'{args.name}.properties')
        ensure_local(source)
        if not os.path.isfile(source):
            print(f'ERROR: reference profile not found: {source}')
            return 1
        try:
            source = composite(source, args, tmp)
        except FileNotFoundError as e:
            print(f'ERROR: {e}')
            return 1
        if args.no_activate:
            try:
                how = place_profile(source, args.name, args.runelite_dir)
            except RuneLiteRunning as e:
                print(f'ERROR: {e}')
                return 1
            print({'imported': f'Imported {args.name} (not active)',
                   'current': f'Profile {args.name} is up to date',
                   'kept': f'Profile {args.name} was made by hand here: '
                           'left as it is'}[how])
            return 0
        current = active_profile(args.runelite_dir)
        if (current and current.name == args.name
                and os.path.isfile(current.path)
                and reference_is_current(source, args.name, args.runelite_dir)
                and check_active_profile(args.runelite_dir, args.rules).ok):
            print(f'Profile {args.name} is already active, up to date with '
                  f'the reference and passes')
            changed = [] if runelite_running() else fix_profile(
                current.path, load_rules(args.rules))
            if changed:
                print('Set to the expected values: ' + ', '.join(changed))
            return 0
        try:
            profile = import_profile(source, args.name, args.runelite_dir)
        except (RuneLiteRunning, FileNotFoundError) as e:
            print(f'ERROR: {e}')
            return 1
        print(f'Imported {profile.name} ({profile.path})')
        changed = fix_profile(profile.path, load_rules(args.rules))
        if changed:
            print('Set to the expected values: ' + ', '.join(changed))
        args.file = None

    if args.file:
        rules = load_rules(args.rules)
        result = CheckResult(
            Profile(name=args.file, id=0, path=args.file),
            check_properties(load_properties(args.file), rules), len(rules))
    else:
        result = check_active_profile(args.runelite_dir, args.rules)

    if result.error:
        print(f'ERROR: {result.error}')
        return 1

    print(f'Profile:  {result.profile.name}')
    print(f'Checked:  {result.checked} settings')
    for label, items in (('Required mismatches', result.required_failures),
                         ('Recommended mismatches', result.recommended_failures)):
        print(f'{label}: {len(items)}')
        for m in items:
            print(f'  {m}')
    print('OK' if result.ok else 'FAIL')
    return 0 if result.ok else 1


if __name__ == '__main__':
    sys.exit(main())
