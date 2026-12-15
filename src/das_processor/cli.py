"""The ``das-processor`` command.

    das-processor init [DEST] [--overwrite]
        copy the configuration templates (defaults.py, sources.py) to DEST
    das-processor convert-sources [SOURCES] [-o OUTPUT] [--dry-run] [--no-backup]
        convert an older sources.py to the current event layout
"""
import argparse
import sys
from pathlib import Path

from .config import init_config


def _convert(args) -> int:
    from .convert import convert_sources, diff

    path = Path(args.sources)
    if not path.exists():
        print(f"{path} not found", file=sys.stderr)
        return 1
    try:
        result = convert_sources(path, output=args.output, dry_run=args.dry_run,
                                 backup=not args.no_backup)
    except (SyntaxError, ValueError, RuntimeError) as e:
        print(f"{path}: {e}", file=sys.stderr)
        return 1

    if args.dry_run and result.modified:
        print(diff(path.read_text(encoding="utf-8"), result.text, path.name))
    print(result.report())
    if result.modified and not args.dry_run:
        target = Path(args.output) if args.output else path
        print(f"\nWrote {target}" + ("" if args.output or args.no_backup
                                      else f" (original kept as {path.name}.bak)"))
    elif args.dry_run and result.modified:
        print("\nDry run: nothing written.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="das-processor",
                                     description="Configuration tools for das-processor.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Copy the configuration templates to a folder")
    p_init.add_argument("dest", nargs="?", default=".", help="target folder (default: here)")
    p_init.add_argument("--overwrite", action="store_true", help="replace existing files")

    p_conv = sub.add_parser(
        "convert-sources", help="Convert an older sources.py to the current event layout",
        description="Move the earthquake fields of 'type: seismic' events into an "
                    "'earthquake' dict and drop 'mode: seismic'. Comments and layout are "
                    "kept. By default the file is converted in place and the original is "
                    "kept as <file>.bak.")
    p_conv.add_argument("sources", nargs="?", default="sources.py",
                        help="file to convert (default: sources.py)")
    p_conv.add_argument("-o", "--output", help="write the result here instead")
    p_conv.add_argument("--dry-run", action="store_true",
                        help="show the changes as a diff and write nothing")
    p_conv.add_argument("--no-backup", action="store_true",
                        help="do not keep <file>.bak when converting in place")

    args = parser.parse_args(argv)
    if args.command == "init":
        init_config(args.dest, args.overwrite)
        return 0
    if args.command == "convert-sources":
        return _convert(args)
    return 0
