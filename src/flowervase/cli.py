"""Command-line entry point: `flowervase run` / `flowervase init`."""

from __future__ import annotations

import argparse
import logging
import sys
from importlib import resources
from pathlib import Path

from . import __version__
from .config import Config, ConfigError

DEFAULT_CONFIG_PATH = Path("~/.config/flowervase/config.toml").expanduser()


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


def _cmd_init(args: argparse.Namespace) -> int:
    target = Path(args.path).expanduser()
    if target.exists() and not args.force:
        print(f"{target} already exists. Use --force to overwrite it.", file=sys.stderr)
        return 1

    target.parent.mkdir(parents=True, exist_ok=True)
    template = resources.files("flowervase.templates").joinpath("config.example.toml").read_text()
    target.write_text(template)
    print(f"Wrote a starter config to {target}")
    print("Edit it, then run: flowervase run --config", target)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose)
    try:
        config = Config.load(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    from .app import run  # deferred: this import pulls in torch/diffusers/cv2

    try:
        run(config, once=args.once, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("Interrupted.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="flowervase", description=__doc__)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Write a starter config.toml")
    init_parser.add_argument(
        "--path", default=str(DEFAULT_CONFIG_PATH), help=f"Where to write it (default: {DEFAULT_CONFIG_PATH})"
    )
    init_parser.add_argument("--force", action="store_true", help="Overwrite an existing file")
    init_parser.set_defaults(func=_cmd_init)

    run_parser = subparsers.add_parser("run", help="Run flowervase")
    run_parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help=f"Path to config.toml (default: {DEFAULT_CONFIG_PATH})"
    )
    run_parser.add_argument("--once", action="store_true", help="Generate and display a single image, then exit")
    run_parser.add_argument(
        "--dry-run", action="store_true", help="Build and log prompts without generating images or a display window"
    )
    run_parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    run_parser.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
