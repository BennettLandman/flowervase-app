"""Command-line entry point: `flowervase run` / `flowervase init` / `flowervase screenshots`."""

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


def _cmd_screenshots(args: argparse.Namespace) -> int:
    _configure_logging(args.verbose)
    try:
        config = Config.load(args.config)
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    from .screenshots import DEFAULT_SCENES, SCENES_BY_KEY, build_contact_sheet, generate_screenshots

    if args.scenes:
        requested = [key.strip() for key in args.scenes.split(",") if key.strip()]
        unknown = [key for key in requested if key not in SCENES_BY_KEY]
        if unknown:
            known = ", ".join(SCENES_BY_KEY)
            print(f"Unknown scene(s): {', '.join(unknown)}. Known scenes: {known}", file=sys.stderr)
            return 1
        scenes = [SCENES_BY_KEY[key] for key in requested]
    else:
        scenes = DEFAULT_SCENES

    out_dir = Path(args.out_dir)
    written = generate_screenshots(
        config,
        scenes=scenes,
        out_dir=out_dir,
        device_override=args.device,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print(f"Dry run: logged {len(scenes)} prompt(s) above; no images written.")
        return 0

    print(f"Wrote {len(written)} image(s) to {out_dir}/")

    if not args.no_contact_sheet and written:
        sheet_path = out_dir / "contact-sheet.png"
        build_contact_sheet(written, [scene.caption for scene in scenes], sheet_path)
        print(f"Wrote a combined contact sheet to {sheet_path}")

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

    screenshots_parser = subparsers.add_parser(
        "screenshots", help="Generate a set of sample images for documentation (e.g. the README)"
    )
    screenshots_parser.add_argument(
        "--config", default=str(DEFAULT_CONFIG_PATH), help=f"Path to config.toml (default: {DEFAULT_CONFIG_PATH})"
    )
    screenshots_parser.add_argument(
        "--out-dir", default="screenshots", help="Directory to write images to (default: ./screenshots)"
    )
    screenshots_parser.add_argument(
        "--device", default=None, help="Override generation.device from the config for this run only"
    )
    screenshots_parser.add_argument(
        "--scenes",
        default=None,
        help="Comma-separated scene keys to generate (default: all 7 - one per day of the week). "
        "See DEFAULT_SCENES in flowervase/screenshots.py for the full list.",
    )
    screenshots_parser.add_argument(
        "--no-contact-sheet", action="store_true", help="Skip building the combined contact-sheet.png"
    )
    screenshots_parser.add_argument(
        "--dry-run", action="store_true", help="Log the prompts for each scene without generating any images"
    )
    screenshots_parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    screenshots_parser.set_defaults(func=_cmd_screenshots)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
