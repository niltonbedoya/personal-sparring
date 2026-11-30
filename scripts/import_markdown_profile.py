"""Import a local Markdown profile into the local SQLite database.

Usage:
    uv run python scripts/import_markdown_profile.py --file docs/private/my_profile.md --chat-id 123

Prints only counts (never profile content). Re-running is idempotent; use --replace to
drop ALL of the user's active fronts (including fronts added in chat) and the previously
imported chronicle entries first. Chronicle entries approved in chat are kept.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from sqlmodel import Session

from personal_sparring.observability.logging import hash_user_id
from personal_sparring.persistence.db import init_db, make_engine
from personal_sparring.profile_import import import_profile, parse_profile_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--file", required=True, help="Markdown profile path, or '-' to read from stdin"
    )
    parser.add_argument("--chat-id", required=True, type=int, help="Telegram chat id")
    parser.add_argument(
        "--database-url",
        default=os.environ.get("DATABASE_URL", "sqlite:///data/sparring_local.db"),
    )
    parser.add_argument("--timezone", default=os.environ.get("TIMEZONE", "Europe/Madrid"))
    parser.add_argument(
        "--replace",
        action="store_true",
        help="delete ALL active fronts and previously imported chronicle entries first",
    )
    parser.add_argument("--dry-run", action="store_true", help="parse only, write nothing")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.file == "-":
        text = sys.stdin.read()
    else:
        path = Path(args.file)
        if not path.is_file():
            print(f"error: profile file not found: {path}", file=sys.stderr)
            return 2
        text = path.read_text(encoding="utf-8-sig")

    parsed = parse_profile_markdown(text)
    if args.dry_run:
        print(
            f"dry-run: fronts={len(parsed.fronts)} biases={len(parsed.professional_biases)} "
            f"chronicle_entries={len(parsed.chronicle)}"
        )
        return 0

    engine = make_engine(args.database_url)
    init_db(engine)
    with Session(engine) as session:
        summary = import_profile(
            session,
            chat_id=args.chat_id,
            parsed=parsed,
            timezone=args.timezone,
            replace=args.replace,
        )
    engine.dispose()
    print(
        f"imported: user={hash_user_id(summary.user_id)} fronts={summary.fronts} "
        f"biases={summary.biases} chronicle_entries={summary.chronicle_entries}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
