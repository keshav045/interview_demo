"""Migrate the configured database, including older create_all development installs."""

import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps" / "api"))

from app.config import get_settings  # noqa: E402
from app.db.session import create_db_engine, init_db  # noqa: E402


def main() -> None:
    cfg = get_settings()
    migration = Config(str(ROOT / "apps/api/alembic.ini"))
    migration.set_main_option("script_location", str(ROOT / "apps/api/migrations"))
    engine = create_db_engine(cfg)
    tables = inspect(engine).get_table_names()
    if "users" in tables and "alembic_version" not in tables:
        init_db(cfg)
        command.stamp(migration, "head")
    else:
        command.upgrade(migration, "head")
    print("Database migration complete.")


if __name__ == "__main__":
    main()
